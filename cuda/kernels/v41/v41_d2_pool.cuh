// v41_d2_pool.cuh — tier-rung expert GEMVs (integration item 3): one expert matrix stored in TWO formats,
// a K-quant (Q2_K / Q3_K, kq_mma layout, v41_kq_mma.cuh) for the important part and a D2 lattice format
// (v41_d2_mma.cuh) for the rest. The build orders each rung expert's intermediate neurons by importance, so
// the important part is a prefix: rows [0, R) of w1 and w3 and input columns [0, R) of w2, R a multiple of 256.
//
//   k_d2r13 (gate|up, one launch, N = 4608): every 16-row tile is entirely in one part (R % 256 == 0 and a CTA
//           covers 128 rows), so each output row is computed by exactly one of the two tile bodies -- the k_kqm
//           body on the hi tensor (R rows) or the k_d2m body on the lo tensor (2304 - R rows). A row's value is
//           bit-identical to the single-format kernel on that part (tests/gate_d2_pool.cu holds it).
//   k_d2r2  (down, N = 5120, K = 2304): K split at R. One warp runs the k_kqm body over superblocks
//           [0, R/256) of the hi tensor (5120 x R) and the k_d2m body over [R/256, 9) of the lo tensor
//           (5120 x (2304 - R)), and adds the two partials IN REGISTERS IN A FIXED ORDER:
//               v = fmaf(512, acc_kq, -m_kq)  (Q3_K: -4 m_kq)    -- k_kqm's own epilogue, unrounded
//               out = bf16(v + acc_d2)
//           so the result is rounded once (a second launch adding into a bf16 partial would round twice).
// Both kernels stage x once per CTA with kqm_stage_row (B-fragment bytes, the fp32 scales, the K-quant xm
// sums); the D2 body reads the same first two regions, so one stage serves both bodies. Per-element arithmetic
// does not depend on how many tokens share the unit: M = 1..8 are bitwise, verify == AR.
#pragma once
#include "v41_kq_mma.cuh"
#include "v41_d2_mma.cuh"

namespace v41g {

// One 16-row tile of a K-quant matrix in kq_mma layout: k_kqm's loop with NT = 1 (MT <= 8), unchanged
// instruction for instruction (k_kqm itself is the md5 control and is not modified). acc / mt as in k_kqm.
template <int QT, int MT, bool PF>
__device__ __forceinline__ void kqm_tile(float (&acc)[2][MT == 1 ? 1 : 2], float (&mt)[2][MT], const uint8_t* __restrict__ W,
                                         size_t base, size_t cnt, int nsb, const uint8_t* xg, const float* const (&xsn)[2],
                                         const float* xm0, int sbf) {
    constexpr int NE = MT == 1 ? 1 : 2;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, src_q = lane & ~3;
    KqmLd cur, nxt;
    if (PF) kqm_load<QT>(cur, W, base, cnt, lane, g, t);
    for (int s = 0; s < nsb; ++s) {
        const size_t idx = base + s;
        if (PF) { if (s + 1 < nsb) kqm_load<QT>(nxt, W, idx + 1, cnt, lane, g, t); }
        else kqm_load<QT>(cur, W, idx, cnt, lane, g, t);
        const uint32_t* cw = cur.cw; const uint32_t* hw = cur.hw;
        float scf[2][4];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (QT == 2) {
                const uint32_t sw = cur.sa[h];
                const uint32_t dd = cur.sb[h];
                const float d = f16_lo(dd), dm = f16_lo(dd >> 16);
                float mm[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    scf[h][i] = d * (float)((sw >> (8 * i)) & 0xF);
                    mm[i] = dm * (float)((sw >> (8 * i + 4)) & 0xF);
                }
                kqm_mt_acc<MT>(mt[h], mm, xm0 + s * 16 + 4 * t, sbf);
            } else {
                const uint32_t lo = cur.sa[h] >> (4 * (t >> 1)), hi = cur.sb[h] >> (2 * t);
                const float d = __half2float(__ushort_as_half((unsigned short)cur.sc[h]));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int sc = (int)(((lo >> (8 * i)) & 0xF) | (((hi >> (8 * i)) & 3) << 4)) - 32;
                    scf[h][i] = d * (float)sc;
                }
                kqm_mt_acc<MT>(mt[h], scf[h], xm0 + s * 16 + 4 * t, sbf);
            }
        }
        uint32_t xb[16];
        float xs[NE][8];
        {
            const uint4* x4 = reinterpret_cast<const uint4*>(xg + (size_t)(s * 4 + t) * 64);
            #pragma unroll
            for (int i = 0; i < 4; ++i) { const uint4 v = x4[i]; xb[4 * i] = v.x; xb[4 * i + 1] = v.y; xb[4 * i + 2] = v.z; xb[4 * i + 3] = v.w; }
            #pragma unroll
            for (int e = 0; e < NE; ++e) {
                const float4* p = reinterpret_cast<const float4*>(xsn[e] + s * 8);
                const float4 a = p[0], b = p[1];
                xs[e][0] = a.x; xs[e][1] = a.y; xs[e][2] = a.z; xs[e][3] = a.w; xs[e][4] = b.x; xs[e][5] = b.y; xs[e][6] = b.z; xs[e][7] = b.w;
            }
        }
        #pragma unroll
        for (int sb = 0; sb < 16; ++sb) {
            const uint32_t w = cw[sb >> 1];
            uint32_t a0 = (w >> (4 * (sb & 1))) & 0x03030303u, a1 = (w >> (4 * (sb & 1) + 2)) & 0x03030303u;
            if (QT == 3) {
                const uint32_t hv = hw[sb >> 2] >> (2 * (sb & 3));
                a0 |= (hv & 0x01010101u) << 2; a1 |= ((hv >> 1) & 0x01010101u) << 2;
            }
            const float s0 = __shfl_sync(0xffffffffu, scf[0][sb & 3], src_q | (sb >> 2));
            const float s1 = __shfl_sync(0xffffffffu, scf[1][sb & 3], src_q | (sb >> 2));
            float D[4];
            mma_e4m3(D, a0, a1, xb[sb]);
            #pragma unroll
            for (int e = 0; e < NE; ++e) {
                acc[0][e] = fmaf(s0, D[e] * xs[e][sb >> 1], acc[0][e]);
                acc[1][e] = fmaf(s1, D[2 + e] * xs[e][sb >> 1], acc[1][e]);
            }
        }
        if (PF) cur = nxt;
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int n = 0; n < MT; ++n) {
            float v = mt[h][n];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            mt[h][n] = v;
        }
}
// k_kqm's epilogue value for (h, column n), unrounded
template <int QT, int MT>
__device__ __forceinline__ float kqm_value(const float (&acc)[2][MT == 1 ? 1 : 2], const float (&mt)[2][MT], int h, int e, int n) {
    float m = 0.f;
    #pragma unroll
    for (int q = 0; q < MT; ++q) if (q == n) m = mt[h][q];
    return QT == 2 ? fmaf(512.f, acc[h][e], -m) : fmaf(512.f, acc[h][e], -4.f * m);
}

__host__ __device__ constexpr size_t d2r_smem_bytes(int f, int MT, int K) { return d2_tab_bytes(f) + (size_t)MT * kqm_stage_bytes(K); }

// shared prologue: table + MT staged token rows (kqm layout, a superset of the D2 stage)
template <int F, int MT, class UnitT>
__device__ __forceinline__ bool d2r_prologue(const UnitT& U, uint8_t* smem, const XSrc& X, bool x_by_pair, const int* pair_tok,
                                             int K, const uint4* gtab) {
    for (int i = threadIdx.x; i < d2_tab_bytes(F) / 16; i += blockDim.x) reinterpret_cast<uint4*>(smem)[i] = gtab[i];
    uint8_t* xst = smem + d2_tab_bytes(F);
    const size_t SB = kqm_stage_bytes(K);
    for (int n = 0; n < MT; ++n) {
        const int p = U.start + min(n, U.cnt - 1);
        kqm_stage_row(xst + n * SB, X, x_by_pair ? p : pair_tok[p], K);
    }
    __syncthreads();
    return true;
}

__device__ __forceinline__ uint32_t d2_lane_r(int F, int t) {
    return F == D2_XXS ? (uint32_t)(15 * (t >> 1) + 3 * (t & 1) - 2) & 31u : F == D2_XS ? (uint32_t)(16 * (t >> 1) + 3 * (t & 1) - 2) & 31u : 0u;
}
__device__ __forceinline__ uint32_t d2_lane_hb(int F, int t) {
    return F == D2_XXS ? (uint32_t)(t & 1) << 14 : F == D2_XS ? (uint32_t)(t & 1) << 15 : (uint32_t)(t & 1) << 2;
}

// gate|up rung: hi = K-quant tables (w1/w3 -> R x 5120), lo = D2 tables (w1/w3 -> (2304 - R) x 5120). N = 4608.
template <int QT, int F, int MT, class UnitT, int SM = 1>
__global__ void __launch_bounds__(256) k_d2r13(float* __restrict__ out, int ldo, XSrc X, bool x_by_pair,
                                               const UnitT* units, const int* units_n, const int* pair_tok,
                                               KQTab hi, KQTab lo, int R, int N, int K, const uint4* __restrict__ gtab,
                                               int cmin = 1, int cmax = 1 << 30) {
    static_assert(MT >= 1 && MT <= 8, "decode / verify widths");
    const int u = blockIdx.y;
    if (u >= *units_n) return;
    const UnitT U = units[u];
    if (U.cnt < cmin || U.cnt > cmax) return;
    extern __shared__ __align__(16) uint8_t d2r_smem[];
    d2r_prologue<F, MT>(U, d2r_smem, X, x_by_pair, pair_tok, K, gtab);
    const uint8_t* stab = d2r_smem;
    const uint8_t* xst = d2r_smem + d2_tab_bytes(F);
    const size_t SB = kqm_stage_bytes(K);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    if (tile * 16 >= N) return;
    constexpr int NE = MT == 1 ? 1 : 2;
    const uint8_t* xg = xst + min(g, MT - 1) * SB;
    const float* xsn[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) xsn[e] = reinterpret_cast<const float*>(xst + min(2 * t + e, MT - 1) * SB + kqm_xb_bytes(K));
    const bool up = tile * 16 >= v41::MOE_INTER;
    const int lt = up ? tile - v41::MOE_INTER / 16 : tile, nsb = K / 256;
    float acc[2][NE], v[2][NE];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int e = 0; e < NE; ++e) acc[h][e] = 0.f;
    if (lt * 16 < R) {                                   // warp- and CTA-uniform (R % 128 == 0)
        float mt[2][MT];
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int n = 0; n < MT; ++n) mt[h][n] = 0.f;
        const uint8_t* W = up ? hi.w3[U.e] : hi.w1[U.e];
        const float* xm0 = reinterpret_cast<const float*>(xst + kqm_xb_bytes(K)) + K / 32;
        kqm_tile<QT, MT, true>(acc, mt, W, (size_t)lt * nsb, (size_t)(R / 16) * nsb, nsb, xg, xsn, xm0, (int)(SB / 4));
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int e = 0; e < NE; ++e) v[h][e] = kqm_value<QT, MT>(acc, mt, h, e, min(2 * t + e, MT - 1));
    } else {
        const uint8_t* W = up ? lo.w3[U.e] : lo.w1[U.e];
        const int lt2 = lt - R / 16, rows = v41::MOE_INTER - R;
        d2m_tile<F, NE, SM, true>(acc, W, (size_t)lt2 * nsb, (size_t)(rows / 16) * nsb, nsb, 0, stab, d2_lane_r(F, t), d2_lane_hb(F, t),
                                  xg, xsn, lane & ~3);
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int e = 0; e < NE; ++e) v[h][e] = acc[h][e];
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int e = 0; e < NE; ++e) {
            const int n = 2 * t + e, row = tile * 16 + g + 8 * h;
            if (n >= MT || n >= U.cnt || row >= N) continue;
            out[(size_t)(U.start + n) * ldo + row] = bf16r(v[h][e]);
        }
}

// down rung: K split at R. hi = K-quant w2 (5120 x R), lo = D2 w2 (5120 x (2304 - R)). N = 5120, K = 2304.
template <int QT, int F, int MT, class UnitT, int SM = 1>
__global__ void __launch_bounds__(256) k_d2r2(float* __restrict__ out, int ldo, XSrc X, bool x_by_pair,
                                              const UnitT* units, const int* units_n, const int* pair_tok,
                                              KQTab hi, KQTab lo, int R, int N, int K, const uint4* __restrict__ gtab,
                                              int cmin = 1, int cmax = 1 << 30) {
    static_assert(MT >= 1 && MT <= 8, "decode / verify widths");
    const int u = blockIdx.y;
    if (u >= *units_n) return;
    const UnitT U = units[u];
    if (U.cnt < cmin || U.cnt > cmax) return;
    extern __shared__ __align__(16) uint8_t d2r_smem[];
    d2r_prologue<F, MT>(U, d2r_smem, X, x_by_pair, pair_tok, K, gtab);
    const uint8_t* stab = d2r_smem;
    const uint8_t* xst = d2r_smem + d2_tab_bytes(F);
    const size_t SB = kqm_stage_bytes(K);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    if (tile * 16 >= N) return;
    constexpr int NE = MT == 1 ? 1 : 2;
    const uint8_t* xg = xst + min(g, MT - 1) * SB;
    const float* xsn[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) xsn[e] = reinterpret_cast<const float*>(xst + min(2 * t + e, MT - 1) * SB + kqm_xb_bytes(K));
    const int nh = R / 256, nl = K / 256 - nh;
    float aq[2][NE], ad[2][NE], mt[2][MT];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int e = 0; e < NE; ++e) aq[h][e] = ad[h][e] = 0.f;
        #pragma unroll
        for (int n = 0; n < MT; ++n) mt[h][n] = 0.f;
    }
    const float* xm0 = reinterpret_cast<const float*>(xst + kqm_xb_bytes(K)) + K / 32;
    kqm_tile<QT, MT, true>(aq, mt, hi.w2[U.e], (size_t)tile * nh, (size_t)(N / 16) * nh, nh, xg, xsn, xm0, (int)(SB / 4));
    d2m_tile<F, NE, SM, true>(ad, lo.w2[U.e], (size_t)tile * nl, (size_t)(N / 16) * nl, nl, nh, stab, d2_lane_r(F, t), d2_lane_hb(F, t),
                              xg, xsn, lane & ~3);
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int e = 0; e < NE; ++e) {
            const int n = 2 * t + e, row = tile * 16 + g + 8 * h;
            const float v = kqm_value<QT, MT>(aq, mt, h, e, min(n, MT - 1)) + ad[h][e];
            if (n >= MT || n >= U.cnt || row >= N) continue;
            out[(size_t)(U.start + n) * ldo + row] = bf16r(v);
        }
}

} // namespace v41g
