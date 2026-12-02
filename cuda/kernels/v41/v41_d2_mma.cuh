// v41_d2_mma.cuh — routed-expert GEMV for the D2 "e4m3-lattice" formats (IQ2_XXS / IQ2_XS / IQ1_M class)
// on fp8 tensor cores (mma.m16n8k16 e4m3), built on the k_kqm skeleton (v41_kq_mma.cuh).
//
// WHY. The K288 recipe (strategy report §3) puts ~95% of the routed experts at 1.75-2.31 bpw on ggml's IQ
// lattices. ggml decodes those through int8 dp4a; our expert inputs are e4m3 (act_quant_fp8), and the
// mma.e4m3 path is the one that streams at ~200 GB/s on Thor (k_kqm). D2 makes the IQ grids mma-native:
//   * the IQ2 grid magnitudes {8, 25, 43} are re-fit to e4m3-exact values (D2_LV_*, chosen by quantization
//     error in tools/d2/d2_ref.py refit); IQ1_M's {-1, 0, 1} + -1/8 shift is e4m3-exact as is, so D2 IQ1_M is
//     ggml IQ1_M bit for bit;
//   * a shared-memory table maps (grid index, 4 sign/shift bits, half) to 4 e4m3 bytes = one A-fragment
//     register, signs and the IQ1 shift folded in (e4m3 is sign-magnitude): one SHF + one LOP3 + one LDS per
//     4 weights, no conversion, no int8 negate;
//   * the per-16/32 sub-scale x the fp16 superblock d is applied per mma in fp32, exactly like k_kqm's scale.
// Every element's arithmetic is independent of how many tokens share the unit (mma columns are independent
// and the epilogue is per column), so M = 1..8 are bitwise identical, verify == AR.
//
// FRAGMENT ORDER. Rows in 16-row tiles, K in 256-weight superblocks; idx = tile * nsb + sb, cnt = tiles * nsb.
// mma step j (0..15) of a superblock covers weights 16j..16j+15 = ggml entries 2j (lanes t = 0, 1) and 2j+1
// (t = 2, 3); lane 4g + t holds rows g and g+8, weights 16j + 4t .. +3 (natural order, so x is staged exactly
// as k_kqm stages it), i.e. half (t & 1) of its entry.
//
// SIGN RE-CODING (IQ2). ggml stores 7 sign bits b0..b6 (b7 = even parity). D2 stores c = b0 b1 b2 p b4 b5 b6
// with p = b0^b1^b2^b3: signs 0..3 are a function of c0..c3 and signs 4..7 of c3..c6, so each half-entry is
// a contiguous 12/13-bit table index (4 sign bits + grid index).
//
// LAYOUTS (bytes; all planes 16-byte aligned; per idx unless noted)
//  IQ2_XXS 1056 = 16 x 66: E [b 0..7][g 0..7][4 u32: (g,2b) (g,2b+1) (g+8,2b) (g+8,2b+1)] 1024 B, each u32 =
//          entry 2j (15 b: c0..3 | grid8 << 4 | c4..6 << 12) | entry 2j+1 << 15 | 2 bits of the 4-bit block
//          scale << 30 (step 2b: bits 0-1, step 2b+1: bits 2-3);  D at cnt*1024: [g] u32 d_g | d_g+8 << 16.
//          weight = d * (0.5 + ls) / 4 * level.
//  IQ2_XS  1184 = 16 x 74: E as above, u32 = entry 2j (16 b: c0..3 | grid9 << 4 | c4..6 << 13) | entry 2j+1 << 16;
//          S at cnt*1024: [g] u64 row g, u64 row g+8 (16 x 4-bit step scales); D at cnt*1152 as above.
//  IQ1_M    896 = 16 x 56: E [c 0..2][g 0..7][p 0..1][4 u32] 768 B; the 12 u32 of lane pair (g, p) are the 192-bit
//          streams of row g then row g+8, entry 2j + p (12 b: grid11 | shift-negative << 11) at bit 12j;
//          S at cnt*768: [g] u64 row g, u64 row g+8 (16 x 3-bit step scales at 3j, fp16 d at bit 48).
//          weight = d * (2 ls + 1) * (grid + (neg ? -1/8 : 1/8)).
//  Every warp load instruction reads >= 128 contiguous bytes (the 64-B-stride trap in DECODE_PARITY §10).
//
// TABLES (shared memory, built by d2_build_table, 32 / 64 / 32 KiB):
//  IQ2_XXS u32 T[h][4096] at (h << 14) | idx << 2 ; IQ2_XS T[h][8192] at (h << 15) | idx << 2 ;
//  IQ1_M T[idx12][h] at idx12 << 3 | h << 2 (the two halves of an entry share a bank pair).
//  Lane field: rotate the word right by r_t so the field lands at bit 2 (IQ2) / 3 (IQ1), mask, OR the half.
#pragma once
#include "v41_gemv.cuh"
#include "v41_kq_fast.cuh"
#include "v41_d2_grids.h"
#include <vector>

namespace v41g {

enum { D2_XXS = 0, D2_XS = 1, D2_IQ1M = 2 };
constexpr int D2_ROWS_PER_CTA = 128;                  // 8 warps x one 16-row tile

__host__ __device__ constexpr int d2_tab_bytes(int f) { return f == D2_XS ? 65536 : 32768; }
__host__ __device__ constexpr int d2_row_sb_bytes(int f) { return f == D2_XXS ? 66 : f == D2_XS ? 74 : 56; }
__host__ __device__ constexpr size_t d2_tensor_bytes(int f, int rows, int K) { return (size_t)rows * (K / 256) * d2_row_sb_bytes(f); }
// per staged token: x bytes in B-fragment order (k_kqm's), then K/32 fp32 scales
__host__ __device__ constexpr size_t d2_xb_bytes(int K) { return (size_t)K + 16; }
__host__ __device__ constexpr size_t d2_stage_bytes(int K) { return d2_xb_bytes(K) + (size_t)K / 32 * 4; }
__host__ __device__ constexpr size_t d2_smem_bytes(int f, int MT, int K) { return d2_tab_bytes(f) + (size_t)MT * d2_stage_bytes(K); }

// ------------------------------------------------------------------------------------------- table
// host: the shared-memory table as u32 words (byte i of a word = weight 4h + i of the entry)
static inline uint8_t d2_e4m3_byte_host(float v) {       // exact values only (grid levels, IQ1 +-1/8 shifts)
    const float a = fabsf(v);
    for (int b = 0; b < 0x7F; ++b) {
        const int e = (b >> 3) & 15, m = b & 7;
        const float x = e == 0 ? m / 8.f * ldexpf(1.f, -6) : (1.f + m / 8.f) * ldexpf(1.f, e - 7);
        if (x == a) return (uint8_t)(b | (v < 0 ? 0x80 : 0));
    }
    return 0x7F;                                        // NaN: never produced for the levels in v41_d2_grids.h
}
static inline std::vector<uint32_t> d2_build_table(int f) {
    std::vector<uint32_t> T(d2_tab_bytes(f) / 4, 0u);
    if (f == D2_IQ1M) {
        for (int idx = 0; idx < 4096; ++idx) {
            const uint64_t gw = d2_iq1s_grid[idx & 2047];
            for (int h = 0; h < 2; ++h) {
                uint32_t w = 0;
                for (int i = 0; i < 4; ++i) {
                    const int8_t q = (int8_t)(uint8_t)(gw >> (8 * (4 * h + i)));
                    w |= (uint32_t)d2_e4m3_byte_host((float)q + (idx >> 11 ? -0.125f : 0.125f)) << (8 * i);
                }
                T[idx * 2 + h] = w;
            }
        }
        return T;
    }
    const int gb = f == D2_XXS ? 8 : 9, n = 1 << (gb + 4);
    const uint64_t* grid = f == D2_XXS ? d2_iq2xxs_grid : d2_iq2xs_grid;
    const uint8_t* lvb = f == D2_XXS ? D2_LVB_XXS : D2_LVB_XS;
    for (int h = 0; h < 2; ++h)
        for (int idx = 0; idx < n; ++idx) {
            int g, sb[4];
            if (h == 0) {
                const int c = idx & 15; g = (idx >> 4) & ((1 << gb) - 1);
                sb[0] = c & 1; sb[1] = (c >> 1) & 1; sb[2] = (c >> 2) & 1; sb[3] = ((c >> 3) & 1) ^ sb[0] ^ sb[1] ^ sb[2];
            } else {
                const int p = idx & 1, c = idx >> (gb + 1); g = (idx >> 1) & ((1 << gb) - 1);
                sb[0] = c & 1; sb[1] = (c >> 1) & 1; sb[2] = (c >> 2) & 1; sb[3] = p ^ sb[0] ^ sb[1] ^ sb[2];
            }
            uint32_t w = 0;
            for (int i = 0; i < 4; ++i) {
                const int mag = (int)((grid[g] >> (8 * (4 * h + i))) & 0xFF);
                const int lv = mag == 0x08 ? 0 : mag == 0x19 ? 1 : 2;
                w |= (uint32_t)(lvb[lv] | (sb[i] ? 0x80 : 0)) << (8 * i);
            }
            T[h * n + idx] = w;
        }
    return T;
}

// --------------------------------------------------------------------------------------- staging
__device__ __forceinline__ void d2_stage_row(uint8_t* dst, const XSrc& X, int row, int K) {
    uint32_t* xb = reinterpret_cast<uint32_t*>(dst);
    float* xs = reinterpret_cast<float*>(dst + d2_xb_bytes(K));
    const uint32_t* src = reinterpret_cast<const uint32_t*>(X.xq + (size_t)row * X.ldx);
    for (int w = threadIdx.x; w < K / 4; w += blockDim.x) {
        const int k0 = 4 * w, s = k0 >> 8, r = k0 & 255, sb = r >> 4, t = (r >> 2) & 3;
        xb[(s * 4 + t) * 16 + sb] = src[w];
    }
    for (int c = threadIdx.x; c < K / 32; c += blockDim.x) xs[c] = X.xs[(size_t)row * (X.ldx / 32) + c];
}

// ------------------------------------------------------------------------------------- weight words
template <int F> struct D2Ld;
template <> struct D2Ld<D2_XXS> { uint4 E[8]; uint32_t dw; };
template <> struct D2Ld<D2_XS> { uint4 E[8]; uint4 S; uint32_t dw; };
template <> struct D2Ld<D2_IQ1M> { uint4 E[3]; uint4 S; };

__device__ __forceinline__ uint32_t u4c(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

template <int F>
__device__ __forceinline__ void d2_load(D2Ld<F>& L, const uint8_t* __restrict__ W, size_t idx, size_t cnt, int g, int p) {
    if constexpr (F == D2_IQ1M) {
        const uint4* e = reinterpret_cast<const uint4*>(W + idx * 768) + g * 2 + p;
        #pragma unroll
        for (int c = 0; c < 3; ++c) L.E[c] = e[c * 16];
        L.S = *(reinterpret_cast<const uint4*>(W + cnt * 768 + idx * 128) + g);
    } else {
        const uint4* e = reinterpret_cast<const uint4*>(W + idx * 1024) + g;
        #pragma unroll
        for (int b = 0; b < 8; ++b) L.E[b] = e[b * 8];
        if constexpr (F == D2_XS) {
            L.S = *(reinterpret_cast<const uint4*>(W + cnt * 1024 + idx * 128) + g);
            L.dw = *(reinterpret_cast<const uint32_t*>(W + cnt * 1152 + idx * 32) + g);
        } else {
            L.dw = *(reinterpret_cast<const uint32_t*>(W + cnt * 1024 + idx * 32) + g);
        }
    }
}

// A-fragment word for (step j, row half hr): 4 e4m3 bytes, sign/shift applied. r = lane rotate, hb = half base.
template <int F>
__device__ __forceinline__ uint32_t d2_aword(const D2Ld<F>& L, const uint8_t* stab, int j, int hr, uint32_t r, uint32_t hb) {
    if constexpr (F == D2_IQ1M) {
        const int o = 12 * j, k = o >> 5, bo = o & 31, base = 6 * hr;
        const uint32_t w0 = u4c(L.E[(base + k) >> 2], (base + k) & 3);
        uint32_t v;
        if (bo + 12 <= 32) v = __funnelshift_r(w0, w0, (bo - 3) & 31);
        else { const uint32_t w1 = u4c(L.E[(base + k + 1) >> 2], (base + k + 1) & 3); v = __funnelshift_r(w0, w1, bo - 3); }
        return *reinterpret_cast<const uint32_t*>(stab + ((v & 0x7FF8u) | hb));
    } else {
        const uint32_t w = u4c(L.E[j >> 1], 2 * hr + (j & 1));
        constexpr uint32_t M = F == D2_XXS ? 0x3FFCu : 0x7FFCu;
        return *reinterpret_cast<const uint32_t*>(stab + ((__funnelshift_r(w, w, r) & M) | hb));
    }
}

// Sub-scales with d folded in, exact in fp32: m = f * A + B with f = 1 + s/16 (IQ2: m = (0.5 + s) d/4,
// A = 4d, B = -3.875d) or f = 1 + s/8 (IQ1_M: m = (2s + 1) d, A = 16d, B = -15d); f is built by OR-ing the
// scale bits into the mantissa of 1.0f, so a scale costs ~3 ops and no int->float conversion.
template <int F>
__device__ __forceinline__ void d2_sb_consts(const D2Ld<F>& L, float (&A)[2], float (&B)[2]) {
    #pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        if constexpr (F == D2_IQ1M) {
            const float d = f16_lo((hr ? L.S.w : L.S.y) >> 16);
            A[hr] = 16.f * d; B[hr] = -15.f * d;
        } else {
            const float d = f16_lo(L.dw >> (16 * hr));
            A[hr] = 4.f * d; B[hr] = -3.875f * d;
        }
    }
}
// place bits [o, o + n) of w at bit `at` (compile-time o, at)
__device__ __forceinline__ uint32_t d2_bits_at(uint32_t w, int o, int at) { return o >= at ? w >> (o - at) : w << (at - o); }

// on-the-fly scale for step j (XS / IQ1M) or block j (XXS), row half hr (compile-time j, hr)
template <int F>
__device__ __forceinline__ float d2_scale(const D2Ld<F>& L, int j, int hr, const float (&A)[2], const float (&B)[2]) {
    uint32_t fb;
    if constexpr (F == D2_XXS) {
        const uint32_t w0 = u4c(L.E[j], 2 * hr), w1 = u4c(L.E[j], 2 * hr + 1);
        fb = 0x3F800000u | ((w0 >> 11) & 0x00180000u) | ((w1 >> 9) & 0x00600000u);
    } else if constexpr (F == D2_XS) {
        const uint32_t w = j < 8 ? (hr ? L.S.z : L.S.x) : (hr ? L.S.w : L.S.y);
        fb = 0x3F800000u | (d2_bits_at(w, 4 * (j & 7), 19) & 0x00780000u);
    } else {
        const uint32_t lo = hr ? L.S.z : L.S.x, hi = hr ? L.S.w : L.S.y;
        const int o = 3 * j;
        const uint32_t v = o + 3 <= 32 ? d2_bits_at(lo, o, 20) : o >= 32 ? d2_bits_at(hi, o - 32, 20)
                                                               : d2_bits_at(__funnelshift_r(lo, hi, o), 0, 20);
        fb = 0x3F800000u | (v & 0x00700000u);
    }
    return fmaf(__uint_as_float(fb), A[hr], B[hr]);
}

// this lane's quarter of the scales (shuffle mode): XXS q[hr][i] = block 2t + i (i < 2); XS / IQ1M q[hr][i] = step 4t + i
template <int F>
__device__ __forceinline__ void d2_scales_q(const D2Ld<F>& L, int t, const float (&A)[2], const float (&B)[2], float (&q)[2][4]) {
    #pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        if constexpr (F == D2_XXS) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 v = t == 0 ? (i ? L.E[1] : L.E[0]) : t == 1 ? (i ? L.E[3] : L.E[2]) : t == 2 ? (i ? L.E[5] : L.E[4]) : (i ? L.E[7] : L.E[6]);
                const uint32_t w0 = hr ? v.z : v.x, w1 = hr ? v.w : v.y;
                const uint32_t fb = 0x3F800000u | ((w0 >> 11) & 0x00180000u) | ((w1 >> 9) & 0x00600000u);
                q[hr][i] = fmaf(__uint_as_float(fb), A[hr], B[hr]);
            }
        } else if constexpr (F == D2_XS) {
            const uint32_t sw = hr ? (t >> 1 ? L.S.w : L.S.z) : (t >> 1 ? L.S.y : L.S.x);
            const uint32_t v = sw >> (16 * (t & 1));
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                q[hr][i] = fmaf(__uint_as_float(0x3F800000u | (d2_bits_at(v, 4 * i, 19) & 0x00780000u)), A[hr], B[hr]);
        } else {
            const uint64_t u = hr ? ((uint64_t)L.S.w << 32 | L.S.z) : ((uint64_t)L.S.y << 32 | L.S.x);
            const uint32_t v = (uint32_t)(u >> (12 * t));
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                q[hr][i] = fmaf(__uint_as_float(0x3F800000u | (d2_bits_at(v, 3 * i, 20) & 0x00700000u)), A[hr], B[hr]);
        }
    }
}

__device__ __forceinline__ void d2_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    d[0] = d[1] = d[2] = d[3] = 0.f;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void d2_mma_acc(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
}

// ------------------------------------------------------------------------------------------- GEMV
// grid (ceil(N / (128 RT)), max units); same unit contract as k_kqm (MT <= 8 tokens per unit). gtab = the
// format's table in global memory (d2_build_table), copied to shared memory once per CTA.
// one superblock of k_d2m / k_d2p for one lane; callers accumulate superblocks in ascending order
template <int F, int NE, int SM>
__device__ __forceinline__ void d2m_sb(const D2Ld<F>& cur, int s, const uint8_t* stab, uint32_t r, uint32_t hb,
                                       const uint8_t* xg, const float* const (&xsn)[2], int src_q, float (&acc)[2][NE]) {
    const int t = threadIdx.x & 3;
    float A[2], B[2], m[2][4];
    d2_sb_consts<F>(cur, A, B);
    if (SM == 0) d2_scales_q<F>(cur, t, A, B, m);
    uint32_t xb[16];
    {
        const uint4* x4 = reinterpret_cast<const uint4*>(xg + (size_t)(s * 4 + t) * 64);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { const uint4 v = x4[i]; xb[4 * i] = v.x; xb[4 * i + 1] = v.y; xb[4 * i + 2] = v.z; xb[4 * i + 3] = v.w; }
    }
    float xs[NE][8];
    #pragma unroll
    for (int e = 0; e < NE; ++e) {
        const float4* q = reinterpret_cast<const float4*>(xsn[e] + s * 8);
        const float4 a = q[0], b = q[1];
        xs[e][0] = a.x; xs[e][1] = a.y; xs[e][2] = a.z; xs[e][3] = a.w; xs[e][4] = b.x; xs[e][5] = b.y; xs[e][6] = b.z; xs[e][7] = b.w;
    }
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const int j0 = 2 * b, j1 = 2 * b + 1;
        const uint32_t a00 = d2_aword<F>(cur, stab, j0, 0, r, hb), a01 = d2_aword<F>(cur, stab, j0, 1, r, hb);
        const uint32_t a10 = d2_aword<F>(cur, stab, j1, 0, r, hb), a11 = d2_aword<F>(cur, stab, j1, 1, r, hb);
        if constexpr (F == D2_XXS) {
            float D[4];
            d2_mma(D, a00, a01, xb[j0]);
            d2_mma_acc(D, a10, a11, xb[j1]);
            const float s0 = SM ? d2_scale<F>(cur, b, 0, A, B) : __shfl_sync(0xffffffffu, m[0][b & 1], src_q | (b >> 1));
            const float s1 = SM ? d2_scale<F>(cur, b, 1, A, B) : __shfl_sync(0xffffffffu, m[1][b & 1], src_q | (b >> 1));
            #pragma unroll
            for (int e = 0; e < NE; ++e) {
                acc[0][e] = fmaf(s0, D[e] * xs[e][b], acc[0][e]);
                acc[1][e] = fmaf(s1, D[2 + e] * xs[e][b], acc[1][e]);
            }
        } else {
            float D0[4], D1[4];
            d2_mma(D0, a00, a01, xb[j0]);
            d2_mma(D1, a10, a11, xb[j1]);
            const float s00 = SM ? d2_scale<F>(cur, j0, 0, A, B) : __shfl_sync(0xffffffffu, m[0][j0 & 3], src_q | (j0 >> 2));
            const float s10 = SM ? d2_scale<F>(cur, j0, 1, A, B) : __shfl_sync(0xffffffffu, m[1][j0 & 3], src_q | (j0 >> 2));
            const float s01 = SM ? d2_scale<F>(cur, j1, 0, A, B) : __shfl_sync(0xffffffffu, m[0][j1 & 3], src_q | (j1 >> 2));
            const float s11 = SM ? d2_scale<F>(cur, j1, 1, A, B) : __shfl_sync(0xffffffffu, m[1][j1 & 3], src_q | (j1 >> 2));
            #pragma unroll
            for (int e = 0; e < NE; ++e) {
                acc[0][e] = fmaf(fmaf(s01, D1[e], s00 * D0[e]), xs[e][b], acc[0][e]);
                acc[1][e] = fmaf(fmaf(s11, D1[2 + e], s10 * D0[2 + e]), xs[e][b], acc[1][e]);
            }
        }
    }
}

// one 16-row tile: acc += superblocks 0..nsb-1 of the tile at weight idx `base` (ascending), x superblock sx0 + s.
// k_d2m, the tier-rung kernels (v41_d2_pool.cuh) and nothing else run D2 math, so they agree bit for bit.
template <int F, int NE, int SM, bool PF>
__device__ __forceinline__ void d2m_tile(float (&acc)[2][NE], const uint8_t* __restrict__ W, size_t base, size_t cnt, int nsb,
                                         int sx0, const uint8_t* stab, uint32_t r, uint32_t hb, const uint8_t* xg,
                                         const float* const (&xsn)[2], int src_q) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    D2Ld<F> cur, nxt;
    if (PF) d2_load<F>(cur, W, base, cnt, g, t >> 1);
    for (int s = 0; s < nsb; ++s) {
        if (PF) { if (s + 1 < nsb) d2_load<F>(nxt, W, base + s + 1, cnt, g, t >> 1); }
        else d2_load<F>(cur, W, base + s, cnt, g, t >> 1);
        d2m_sb<F, NE, SM>(cur, sx0 + s, stab, r, hb, xg, xsn, src_q, acc);
        if (PF) cur = nxt;
    }
}

template <int F, int MT, class UnitT, int RT = 1, bool PF = true, int SM = 0>
__global__ void __launch_bounds__(256, 2) k_d2m(float* __restrict__ out, int ldo, XSrc X, bool x_by_pair,
                                                const UnitT* units, const int* units_n, const int* pair_tok,
                                                KQTab tab, int N, int K, const uint4* __restrict__ gtab,
                                                int cmin = 1, int cmax = 1 << 30) {
    static_assert(MT >= 1 && MT <= 8, "decode / verify widths");
    const int u = blockIdx.y;
    if (u >= *units_n) return;
    const UnitT U = units[u];
    if (U.cnt < cmin || U.cnt > cmax) return;
    extern __shared__ __align__(16) uint8_t d2_smem[];
    uint8_t* stab = d2_smem;
    uint8_t* xst = d2_smem + d2_tab_bytes(F);
    for (int i = threadIdx.x; i < d2_tab_bytes(F) / 16; i += blockDim.x) reinterpret_cast<uint4*>(stab)[i] = gtab[i];
    const size_t SB = d2_stage_bytes(K);
    for (int n = 0; n < MT; ++n) {
        const int p = U.start + min(n, U.cnt - 1);
        d2_stage_row(xst + n * SB, X, x_by_pair ? p : pair_tok[p], K);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint32_t r = F == D2_XXS ? (uint32_t)(15 * (t >> 1) + 3 * (t & 1) - 2) & 31u
                     : F == D2_XS ? (uint32_t)(16 * (t >> 1) + 3 * (t & 1) - 2) & 31u : 0u;
    const uint32_t hb = F == D2_XXS ? (uint32_t)(t & 1) << 14 : F == D2_XS ? (uint32_t)(t & 1) << 15 : (uint32_t)(t & 1) << 2;
    constexpr int NE = MT == 1 ? 1 : 2;
    const uint8_t* xg = xst + min(g, MT - 1) * SB;
    const float* xsn[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) xsn[e] = reinterpret_cast<const float*>(xst + min(2 * t + e, MT - 1) * SB + d2_xb_bytes(K));
    const int src_q = lane & ~3;
    for (int rr = 0; rr < RT; ++rr) {
        const int tile = (blockIdx.x * RT + rr) * 8 + warp;
        if (tile * 16 >= N) return;
        const uint8_t* W; int lt, mrows;
        if (tab.pass == 0) {
            const bool up = tile * 16 >= v41::MOE_INTER;
            W = up ? tab.w3[U.e] : tab.w1[U.e]; lt = up ? tile - v41::MOE_INTER / 16 : tile; mrows = v41::MOE_INTER;
        } else { W = tab.w2[U.e]; lt = tile; mrows = N; }
        const int nsb = K / 256;
        const size_t cnt = (size_t)(mrows / 16) * nsb;
        float acc[2][NE];
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int e = 0; e < NE; ++e) acc[h][e] = 0.f;
        d2m_tile<F, NE, SM, PF>(acc, W, (size_t)lt * nsb, cnt, nsb, 0, stab, r, hb, xg, xsn, src_q);
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int e = 0; e < NE; ++e) {
                const int n = 2 * t + e, row = tile * 16 + g + 8 * h;
                if (n >= MT || n >= U.cnt || row >= N) continue;
                out[(size_t)(U.start + n) * ldo + row] = bf16r(acc[h][e]);
            }
    }
}

// ------------------------------------------------------------------------------ persistent variant
// k_d2p: grid = resident CTAs (2 / SM). The shared table is loaded once per CTA instead of once per 128 rows, and
// work items (unit, 128/KS-row block) are dealt out contiguously, so x is restaged only when the unit changes.
// KS = 2 splits each 16-row tile's superblocks into two halves on two warps (warps 0-3 / 4-7) and adds the halves
// in a fixed order through shared memory: 2x finer items (wave quantization 5.4 -> 10.8 items per CTA on gate|up).
// Per-element arithmetic is still independent of M.
__host__ __device__ constexpr size_t d2p_red_bytes(int KS) { return KS > 1 ? 4 * 32 * 4 * 4 : 0; }
__host__ __device__ constexpr size_t d2p_smem_bytes(int f, int MT, int K, int KS) { return d2_smem_bytes(f, MT, K) + d2p_red_bytes(KS); }

template <int F, int MT, class UnitT, int KS = 1, int SM = 1>
__global__ void __launch_bounds__(256, 2) k_d2p(float* __restrict__ out, int ldo, XSrc X, bool x_by_pair,
                                                const UnitT* units, const int* units_n, const int* pair_tok,
                                                KQTab tab, int N, int K, const uint4* __restrict__ gtab,
                                                int cmin = 1, int cmax = 1 << 30) {
    static_assert(MT >= 1 && MT <= 8 && (KS == 1 || KS == 2), "decode / verify widths");
    extern __shared__ __align__(16) uint8_t d2_smem[];
    uint8_t* stab = d2_smem;
    uint8_t* xst = d2_smem + d2_tab_bytes(F);
    const size_t SB = d2_stage_bytes(K);
    float* red = reinterpret_cast<float*>(xst + MT * SB);
    for (int i = threadIdx.x; i < d2_tab_bytes(F) / 16; i += blockDim.x) reinterpret_cast<uint4*>(stab)[i] = gtab[i];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    constexpr int TPI = 8 / KS;                                   // 16-row tiles per item
    const int wt = warp % TPI, kh = warp / TPI;
    const uint32_t r = F == D2_XXS ? (uint32_t)(15 * (t >> 1) + 3 * (t & 1) - 2) & 31u
                     : F == D2_XS ? (uint32_t)(16 * (t >> 1) + 3 * (t & 1) - 2) & 31u : 0u;
    const uint32_t hb = F == D2_XXS ? (uint32_t)(t & 1) << 14 : F == D2_XS ? (uint32_t)(t & 1) << 15 : (uint32_t)(t & 1) << 2;
    constexpr int NE = MT == 1 ? 1 : 2;
    const uint8_t* xg = xst + min(g, MT - 1) * SB;
    const float* xsn[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) xsn[e] = reinterpret_cast<const float*>(xst + min(2 * t + e, MT - 1) * SB + d2_xb_bytes(K));
    const int src_q = lane & ~3;
    const int nu = *units_n, ipu = (N + 16 * TPI - 1) / (16 * TPI), nitems = nu * ipu;
    const int i0 = (int)((long)nitems * blockIdx.x / gridDim.x), i1 = (int)((long)nitems * (blockIdx.x + 1) / gridDim.x);
    const int nsb = K / 256, s0 = kh * nsb / KS, s1 = (kh + 1) * nsb / KS;
    int cu = -1;
    for (int it = i0; it < i1; ++it) {
        const int u = it / ipu, ib = it - u * ipu;
        const UnitT U = units[u];
        if (U.cnt < cmin || U.cnt > cmax) continue;               // uniform over the CTA
        if (u != cu || KS > 1) __syncthreads();                   // previous x / red readers are done
        if (u != cu) {
            for (int n = 0; n < MT; ++n) {
                const int p = U.start + min(n, U.cnt - 1);
                d2_stage_row(xst + n * SB, X, x_by_pair ? p : pair_tok[p], K);
            }
            __syncthreads();
            cu = u;
        }
        const int tile = ib * TPI + wt;
        const bool live = tile * 16 < N;
        float acc[2][NE];
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int e = 0; e < NE; ++e) acc[h][e] = 0.f;
        if (live) {
            const uint8_t* W; int lt, mrows;
            if (tab.pass == 0) {
                const bool up = tile * 16 >= v41::MOE_INTER;
                W = up ? tab.w3[U.e] : tab.w1[U.e]; lt = up ? tile - v41::MOE_INTER / 16 : tile; mrows = v41::MOE_INTER;
            } else { W = tab.w2[U.e]; lt = tile; mrows = N; }
            const size_t cnt = (size_t)(mrows / 16) * nsb, base = (size_t)lt * nsb;
            D2Ld<F> L0, L1;
            d2_load<F>(L0, W, base + s0, cnt, g, t >> 1);
            int s = s0;
            for (; s + 1 < s1; s += 2) {
                d2_load<F>(L1, W, base + s + 1, cnt, g, t >> 1);
                d2m_sb<F, NE, SM>(L0, s, stab, r, hb, xg, xsn, src_q, acc);
                if (s + 2 < s1) d2_load<F>(L0, W, base + s + 2, cnt, g, t >> 1);
                d2m_sb<F, NE, SM>(L1, s + 1, stab, r, hb, xg, xsn, src_q, acc);
            }
            if (s < s1) d2m_sb<F, NE, SM>(L0, s, stab, r, hb, xg, xsn, src_q, acc);
        }
        if constexpr (KS > 1) {
            if (kh == 1) {
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    #pragma unroll
                    for (int e = 0; e < NE; ++e) red[((wt * 32 + lane) * 2 + h) * 2 + e] = acc[h][e];
            }
            __syncthreads();
            if (kh == 1) continue;
            #pragma unroll
            for (int h = 0; h < 2; ++h)
                #pragma unroll
                for (int e = 0; e < NE; ++e) acc[h][e] = acc[h][e] + red[((wt * 32 + lane) * 2 + h) * 2 + e];
        }
        if (!live) continue;
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int e = 0; e < NE; ++e) {
                const int n = 2 * t + e, row = tile * 16 + g + 8 * h;
                if (n >= MT || n >= U.cnt || row >= N) continue;
                out[(size_t)(U.start + n) * ldo + row] = bf16r(acc[h][e]);
            }
    }
}

// ------------------------------------------------------------------------------ f16 HMMA variant
// sm_110a has no native e4m3 mma.sync: ptxas lowers mma.m16n8k16.e4m3 to 6 F2FP.F16.E4M3.UNPACK_B + 2 HMMA.1688
// + 2 FADD (SASS of k_kqm and k_d2m). k_d2h stages x once per CTA as f16 (e4m3 -> f16 is exact) and unpacks only
// the A words (2 F2FP per 4 weights), then issues one native HMMA.16816.F32 per step. Products and the fp32 sums
// are of the same exact values; the per-element arithmetic is still independent of M.
// x layout per token: 16-byte chunk (s * 8 + c) * 4 + t = f16 x of steps 2c and 2c+1, weights 16 j + 4t .. +3
// (one chunk per lane per two steps, 4 lanes read 64 contiguous bytes); then the K/32 fp32 scales at d2h_xb_bytes.
// The token stride is 64 mod 128 bytes so the two tokens of an 8-lane LDS.128 phase hit disjoint banks.
__host__ __device__ constexpr size_t d2h_xb_bytes(int K) { return (size_t)K * 2; }
__host__ __device__ constexpr size_t d2h_stage_bytes(int K) {
    return (d2h_xb_bytes(K) + (size_t)K / 32 * 4 + 64 + 127) / 128 * 128 - 64;
}
__host__ __device__ constexpr size_t d2h_smem_bytes(int f, int MT, int K) { return d2_tab_bytes(f) + (size_t)MT * d2h_stage_bytes(K) + 64; }

__device__ __forceinline__ void d2h_stage_row(uint8_t* dst, const XSrc& X, int row, int K) {
    uint2* xh = reinterpret_cast<uint2*>(dst);
    float* xs = reinterpret_cast<float*>(dst + d2h_xb_bytes(K));
    const uint32_t* src = reinterpret_cast<const uint32_t*>(X.xq + (size_t)row * X.ldx);
    for (int w = threadIdx.x; w < K / 4; w += blockDim.x) {   // 4 e4m3 -> 4 f16 (8 B)
        const int k0 = 4 * w, s = k0 >> 8, r = k0 & 255, j = r >> 4, t = (r >> 2) & 3;
        const uint32_t v = src[w];
        const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xFFFF), __NV_E4M3);
        const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v >> 16), __NV_E4M3);
        uint2 o; o.x = (uint32_t)lo.x | (uint32_t)lo.y << 16; o.y = (uint32_t)hi.x | (uint32_t)hi.y << 16;
        xh[((s * 8 + (j >> 1)) * 4 + t) * 2 + (j & 1)] = o;
    }
    for (int c = threadIdx.x; c < K / 32; c += blockDim.x) xs[c] = X.xs[(size_t)row * (X.ldx / 32) + c];
}

__device__ __forceinline__ uint32_t d2_unpack(uint32_t w, bool hi) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(hi ? w >> 16 : w & 0xFFFF), __NV_E4M3);
    return (uint32_t)h.x | (uint32_t)h.y << 16;
}
__device__ __forceinline__ void d2h_mma(float (&d)[4], uint32_t ag, uint32_t ag8, uint32_t b0, uint32_t b1, bool acc) {
    const uint32_t a0 = d2_unpack(ag, false), a1 = d2_unpack(ag8, false), a2 = d2_unpack(ag, true), a3 = d2_unpack(ag8, true);
    if (!acc) d[0] = d[1] = d[2] = d[3] = 0.f;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// one superblock of k_d2h for one lane (s = superblock index); acc order is s-ascending in every caller
template <int F, int NE, int SM>
__device__ __forceinline__ void d2h_sb(const D2Ld<F>& cur, int s, const uint8_t* stab, uint32_t r, uint32_t hb,
                                       const uint4* xg, const float* const (&xsn)[2], int src_q, float (&acc)[2][NE]) {
    const int t = threadIdx.x & 3;
    float A[2], B[2], m[2][4];
    d2_sb_consts<F>(cur, A, B);
    if (SM == 0) d2_scales_q<F>(cur, t, A, B, m);
    float xs[NE][8];
    #pragma unroll
    for (int e = 0; e < NE; ++e) {
        const float4* q = reinterpret_cast<const float4*>(xsn[e] + s * 8);
        const float4 a = q[0], b = q[1];
        xs[e][0] = a.x; xs[e][1] = a.y; xs[e][2] = a.z; xs[e][3] = a.w; xs[e][4] = b.x; xs[e][5] = b.y; xs[e][6] = b.z; xs[e][7] = b.w;
    }
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const int j0 = 2 * b, j1 = 2 * b + 1;
        const uint4 xv = xg[(s * 8 + b) * 4];
        const uint32_t a00 = d2_aword<F>(cur, stab, j0, 0, r, hb), a01 = d2_aword<F>(cur, stab, j0, 1, r, hb);
        const uint32_t a10 = d2_aword<F>(cur, stab, j1, 0, r, hb), a11 = d2_aword<F>(cur, stab, j1, 1, r, hb);
        if constexpr (F == D2_XXS) {
            float D[4];
            d2h_mma(D, a00, a01, xv.x, xv.y, false);
            d2h_mma(D, a10, a11, xv.z, xv.w, true);
            const float s0 = SM ? d2_scale<F>(cur, b, 0, A, B) : __shfl_sync(0xffffffffu, m[0][b & 1], src_q | (b >> 1));
            const float s1 = SM ? d2_scale<F>(cur, b, 1, A, B) : __shfl_sync(0xffffffffu, m[1][b & 1], src_q | (b >> 1));
            #pragma unroll
            for (int e = 0; e < NE; ++e) {
                acc[0][e] = fmaf(s0, D[e] * xs[e][b], acc[0][e]);
                acc[1][e] = fmaf(s1, D[2 + e] * xs[e][b], acc[1][e]);
            }
        } else {
            float D0[4], D1[4];
            d2h_mma(D0, a00, a01, xv.x, xv.y, false);
            d2h_mma(D1, a10, a11, xv.z, xv.w, false);
            const float s00 = SM ? d2_scale<F>(cur, j0, 0, A, B) : __shfl_sync(0xffffffffu, m[0][j0 & 3], src_q | (j0 >> 2));
            const float s10 = SM ? d2_scale<F>(cur, j0, 1, A, B) : __shfl_sync(0xffffffffu, m[1][j0 & 3], src_q | (j0 >> 2));
            const float s01 = SM ? d2_scale<F>(cur, j1, 0, A, B) : __shfl_sync(0xffffffffu, m[0][j1 & 3], src_q | (j1 >> 2));
            const float s11 = SM ? d2_scale<F>(cur, j1, 1, A, B) : __shfl_sync(0xffffffffu, m[1][j1 & 3], src_q | (j1 >> 2));
            #pragma unroll
            for (int e = 0; e < NE; ++e) {
                acc[0][e] = fmaf(fmaf(s01, D1[e], s00 * D0[e]), xs[e][b], acc[0][e]);
                acc[1][e] = fmaf(fmaf(s11, D1[2 + e], s10 * D0[2 + e]), xs[e][b], acc[1][e]);
            }
        }
    }
}

template <int F, int MT, class UnitT, int RT = 1, bool PF = true, int SM = 0>
__global__ void __launch_bounds__(256, 2) k_d2h(float* __restrict__ out, int ldo, XSrc X, bool x_by_pair,
                                                const UnitT* units, const int* units_n, const int* pair_tok,
                                                KQTab tab, int N, int K, const uint4* __restrict__ gtab,
                                                int cmin = 1, int cmax = 1 << 30) {
    static_assert(MT >= 1 && MT <= 8, "decode / verify widths");
    const int u = blockIdx.y;
    if (u >= *units_n) return;
    const UnitT U = units[u];
    if (U.cnt < cmin || U.cnt > cmax) return;
    extern __shared__ __align__(16) uint8_t d2_smem[];
    uint8_t* stab = d2_smem;
    uint8_t* xst = d2_smem + d2_tab_bytes(F) + 64;
    for (int i = threadIdx.x; i < d2_tab_bytes(F) / 16; i += blockDim.x) reinterpret_cast<uint4*>(stab)[i] = gtab[i];
    const size_t SB = d2h_stage_bytes(K);
    for (int n = 0; n < MT; ++n) {
        const int p = U.start + min(n, U.cnt - 1);
        d2h_stage_row(xst + n * SB, X, x_by_pair ? p : pair_tok[p], K);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint32_t r = F == D2_XXS ? (uint32_t)(15 * (t >> 1) + 3 * (t & 1) - 2) & 31u
                     : F == D2_XS ? (uint32_t)(16 * (t >> 1) + 3 * (t & 1) - 2) & 31u : 0u;
    const uint32_t hb = F == D2_XXS ? (uint32_t)(t & 1) << 14 : F == D2_XS ? (uint32_t)(t & 1) << 15 : (uint32_t)(t & 1) << 2;
    constexpr int NE = MT == 1 ? 1 : 2;
    const uint4* xg = reinterpret_cast<const uint4*>(xst + min(g, MT - 1) * SB) + t;
    const float* xsn[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) xsn[e] = reinterpret_cast<const float*>(xst + min(2 * t + e, MT - 1) * SB + d2h_xb_bytes(K));
    const int src_q = lane & ~3;
    for (int rr = 0; rr < RT; ++rr) {
        const int tile = (blockIdx.x * RT + rr) * 8 + warp;
        if (tile * 16 >= N) return;
        const uint8_t* W; int lt, mrows;
        if (tab.pass == 0) {
            const bool up = tile * 16 >= v41::MOE_INTER;
            W = up ? tab.w3[U.e] : tab.w1[U.e]; lt = up ? tile - v41::MOE_INTER / 16 : tile; mrows = v41::MOE_INTER;
        } else { W = tab.w2[U.e]; lt = tile; mrows = N; }
        const int nsb = K / 256;
        const size_t cnt = (size_t)(mrows / 16) * nsb;
        float acc[2][NE];
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int e = 0; e < NE; ++e) acc[h][e] = 0.f;
        if (PF) {                                       // ping-pong register buffers: no per-superblock copies
            D2Ld<F> L0, L1;
            d2_load<F>(L0, W, (size_t)lt * nsb, cnt, g, t >> 1);
            int s = 0;
            for (; s + 1 < nsb; s += 2) {
                d2_load<F>(L1, W, (size_t)lt * nsb + s + 1, cnt, g, t >> 1);
                d2h_sb<F, NE, SM>(L0, s, stab, r, hb, xg, xsn, src_q, acc);
                if (s + 2 < nsb) d2_load<F>(L0, W, (size_t)lt * nsb + s + 2, cnt, g, t >> 1);
                d2h_sb<F, NE, SM>(L1, s + 1, stab, r, hb, xg, xsn, src_q, acc);
            }
            if (s < nsb) d2h_sb<F, NE, SM>(L0, s, stab, r, hb, xg, xsn, src_q, acc);
        } else {
            for (int s = 0; s < nsb; ++s) {
                D2Ld<F> L; d2_load<F>(L, W, (size_t)lt * nsb + s, cnt, g, t >> 1);
                d2h_sb<F, NE, SM>(L, s, stab, r, hb, xg, xsn, src_q, acc);
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int e = 0; e < NE; ++e) {
                const int n = 2 * t + e, row = tile * 16 + g + 8 * h;
                if (n >= MT || n >= U.cnt || row >= N) continue;
                out[(size_t)(U.start + n) * ldo + row] = bf16r(acc[h][e]);
            }
    }
}

// debug / golden: decode one tensor to fp32 through the same table + scale code path (one warp per idx)
template <int F>
__global__ void k_d2_dequant(float* __restrict__ w, const uint8_t* __restrict__ W, int rows, int K, const uint4* __restrict__ gtab) {
    extern __shared__ __align__(16) uint8_t d2_smem[];
    for (int i = threadIdx.x; i < d2_tab_bytes(F) / 16; i += blockDim.x) reinterpret_cast<uint4*>(d2_smem)[i] = gtab[i];
    __syncthreads();
    const int nsb = K / 256;
    const size_t cnt = (size_t)(rows / 16) * nsb;
    const size_t idx = (size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (idx >= cnt) return;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint32_t r = F == D2_XXS ? (uint32_t)(15 * (t >> 1) + 3 * (t & 1) - 2) & 31u
                     : F == D2_XS ? (uint32_t)(16 * (t >> 1) + 3 * (t & 1) - 2) & 31u : 0u;
    const uint32_t hb = F == D2_XXS ? (uint32_t)(t & 1) << 14 : F == D2_XS ? (uint32_t)(t & 1) << 15 : (uint32_t)(t & 1) << 2;
    D2Ld<F> L; d2_load<F>(L, W, idx, cnt, g, t >> 1);
    float A[2], B[2], q[2][4];
    d2_sb_consts<F>(L, A, B); d2_scales_q<F>(L, t, A, B, q);
    const int T = (int)(idx / nsb), s = (int)(idx % nsb);
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        #pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const uint32_t a = d2_aword<F>(L, d2_smem, j, hr, r, hb);
            const float sq = F == D2_XXS ? __shfl_sync(0xffffffffu, q[hr][(j >> 1) & 1], (lane & ~3) | (j >> 2))
                                         : __shfl_sync(0xffffffffu, q[hr][j & 3], (lane & ~3) | (j >> 2));
            const float so = d2_scale<F>(L, F == D2_XXS ? j >> 1 : j, hr, A, B);
            const float sc = so == sq ? so : __int_as_float(0x7fc00000);   // the two scale paths must agree (NaN if not)
            const int row = T * 16 + g + 8 * hr;
            #pragma unroll
            for (int i = 0; i < 4; ++i) w[(size_t)row * K + s * 256 + 16 * j + 4 * t + i] = sc * e4m3f((uint8_t)(a >> (8 * i)));
        }
}

} // namespace v41g
