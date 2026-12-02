// gate_d2_pool.cu — D2 integration items 2 (typed pools) and 3 (tier rungs), synthetic experts at V4.1 shapes.
//
//  A  pools, Q2_K only (the item-2 gate): the legacy single-format path (ExpertTab without pools, k_kqm) vs the
//     same experts split into 4 id-range pools -> moe_routed's y must be byte-identical (md5) at M = 1..8 and at
//     prefill widths (V41_KQT=0: k_kqt is tolerance-gated, not bitwise, and pools never use it). Also Q2_K|Q3_K
//     (w13 / w2 differ) and MXFP4-only.
//  B  pools, mixed (MXFP4 | Q2_K | Q3_K | IQ2_XS | IQ2_XXS | IQ1_M | T(Q2_K|IQ1_M) | T(Q3_K|IQ2_XXS)):
//     B1 every (token, expert) pair's gate|up row and down row in moe_routed's scratch == the single-format kernel
//        launched alone on that expert (k_kqm / k_d2m / k_d2r*; per-pool golden), bitwise;
//     B2 rows of an M-token call == the M = 1 call of that token (verify == AR), M = 2..8, 16, 32;
//     B3 splitting a pool in two changes nothing (md5).
//  C  rungs: gate|up rows of the hi part == k_kqm on the hi matrix, of the lo part == k_d2m on the lo matrix
//     (bitwise); down with a zero lo part == k_kqm over K = R, with a zero hi part == k_d2m over the last
//     2304 - R columns (bitwise); the mixed down vs fp64 over the dequantized matrix (tolerance as gate_d2);
//     M = 1..8 bitwise per kernel.
//
//   nvcc -O3 -std=c++17 -gencode arch=compute_110a,code=sm_110a --default-stream per-thread -I include -I kernels/v41 \
//        tests/gate_d2_pool.cu build/obj/v41_moe.o build/obj/v41_dense.o build/obj/v41_kqt.o build/obj/v41_tc5.o -lcuda -o build/gate_d2_pool
#include "v41_kernels.h"
#include "v41_config.h"
#include "v41_d2_pool.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <random>
#include <algorithm>

using namespace v41g;
using v41k::ExpertTab; using v41k::ExpertPool; using v41k::ExpertFmt;
#define CU(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
struct Unit { int e, start, cnt; };                       // == v41_moe.cu's
static const int I = v41::MOE_INTER, D = v41::DIM, TOPK = v41::N_ACT;

template <class T> static T* up(const void* h, size_t n) { T* d; CU(cudaMalloc(&d, n)); CU(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)); return d; }
template <class T> static std::vector<T> down_(const T* d, size_t n) { std::vector<T> h(n); CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
static uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }
static float e4m3_host(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    const float v = e == 0 ? m / 8.f * ldexpf(1.f, -6) : (1.f + m / 8.f) * ldexpf(1.f, e - 7);
    return s ? -v : v;
}
static uint64_t fnv(const void* p, size_t n) { const uint8_t* b = (const uint8_t*)p; uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; } return h; }

// ------------------------------------------------------------------------------------ random weights
static std::vector<uint8_t> rand_d2(int F, int rows, int K, std::mt19937& g, float dscale = 1.f) {
    const size_t n = d2_tensor_bytes(F, rows, K), cnt = (size_t)(rows / 16) * (K / 256);
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; i += 4) { const uint32_t r = g(); memcpy(&v[i], &r, std::min<size_t>(4, n - i)); }
    std::uniform_real_distribution<float> ud(0.0005f, 0.004f);
    if (F == D2_IQ1M) { for (size_t i = 0; i < cnt * 16; ++i) { const uint16_t d = f2h(ud(g) * dscale); memcpy(&v[cnt * 768 + i * 8 + 6], &d, 2); } }
    else { const size_t off = cnt * (F == D2_XS ? 1152 : 1024); for (size_t i = 0; i < cnt * 16; ++i) { const uint16_t d = f2h(ud(g) * dscale); memcpy(&v[off + i * 2], &d, 2); } }
    return v;
}
static std::vector<uint8_t> rand_kq(int QT, int rows, int K, std::mt19937& g, float dscale = 1.f) {   // ggml AoS
    const int nsb = K / 256, BB = QT == 2 ? 84 : 110; std::vector<uint8_t> v((size_t)rows * nsb * BB);
    for (auto& b : v) b = (uint8_t)g();
    std::uniform_real_distribution<float> ud(0.0005f, 0.004f);
    for (size_t s = 0; s < (size_t)rows * nsb; ++s) {
        if (QT == 2) { uint16_t d = f2h(ud(g) * dscale), m = f2h(ud(g) * dscale); memcpy(&v[s * 84 + 80], &d, 2); memcpy(&v[s * 84 + 82], &m, 2); }
        else { uint16_t d = f2h(ud(g) * 0.25f * dscale); memcpy(&v[s * 110 + 108], &d, 2); }
    }
    return v;
}
static uint8_t* kq_dev(const std::vector<uint8_t>& h, int QT, int rows, int K) {      // repacked for k_kqm
    uint8_t* src = up<uint8_t>(h.data(), h.size()); uint8_t* d; CU(cudaMalloc(&d, h.size()));
    const size_t th = (size_t)(rows / 16) * (K / 256) * 32;
    k_kq_mma_repack<<<(unsigned)((th + 255) / 256), 256>>>(d, src, rows, K / 256, QT); CU(cudaDeviceSynchronize()); cudaFree(src); return d;
}
// host dequant of ggml AoS K-quant rows (v41_gemv.cuh DecKQ, host side)
static std::vector<float> kq_deq(const std::vector<uint8_t>& h, int QT, int rows, int K) {
    std::vector<float> w((size_t)rows * K);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < K / 32; ++c) {
            float f[32];
            if (QT == 2) { DecKQ<2> d; d.W0 = d.W1 = h.data(); d.K = K; d.split = 1 << 30; d.load(r, c, f); }
            else { DecKQ<3> d; d.W0 = d.W1 = h.data(); d.K = K; d.split = 1 << 30; d.load(r, c, f); }
            memcpy(&w[(size_t)r * K + c * 32], f, 128);
        }
    return w;
}
static std::vector<float> d2_deq(const uint8_t* dW, int F, int rows, int K, const uint4* gtab) {
    float* dq; CU(cudaMalloc(&dq, (size_t)rows * K * 4));
    const int cnt = rows / 16 * (K / 256);
    if (F == 0) { CU(cudaFuncSetAttribute(k_d2_dequant<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536)); k_d2_dequant<0><<<(cnt + 7) / 8, 256, d2_tab_bytes(0)>>>(dq, dW, rows, K, gtab); }
    if (F == 1) { CU(cudaFuncSetAttribute(k_d2_dequant<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536)); k_d2_dequant<1><<<(cnt + 7) / 8, 256, d2_tab_bytes(1)>>>(dq, dW, rows, K, gtab); }
    if (F == 2) { CU(cudaFuncSetAttribute(k_d2_dequant<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536)); k_d2_dequant<2><<<(cnt + 7) / 8, 256, d2_tab_bytes(2)>>>(dq, dW, rows, K, gtab); }
    CU(cudaDeviceSynchronize());
    auto h = down_(dq, (size_t)rows * K); cudaFree(dq); return h;
}
static void make_x(int P, int K, std::mt19937& g, std::vector<uint8_t>& hx, std::vector<float>& hs) {
    hx.resize((size_t)P * K); hs.resize((size_t)P * K / 32);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& b : hx) b = (uint8_t)__nv_cvt_float_to_fp8(nd(g) * 40.f, __NV_SATFINITE, __NV_E4M3);
    for (auto& s : hs) s = ldexpf(1.f, -(int)(g() % 8) - 4);
}

static const uint4* dtab[3];
static void tables() { for (int F = 0; F < 3; ++F) { auto T = d2_build_table(F); dtab[F] = up<uint4>(T.data(), T.size() * 4); } }

// ------------------------------------------------------------------------------------ a layer of experts
// kind per expert: 0 MXFP4, 2 Q2_K, 3 Q3_K, 10 + F D2, 20 rung Q2_K|IQ1_M, 21 rung Q3_K|IQ2_XXS, 22 Q2_K w13 + Q3_K w2
struct Layer {
    int E; std::vector<int> kind;
    std::vector<const void*> h1, h1s, h3, h3s, h2, h2s, b1, b3, b2;       // device pointers per expert
    const uint8_t* const *t1, *const *t1s, *const *t3, *const *t3s, *const *t2, *const *t2s, *const *tb1, *const *tb3, *const *tb2;
};
static const int RUNG_R = 768;
static Layer make_layer(const std::vector<int>& kind, std::mt19937& g) {
    Layer L; L.E = (int)kind.size(); L.kind = kind;
    auto put = [&](std::vector<const void*>& v, const void* p) { v.push_back(p); };
    for (int e = 0; e < L.E; ++e) {
        const int k = kind[e];
        const void *w1 = 0, *s1 = 0, *w3 = 0, *s3 = 0, *w2 = 0, *s2 = 0, *x1 = 0, *x3 = 0, *x2 = 0;
        if (k == 0) {
            auto mk = [&](int rows, int K, const void*& W, const void*& S) {
                std::vector<uint8_t> w((size_t)rows * K / 2), s((size_t)rows * K / 32);
                for (auto& b : w) b = (uint8_t)g(); for (auto& b : s) b = (uint8_t)(118 + g() % 4);
                W = up<uint8_t>(w.data(), w.size()); S = up<uint8_t>(s.data(), s.size());
            };
            mk(I, D, w1, s1); mk(I, D, w3, s3); mk(D, I, w2, s2);
        } else if (k == 2 || k == 3 || k == 22) {
            const int q13 = k == 3 ? 3 : 2, q2 = k == 2 ? 2 : 3;
            w1 = kq_dev(rand_kq(q13, I, D, g), q13, I, D); w3 = kq_dev(rand_kq(q13, I, D, g), q13, I, D); w2 = kq_dev(rand_kq(q2, D, I, g), q2, D, I);
        } else if (k >= 10 && k < 13) {
            const int F = k - 10; auto a = rand_d2(F, I, D, g), b = rand_d2(F, I, D, g), c = rand_d2(F, D, I, g);
            w1 = up<uint8_t>(a.data(), a.size()); w3 = up<uint8_t>(b.data(), b.size()); w2 = up<uint8_t>(c.data(), c.size());
        } else {
            const int QT = k == 20 ? 2 : 3, F = k == 20 ? D2_IQ1M : D2_XXS;
            w1 = kq_dev(rand_kq(QT, RUNG_R, D, g), QT, RUNG_R, D); w3 = kq_dev(rand_kq(QT, RUNG_R, D, g), QT, RUNG_R, D);
            w2 = kq_dev(rand_kq(QT, D, RUNG_R, g), QT, D, RUNG_R);
            auto a = rand_d2(F, I - RUNG_R, D, g), b = rand_d2(F, I - RUNG_R, D, g), c = rand_d2(F, D, I - RUNG_R, g);
            x1 = up<uint8_t>(a.data(), a.size()); x3 = up<uint8_t>(b.data(), b.size()); x2 = up<uint8_t>(c.data(), c.size());
        }
        put(L.h1, w1); put(L.h1s, s1); put(L.h3, w3); put(L.h3s, s3); put(L.h2, w2); put(L.h2s, s2); put(L.b1, x1); put(L.b3, x3); put(L.b2, x2);
    }
    auto tb = [&](const std::vector<const void*>& v) { return up<const uint8_t*>(v.data(), v.size() * sizeof(void*)); };
    L.t1 = tb(L.h1); L.t1s = tb(L.h1s); L.t3 = tb(L.h3); L.t3s = tb(L.h3s); L.t2 = tb(L.h2); L.t2s = tb(L.h2s);
    L.tb1 = tb(L.b1); L.tb3 = tb(L.b3); L.tb2 = tb(L.b2);
    return L;
}
static ExpertTab base_tab(const Layer& L) {
    ExpertTab T; T.w1 = L.t1; T.w1s = L.t1s; T.w3 = L.t3; T.w3s = L.t3s; T.w2 = L.t2; T.w2s = L.t2s;
    T.w1b = L.tb1; T.w3b = L.tb3; T.w2b = L.tb2; T.kq_mma = true; return T;
}
static ExpertPool pool_of(int kind, int lo, int hi) {
    ExpertPool P; P.lo = lo; P.hi = hi;
    switch (kind) {
    case 0: P.fmt13 = P.fmt2 = ExpertFmt::MXFP4; P.bits13 = P.bits2 = 4; break;
    case 2: case 3: P.fmt13 = P.fmt2 = ExpertFmt::KQ; P.bits13 = P.bits2 = kind; break;
    case 22: P.fmt13 = P.fmt2 = ExpertFmt::KQ; P.bits13 = 2; P.bits2 = 3; break;
    case 10: case 11: case 12: P.fmt13 = P.fmt2 = ExpertFmt::D2; P.bits13 = P.bits2 = kind - 10; P.tab13 = P.tab2 = dtab[kind - 10]; break;
    default: P.fmt13 = P.fmt2 = ExpertFmt::RUNG; P.bits13 = P.bits2 = kind == 20 ? 2 : 3; P.lo13 = P.lo2 = kind == 20 ? D2_IQ1M : D2_XXS;
             P.r13 = P.r2 = RUNG_R; P.tab13 = P.tab2 = dtab[P.lo13];
    }
    return P;
}
static ExpertTab pooled(const Layer& L, std::vector<std::pair<int, int>> cuts = {}) {       // cuts: extra splits (lo, hi)
    ExpertTab T = base_tab(L);
    int e = 0;
    while (e < L.E) {
        int f = e; while (f < L.E && L.kind[f] == L.kind[e]) ++f;
        std::vector<int> b{e};
        for (auto& c : cuts) if (c.first > e && c.first < f) b.push_back(c.first);
        b.push_back(f);
        for (size_t i = 0; i + 1 < b.size(); ++i) {
            if (T.n_pools == v41k::MAX_POOLS) { printf("pooled: more than MAX_POOLS pools\n"); exit(1); }
            T.pools[T.n_pools++] = pool_of(L.kind[e], b[i], b[i + 1]);
        }
        e = f;
    }
    return T;
}

// routing: M tokens, distinct experts per token (some shared across tokens), random weights
struct Route { std::vector<int> idx; std::vector<float> w; };
static Route route(int M, int E, std::mt19937& g, int lo = 0, int hi = -1) {
    if (hi < 0) hi = E;
    Route r; r.idx.resize(M * TOPK); r.w.resize(M * TOPK);
    std::uniform_real_distribution<float> ud(0.05f, 0.4f);
    for (int m = 0; m < M; ++m)
        for (int j = 0; j < TOPK; ++j) {
            int e; bool dup;
            do { e = lo + (int)(g() % (hi - lo)); dup = false; for (int k = 0; k < j; ++k) dup |= r.idx[m * TOPK + k] == e; } while (dup);
            r.idx[m * TOPK + j] = e; r.w[m * TOPK + j] = ud(g);
        }
    return r;
}
struct Run { std::vector<float> y; std::vector<uint8_t> scratch; };
static Run run_moe(const ExpertTab& T, const Route& r, int M, const uint8_t* dx, const float* dxs, bool keep_scratch = false) {
    int* di = up<int>(r.idx.data(), r.idx.size() * 4); float* dw = up<float>(r.w.data(), r.w.size() * 4);
    float* y; CU(cudaMalloc(&y, (size_t)M * D * 4)); CU(cudaMemset(y, 0, (size_t)M * D * 4));
    const size_t sb = v41k::moe_scratch_bytes(M, TOPK); void* sc; CU(cudaMalloc(&sc, sb)); CU(cudaMemset(sc, 0, sb));
    v41k::moe_routed(y, dx, dxs, dw, di, T, M, TOPK, sc, 0);
    CU(cudaGetLastError()); CU(cudaDeviceSynchronize());
    Run o; o.y = down_(y, (size_t)M * D);
    if (keep_scratch) o.scratch = down_((uint8_t*)sc, sb);
    cudaFree(y); cudaFree(sc); cudaFree(di); cudaFree(dw);
    return o;
}

// ------------------------------------------------------------------------------------------- A
static bool test_A(std::mt19937& g, const uint8_t* dx, const float* dxs) {
    bool ok = true;
    for (int kind : {2, 22, 0}) {
        const int E = kind == 0 ? 12 : 24;
        Layer L = make_layer(std::vector<int>(E, kind), g);
        ExpertTab S = base_tab(L);                        // legacy single-format
        if (kind == 0) { S.fmt13 = S.fmt2 = ExpertFmt::MXFP4; S.bits13 = S.bits2 = 4; S.kq_mma = false; }
        else { S.fmt13 = S.fmt2 = ExpertFmt::KQ; S.bits13 = 2; S.bits2 = kind == 22 ? 3 : 2; }
        ExpertTab Pt = base_tab(L);
        const int cuts[5] = {0, 5, 11, kind == 0 ? 12 : 12, E};
        for (int p = 0; p < 4; ++p) { if (cuts[p] == cuts[p + 1]) continue; Pt.pools[Pt.n_pools++] = pool_of(kind, cuts[p], cuts[p + 1]); }
        if (kind == 0) for (int p = 0; p < Pt.n_pools; ++p) Pt.pools[p].bits13 = Pt.pools[p].bits2 = 4;
        int bad = 0, n = 0;
        for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 16, 64}) {
            Route r = route(M, E, g);
            const Run a = run_moe(S, r, M, dx, dxs), b = run_moe(Pt, r, M, dx, dxs);
            const uint64_t ha = fnv(a.y.data(), a.y.size() * 4), hb = fnv(b.y.data(), b.y.size() * 4);
            if (ha != hb) { ++bad; printf("    M=%d: single %016llx pooled %016llx\n", M, (unsigned long long)ha, (unsigned long long)hb); }
            ++n;
        }
        printf("A %s: %d pools vs single-format, %d widths (M 1..8, 16, 64): %d differ %s\n",
               kind == 2 ? "Q2_K only" : kind == 22 ? "Q2_K w13 | Q3_K w2" : "MXFP4 only", Pt.n_pools, n, bad, bad ? "FAIL" : "md5-identical");
        ok &= bad == 0;
    }
    return ok;
}

// ------------------------------------------------------------------------------------------- B
static size_t alg(size_t b) { return (b + 255) & ~(size_t)255; }
static bool test_B(std::mt19937& g, const uint8_t* dx, const float* dxs) {
    bool ok = true;
    // ids: MX 0-1, Q2_K 2-5, Q3_K 6-7, XS 8-11, XXS 12-17, IQ1_M 18-23, rung Q2|IQ1M 24-25, rung Q3|XXS 26-27
    std::vector<int> kind;
    for (auto [k, n] : std::vector<std::pair<int, int>>{{0, 2}, {2, 4}, {3, 2}, {11, 4}, {10, 6}, {12, 6}, {20, 2}, {21, 2}}) kind.insert(kind.end(), n, k);
    Layer L = make_layer(kind, g);
    const int E = L.E;
    ExpertTab T = pooled(L);
    printf("B layer: %d experts in %d pools\n", E, T.n_pools);
    // B1: per pair, gate|up and down rows vs the format's kernel alone
    {
        const int M = 8, P = M * TOPK;
        Route r = route(M, E, g);
        Run o = run_moe(T, r, M, dx, dxs, true);
        const uint8_t* s = o.scratch.data(); size_t off = 0;
        auto take = [&](size_t n) { const uint8_t* p = s + off; off += alg(n); return p; };
        take(P * sizeof(Unit)); take(16);
        const int* ptok = (const int*)take(P * 4); const int* pslot = (const int*)take(P * 4); take(P * 4);
        const float* gu = (const float*)take((size_t)P * 2 * I * 4); take((size_t)P * I * 4);
        const uint8_t* aq = take((size_t)P * I); const float* as = (const float*)take((size_t)P * (I / 32) * 4);
        const float* dn = (const float*)take((size_t)P * D * 4);
        int* dptok = up<int>(ptok, P * 4); uint8_t* daq = up<uint8_t>(aq, (size_t)P * I); float* das = up<float>(as, (size_t)P * (I / 32) * 4);
        float* o1; CU(cudaMalloc(&o1, (size_t)P * 2 * I * 4)); float* o2; CU(cudaMalloc(&o2, (size_t)P * D * 4));
        int* dnu; CU(cudaMalloc(&dnu, 4)); const int one = 1; CU(cudaMemcpy(dnu, &one, 4, cudaMemcpyHostToDevice));
        long bad[2] = {0, 0}, skipped = 0;
        for (int p = 0; p < P; ++p) {
            const int e = r.idx[ptok[p] * TOPK + pslot[p]], k = kind[e];
            if (k == 0) { ++skipped; continue; }                // MXFP4: k_experts is file-local to v41_moe.cu; covered by A and B2
            Unit hu{e, p, 1}; Unit* du = up<Unit>(&hu, sizeof(Unit));
            for (int pass = 0; pass < 2; ++pass) {
                XSrc X; if (pass == 0) { X.xq = dx; X.xs = dxs; X.ldx = D; } else { X.xq = daq; X.xs = das; X.ldx = I; }
                const int N = pass ? D : 2 * I, K = pass ? I : D; float* out = pass ? o2 : o1; const bool byp = pass == 1;
                KQTab tab{L.t1, L.t3, L.t2, pass}, lo{L.tb1, L.tb3, L.tb2, pass};
                dim3 grid((N + 127) / 128, 1);
                if (k == 2 || k == 3 || k == 22) {
                    const int qt = pass == 0 ? (k == 3 ? 3 : 2) : (k == 2 ? 2 : 3);
                    if (qt == 2) k_kqm<2, 1, Unit><<<grid, 256, kqm_stage_bytes(K)>>>(out, N, X, byp, du, dnu, dptok, tab, N, K);
                    else k_kqm<3, 1, Unit><<<grid, 256, kqm_stage_bytes(K)>>>(out, N, X, byp, du, dnu, dptok, tab, N, K);
                } else if (k >= 10 && k < 13) {
                    const int F = k - 10; const size_t sm = d2_smem_bytes(F, 1, K);
                    auto launch = [&](auto kf) { CU(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
                                                 kf<<<grid, 256, sm>>>(out, N, X, byp, du, dnu, dptok, tab, N, K, dtab[F], 1, 1 << 30); };
                    if (F == 0) launch(k_d2m<0, 1, Unit, 1, true, 0>); else if (F == 1) launch(k_d2m<1, 1, Unit, 1, true, 0>); else launch(k_d2m<2, 1, Unit, 1, true, 0>);
                } else {
                    const size_t sm = d2r_smem_bytes(k == 20 ? 2 : 0, 1, K);
                    auto launch = [&](auto kf, int F) { CU(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
                                                        kf<<<grid, 256, sm>>>(out, N, X, byp, du, dnu, dptok, tab, lo, RUNG_R, N, K, dtab[F], 1, 1 << 30); };
                    if (k == 20) { if (pass == 0) launch(k_d2r13<2, D2_IQ1M, 1, Unit, 1>, D2_IQ1M); else launch(k_d2r2<2, D2_IQ1M, 1, Unit, 1>, D2_IQ1M); }
                    else { if (pass == 0) launch(k_d2r13<3, D2_XXS, 1, Unit, 0>, D2_XXS); else launch(k_d2r2<3, D2_XXS, 1, Unit, 0>, D2_XXS); }
                }
                CU(cudaGetLastError()); CU(cudaDeviceSynchronize());
                std::vector<float> h(N); CU(cudaMemcpy(h.data(), out + (size_t)p * N, N * 4, cudaMemcpyDeviceToHost));
                const float* ref = pass ? dn + (size_t)p * D : gu + (size_t)p * 2 * I;
                for (int i = 0; i < N; ++i) bad[pass] += memcmp(&h[i], &ref[i], 4) != 0;
            }
            cudaFree(du);
        }
        printf("B1 %d pairs (M=8): gate|up rows %ld, down rows %ld values differ from the format's kernel alone (%ld MXFP4 pairs skipped) %s\n",
               P, bad[0], bad[1], skipped, bad[0] + bad[1] ? "FAIL" : "bitwise ok");
        ok &= bad[0] + bad[1] == 0;
        cudaFree(dptok); cudaFree(daq); cudaFree(das); cudaFree(o1); cudaFree(o2); cudaFree(dnu);
    }
    // B2: verify == AR (rows of an M call == the M = 1 call of each token); routing reused per token
    {
        const int MM = 32; Route r = route(MM, E, g);
        std::vector<std::vector<float>> ar(MM);
        for (int m = 0; m < MM; ++m) {
            Route r1; r1.idx.assign(r.idx.begin() + m * TOPK, r.idx.begin() + (m + 1) * TOPK); r1.w.assign(r.w.begin() + m * TOPK, r.w.begin() + (m + 1) * TOPK);
            ar[m] = run_moe(T, r1, 1, dx + (size_t)m * D, dxs + (size_t)m * (D / 32)).y;
        }
        long bad = 0; int cases = 0;
        for (int M : {2, 3, 4, 5, 6, 7, 8, 16, 32}) {
            Route rm; rm.idx.assign(r.idx.begin(), r.idx.begin() + M * TOPK); rm.w.assign(r.w.begin(), r.w.begin() + M * TOPK);
            const Run o = run_moe(T, rm, M, dx, dxs);
            for (int m = 0; m < M; ++m) bad += memcmp(o.y.data() + (size_t)m * D, ar[m].data(), D * 4) != 0;
            ++cases;
        }
        printf("B2 mixed pools, M = 2..8, 16, 32 vs per-token M = 1: %ld token rows differ %s\n", bad, bad ? "FAIL" : "bitwise ok (verify == AR)");
        ok &= bad == 0;
    }
    // B3: pool split invariance, on a 5-pool layer (Q2_K, XS, XXS, IQ1_M, rung) split to MAX_POOLS = 8
    {
        std::vector<int> kind3;
        for (auto [k, n] : std::vector<std::pair<int, int>>{{2, 4}, {11, 4}, {10, 6}, {12, 6}, {20, 2}}) kind3.insert(kind3.end(), n, k);
        Layer L3 = make_layer(kind3, g);
        ExpertTab T = pooled(L3), T2 = pooled(L3, {{2, 0}, {11, 0}, {17, 0}});      // split Q2_K [0,4), XXS [8,14), IQ1_M [14,20)
        long bad = 0;
        for (int M : {1, 4, 8, 32}) {
            Route r = route(M, L3.E, g);
            const Run a = run_moe(T, r, M, dx, dxs), b = run_moe(T2, r, M, dx, dxs);
            bad += fnv(a.y.data(), a.y.size() * 4) != fnv(b.y.data(), b.y.size() * 4);
        }
        printf("B3 %d pools vs %d pools (XXS, IQ1_M, Q2_K pools split): %ld of 4 widths differ %s\n", T.n_pools, T2.n_pools, bad, bad ? "FAIL" : "md5-identical");
        ok &= bad == 0;
    }
    return ok;
}

// ------------------------------------------------------------------------------------------- C
template <class KF> static void launch_kf(KF kf, size_t sm, dim3 grid, void** args) {
    CU(cudaFuncSetAttribute((const void*)kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
    CU(cudaLaunchKernel((const void*)kf, grid, dim3(256), args, sm, 0));
}
template <int QT, int F>
static bool test_C_one(std::mt19937& g) {
    bool ok = true;
    const int R = RUNG_R, P = 8;
    const char* nm = QT == 2 ? "T(Q2_K|IQ1_M)" : "T(Q3_K|IQ2_XXS)";
    // ---- gate|up
    {
        const int N = 2 * I, K = D;
        auto h1 = rand_kq(QT, R, K, g), h3 = rand_kq(QT, R, K, g);
        auto l1 = rand_d2(F, I - R, K, g), l3 = rand_d2(F, I - R, K, g);
        uint8_t *H1 = kq_dev(h1, QT, R, K), *H3 = kq_dev(h3, QT, R, K), *L1 = up<uint8_t>(l1.data(), l1.size()), *L3 = up<uint8_t>(l3.data(), l3.size());
        std::vector<uint8_t> hx; std::vector<float> hs; make_x(P, K, g, hx, hs);
        XSrc X; X.xq = up<uint8_t>(hx.data(), hx.size()); X.xs = up<float>(hs.data(), hs.size() * 4); X.ldx = K;
        const uint8_t** th1 = up<const uint8_t*>(&H1, 8); const uint8_t** th3 = up<const uint8_t*>(&H3, 8);
        const uint8_t** tl1 = up<const uint8_t*>(&L1, 8); const uint8_t** tl3 = up<const uint8_t*>(&L3, 8);
        KQTab hi{th1, th3, th1, 0}, lo{tl1, tl3, tl1, 0};
        int* dnu; CU(cudaMalloc(&dnu, 4)); int* ptok; std::vector<int> id(P); for (int i = 0; i < P; ++i) id[i] = i; ptok = up<int>(id.data(), P * 4);
        float* o; CU(cudaMalloc(&o, (size_t)P * N * 4));
        std::vector<Unit> h1u; for (int p = 0; p < P; ++p) h1u.push_back(Unit{0, p, 1}); Unit* d1 = up<Unit>(h1u.data(), P * sizeof(Unit));
        CU(cudaMemcpy(dnu, &P, 4, cudaMemcpyHostToDevice));
        bool byp = true; int ldo = N, n = N, k = K, r = R, cmin = 1, cmax = 1 << 30; const uint4* gt = dtab[F];
        { void* a[] = {&o, &ldo, &X, &byp, &d1, &dnu, &ptok, &hi, &lo, &r, &n, &k, &gt, &cmin, &cmax};
          launch_kf(k_d2r13<QT, F, 1, Unit, 1>, d2r_smem_bytes(F, 1, K), dim3(N / 128, P), a); }
        CU(cudaDeviceSynchronize());
        auto base = down_(o, (size_t)P * N);
        // references: k_kqm (pass-1 mode: rows = the matrix) on hi w1/w3, k_d2m on lo w1/w3
        long bad = 0;
        for (int part = 0; part < 2; ++part) {
            float* r1; CU(cudaMalloc(&r1, (size_t)P * I * 4));
            for (int which = 0; which < 2; ++which) {            // 0: hi rows, 1: lo rows
                const int rows = which ? I - R : R; int ldr = rows, nn = rows, kk = K;
                KQTab t{th1, th3, part ? (which ? tl3 : th3) : (which ? tl1 : th1), 1};
                if (!which) { void* a[] = {&r1, &ldr, &X, &byp, &d1, &dnu, &ptok, &t, &nn, &kk, &cmin, &cmax};
                              launch_kf(k_kqm<QT, 1, Unit, 1, true>, kqm_stage_bytes(K), dim3((rows + 127) / 128, P), a); }
                else { void* a[] = {&r1, &ldr, &X, &byp, &d1, &dnu, &ptok, &t, &nn, &kk, &gt, &cmin, &cmax};
                       launch_kf(k_d2m<F, 1, Unit, 1, true, 0>, d2_smem_bytes(F, 1, K), dim3((rows + 127) / 128, P), a); }
                CU(cudaDeviceSynchronize());
                auto h = down_(r1, (size_t)P * rows);
                for (int p = 0; p < P; ++p)
                    for (int i = 0; i < rows; ++i) bad += memcmp(&h[(size_t)p * rows + i], &base[(size_t)p * N + part * I + (which ? R : 0) + i], 4) != 0;
            }
            cudaFree(r1);
        }
        printf("C %s gate|up: hi rows vs k_kqm, lo rows vs k_d2m: %ld / %d differ %s\n", nm, bad, P * N, bad ? "FAIL" : "bitwise ok");
        ok &= bad == 0;
        // M = 1..8
        long md = 0;
        for (int M = 1; M <= 8; ++M) for (int mt : {M, 8}) {
            Unit hu{0, 0, M}; Unit* du = up<Unit>(&hu, sizeof(Unit)); int one = 1; CU(cudaMemcpy(dnu, &one, 4, cudaMemcpyHostToDevice));
            CU(cudaMemset(o, 0xff, (size_t)P * N * 4));
            void* a[] = {&o, &ldo, &X, &byp, &du, &dnu, &ptok, &hi, &lo, &r, &n, &k, &gt, &cmin, &cmax};
            switch (mt) {
                case 1: launch_kf(k_d2r13<QT, F, 1, Unit, 1>, d2r_smem_bytes(F, 1, K), dim3(N / 128, 1), a); break;
                case 2: launch_kf(k_d2r13<QT, F, 2, Unit, 0>, d2r_smem_bytes(F, 2, K), dim3(N / 128, 1), a); break;
                case 3: launch_kf(k_d2r13<QT, F, 3, Unit, 1>, d2r_smem_bytes(F, 3, K), dim3(N / 128, 1), a); break;
                case 4: launch_kf(k_d2r13<QT, F, 4, Unit, 0>, d2r_smem_bytes(F, 4, K), dim3(N / 128, 1), a); break;
                case 5: launch_kf(k_d2r13<QT, F, 5, Unit, 1>, d2r_smem_bytes(F, 5, K), dim3(N / 128, 1), a); break;
                case 6: launch_kf(k_d2r13<QT, F, 6, Unit, 0>, d2r_smem_bytes(F, 6, K), dim3(N / 128, 1), a); break;
                case 7: launch_kf(k_d2r13<QT, F, 7, Unit, 1>, d2r_smem_bytes(F, 7, K), dim3(N / 128, 1), a); break;
                default: launch_kf(k_d2r13<QT, F, 8, Unit, 1>, d2r_smem_bytes(F, 8, K), dim3(N / 128, 1), a); break;
            }
            CU(cudaDeviceSynchronize());
            auto h = down_(o, (size_t)M * N);
            for (size_t i = 0; i < h.size(); ++i) md += memcmp(&h[i], &base[i], 4) != 0;
            cudaFree(du);
        }
        printf("C %s gate|up M=1..8 (MT=M and MT=8, both scale modes) vs MT=1: %ld differ %s\n", nm, md, md ? "FAIL" : "bitwise ok");
        ok &= md == 0;
        for (void* p : {(void*)H1, (void*)H3, (void*)L1, (void*)L3, (void*)X.xq, (void*)X.xs, (void*)o, (void*)d1, (void*)dnu, (void*)ptok}) cudaFree(p);
    }
    // ---- down (K split)
    {
        const int N = D, K = I;
        auto hh = rand_kq(QT, N, R, g), ll = rand_d2(F, N, K - R, g);
        auto hz = hh; for (size_t s = 0; s < (size_t)N * (R / 256); ++s) { if (QT == 2) memset(&hz[s * 84 + 80], 0, 4); else memset(&hz[s * 110 + 108], 0, 2); }
        auto lz = ll; { const size_t cnt = (size_t)(N / 16) * ((K - R) / 256);
                        if (F == D2_IQ1M) for (size_t i = 0; i < cnt * 16; ++i) memset(&lz[cnt * 768 + i * 8 + 6], 0, 2);
                        else { const size_t off = cnt * (F == D2_XS ? 1152 : 1024); memset(&lz[off], 0, cnt * 32); } }
        uint8_t *Hh = kq_dev(hh, QT, N, R), *Hz = kq_dev(hz, QT, N, R), *Ll = up<uint8_t>(ll.data(), ll.size()), *Lz = up<uint8_t>(lz.data(), lz.size());
        std::vector<uint8_t> hx; std::vector<float> hs; make_x(P, K, g, hx, hs);
        XSrc X; X.xq = up<uint8_t>(hx.data(), hx.size()); X.xs = up<float>(hs.data(), hs.size() * 4); X.ldx = K;
        int* dnu; CU(cudaMalloc(&dnu, 4)); CU(cudaMemcpy(dnu, &P, 4, cudaMemcpyHostToDevice));
        std::vector<int> id(P); for (int i = 0; i < P; ++i) id[i] = i; int* ptok = up<int>(id.data(), P * 4);
        std::vector<Unit> h1u; for (int p = 0; p < P; ++p) h1u.push_back(Unit{0, p, 1}); Unit* d1 = up<Unit>(h1u.data(), P * sizeof(Unit));
        float* o; CU(cudaMalloc(&o, (size_t)P * N * 4));
        bool byp = true; int ldo = N, n = N, k = K, r = R, cmin = 1, cmax = 1 << 30; const uint4* gt = dtab[F];
        auto rung = [&](uint8_t* H, uint8_t* Lw, int mt, Unit* units, int ny) {
            const uint8_t** th = up<const uint8_t*>(&H, 8); const uint8_t** tl = up<const uint8_t*>(&Lw, 8);
            KQTab hi{th, th, th, 1}, lo{tl, tl, tl, 1};
            void* a[] = {&o, &ldo, &X, &byp, &units, &dnu, &ptok, &hi, &lo, &r, &n, &k, &gt, &cmin, &cmax};
            switch (mt) {
                case 1: launch_kf(k_d2r2<QT, F, 1, Unit, 1>, d2r_smem_bytes(F, 1, K), dim3(N / 128, ny), a); break;
                case 2: launch_kf(k_d2r2<QT, F, 2, Unit, 0>, d2r_smem_bytes(F, 2, K), dim3(N / 128, ny), a); break;
                case 3: launch_kf(k_d2r2<QT, F, 3, Unit, 1>, d2r_smem_bytes(F, 3, K), dim3(N / 128, ny), a); break;
                case 4: launch_kf(k_d2r2<QT, F, 4, Unit, 0>, d2r_smem_bytes(F, 4, K), dim3(N / 128, ny), a); break;
                case 5: launch_kf(k_d2r2<QT, F, 5, Unit, 1>, d2r_smem_bytes(F, 5, K), dim3(N / 128, ny), a); break;
                case 6: launch_kf(k_d2r2<QT, F, 6, Unit, 0>, d2r_smem_bytes(F, 6, K), dim3(N / 128, ny), a); break;
                case 7: launch_kf(k_d2r2<QT, F, 7, Unit, 1>, d2r_smem_bytes(F, 7, K), dim3(N / 128, ny), a); break;
                default: launch_kf(k_d2r2<QT, F, 8, Unit, 1>, d2r_smem_bytes(F, 8, K), dim3(N / 128, ny), a); break;
            }
            CU(cudaDeviceSynchronize()); cudaFree(th); cudaFree(tl);
            return down_(o, (size_t)P * N);
        };
        auto pz = [](float a, float b) { return a == b && (a != 0.f || true); };   // +0 / -0 compare equal (zero part adds +0)
        long b1 = 0, b2 = 0;
        {   // zero lo -> k_kqm over the first R columns
            const auto v = rung(Hh, Lz, 1, d1, P);
            const uint8_t** th = up<const uint8_t*>(&Hh, 8); KQTab t{th, th, th, 1}; int kk = R;
            float* r1; CU(cudaMalloc(&r1, (size_t)P * N * 4));
            void* a[] = {&r1, &ldo, &X, &byp, &d1, &dnu, &ptok, &t, &n, &kk, &cmin, &cmax};
            launch_kf(k_kqm<QT, 1, Unit, 1, true>, kqm_stage_bytes(K), dim3(N / 128, P), a); CU(cudaDeviceSynchronize());
            auto h = down_(r1, (size_t)P * N);
            for (size_t i = 0; i < h.size(); ++i) b1 += !pz(h[i], v[i]);
            cudaFree(r1); cudaFree(th);
        }
        {   // zero hi -> k_d2m over columns R..K
            const auto v = rung(Hz, Ll, 1, d1, P);
            const uint8_t** tl = up<const uint8_t*>(&Ll, 8); KQTab t{tl, tl, tl, 1}; int kk = K - R;
            XSrc X2 = X; X2.xq = X.xq + R; X2.xs = X.xs + R / 32;
            float* r1; CU(cudaMalloc(&r1, (size_t)P * N * 4));
            void* a[] = {&r1, &ldo, &X2, &byp, &d1, &dnu, &ptok, &t, &n, &kk, &gt, &cmin, &cmax};
            launch_kf(k_d2m<F, 1, Unit, 1, true, 0>, d2_smem_bytes(F, 1, K), dim3(N / 128, P), a); CU(cudaDeviceSynchronize());
            auto h = down_(r1, (size_t)P * N);
            for (size_t i = 0; i < h.size(); ++i) b2 += !pz(h[i], v[i]);
            cudaFree(r1); cudaFree(tl);
        }
        printf("C %s down: zero-lo vs k_kqm(K=%d) %ld, zero-hi vs k_d2m(K=%d) %ld / %d differ %s\n", nm, R, b1, K - R, b2, P * N,
               b1 + b2 ? "FAIL" : "bitwise ok");
        ok &= b1 + b2 == 0;
        // mixed vs fp64
        const auto base = rung(Hh, Ll, 1, d1, P);
        const auto wh = kq_deq(hh, QT, N, R); const auto wl = d2_deq(Ll, F, N, K - R, gt);
        double rms = 0; std::vector<double> ref((size_t)P * N);
        for (int p = 0; p < P; ++p) {
            std::vector<double> xv(K); for (int c = 0; c < K; ++c) xv[c] = (double)e4m3_host(hx[(size_t)p * K + c]) * hs[((size_t)p * K + c) / 32];
            for (int rr = 0; rr < N; ++rr) {
                double s = 0;
                for (int c = 0; c < R; ++c) s += (double)wh[(size_t)rr * R + c] * xv[c];
                for (int c = R; c < K; ++c) s += (double)wl[(size_t)rr * (K - R) + c - R] * xv[c];
                ref[(size_t)p * N + rr] = s; rms += s * s;
            }
        }
        rms = sqrt(rms / ref.size());
        long bad = 0; double worst = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double e = fabs(base[i] - ref[i]), tol = std::max(2e-3 * rms, 2.0 * fabs(ref[i]) / 256.0);
            worst = std::max(worst, e); bad += e > tol;
        }
        printf("C %s down mixed vs fp64: rms %.4g, max abs err %.3g, out of tol %ld / %zu %s\n", nm, rms, worst, bad, ref.size(), bad ? "FAIL" : "ok");
        ok &= bad == 0;
        long md = 0;
        for (int M = 1; M <= 8; ++M) for (int mt : {M, 8}) {
            Unit hu{0, 0, M}; Unit* du = up<Unit>(&hu, sizeof(Unit)); int one = 1; CU(cudaMemcpy(dnu, &one, 4, cudaMemcpyHostToDevice));
            CU(cudaMemset(o, 0xff, (size_t)P * N * 4));
            const auto h = rung(Hh, Ll, mt, du, 1);
            for (size_t i = 0; i < (size_t)M * N; ++i) md += memcmp(&h[i], &base[i], 4) != 0;
            cudaFree(du);
        }
        printf("C %s down M=1..8 (MT=M and MT=8, both scale modes) vs MT=1: %ld differ %s\n", nm, md, md ? "FAIL" : "bitwise ok");
        ok &= md == 0;
        // bandwidth at M=1 over rotating weight sets (> L2): 6 rung experts per launch
        {
            const int POOL = 24; std::vector<uint8_t*> Hs(POOL), Ls(POOL);
            for (int e = 0; e < POOL; ++e) { Hs[e] = kq_dev(rand_kq(QT, N, R, g), QT, N, R); auto l = rand_d2(F, N, K - R, g); Ls[e] = up<uint8_t>(l.data(), l.size()); }
            const uint8_t** th = up<const uint8_t*>(Hs.data(), POOL * 8); const uint8_t** tl = up<const uint8_t*>(Ls.data(), POOL * 8);
            KQTab hi{th, th, th, 1}, lo{tl, tl, tl, 1};
            std::vector<Unit*> sets; for (int s = 0; s < POOL / 6; ++s) { std::vector<Unit> u; for (int q = 0; q < 6; ++q) u.push_back(Unit{s * 6 + q, 0, 1}); sets.push_back(up<Unit>(u.data(), 6 * sizeof(Unit))); }
            int six = 6; CU(cudaMemcpy(dnu, &six, 4, cudaMemcpyHostToDevice));
            const size_t bpe = (size_t)N * (R / 256) * (QT == 2 ? 84 : 110) + d2_tensor_bytes(F, N, K - R);
            cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1); float ms = 0; const int REPS = 120;
            CU(cudaFuncSetAttribute(k_d2r2<QT, F, 1, Unit, F == D2_IQ1M ? 0 : 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)d2r_smem_bytes(F, 1, K)));
            for (int w = 0; w < 2; ++w) {
                cudaEventRecord(a0);
                for (int i = 0; i < REPS; ++i)
                    k_d2r2<QT, F, 1, Unit, F == D2_IQ1M ? 0 : 1><<<dim3(N / 128, 6), 256, d2r_smem_bytes(F, 1, K)>>>(o, N, X, true, sets[i % sets.size()], dnu, ptok, hi, lo, R, N, K, gt);
                cudaEventRecord(a1); CU(cudaEventSynchronize(a1)); cudaEventElapsedTime(&ms, a0, a1);
            }
            printf("C %s down M=1 bandwidth: %.1f GB/s (6 experts x %.1f MB per launch)\n", nm, 6.0 * bpe * REPS / ms / 1e6, bpe / 1e6);
            for (auto p : Hs) cudaFree(p); for (auto p : Ls) cudaFree(p); for (auto p : sets) cudaFree(p); cudaFree(th); cudaFree(tl);
        }
        for (void* p : {(void*)Hh, (void*)Hz, (void*)Ll, (void*)Lz, (void*)X.xq, (void*)X.xs, (void*)o, (void*)d1, (void*)dnu, (void*)ptok}) cudaFree(p);
    }
    return ok;
}

int main(int argc, char** argv) {
    setenv("V41_KQT", "0", 1);                            // k_kqt is tolerance-gated (T1), not bitwise: off for the md5 gates
    // no args: every test; otherwise exactly the tests named (A, B, C). Unknown args are an error (a gate that
    // silently runs nothing must not print PASS)
    bool A = argc == 1, B = argc == 1, C = argc == 1;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "A")) A = true; else if (!strcmp(argv[i], "B")) B = true; else if (!strcmp(argv[i], "C")) C = true;
        else { fprintf(stderr, "usage: gate_d2_pool [A] [B] [C]\n"); return 2; }
    }
    cudaDeviceProp pr; CU(cudaGetDeviceProperties(&pr, 0));
    printf("[gate_d2_pool] %s, %d SMs\n", pr.name, pr.multiProcessorCount);
    tables();
    std::mt19937 g(2026);
    const int MX = 64;
    std::vector<uint8_t> hx; std::vector<float> hs; make_x(MX, D, g, hx, hs);
    uint8_t* dx = up<uint8_t>(hx.data(), hx.size()); float* dxs = up<float>(hs.data(), hs.size() * 4);
    bool ok = true;
    if (A) ok &= test_A(g, dx, dxs);
    if (B) ok &= test_B(g, dx, dxs);
    if (C) { ok &= test_C_one<2, D2_IQ1M>(g); ok &= test_C_one<3, D2_XXS>(g); }
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
