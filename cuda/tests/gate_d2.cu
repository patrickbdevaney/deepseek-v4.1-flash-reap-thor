// gate_d2.cu — D2 e4m3-lattice expert GEMV (v41_d2_mma.cuh): correctness against the CPU reference
// (tools/d2/d2_ref.py golden) and decode bandwidth (gate G2).
//
// CORRECTNESS (needs --golden DIR from `python3 -I tools/d2/d2_ref.py golden --out DIR`):
//   * the host-built shared-memory table == the Python table, byte for byte;
//   * k_d2_dequant (the kernel's own fields -> table -> scale path, both scale paths cross-checked) ==
//     the Python dequant (ggml semantics) bit for bit, for V4.1 w1 / w3 / w2 shapes;
//   * k_d2m against an fp64 reference over the Python-dequantized weights and the e4m3 x, gate|up and down,
//     tolerance max(2e-3 rms, 2 bf16 ulps) as gate_kq_fast;
//   * M = 1..8 bitwise: every token's outputs from MT=M units, MT=8 units holding M tokens, and the two
//     scale modes must equal the MT=1 output for that token.
// SPEED: 6 experts x M tokens per launch (decode), weight sets rotated through a pool > 100 MB per pass so
// nothing is L2-resident (L2 32 MiB); GB/s = unique weight bytes / time. Control: k_kqm Q2_K (v41_kq_mma.cuh)
// on the same harness, and a plain streaming read.
//
//   nvcc -O3 -std=c++17 -gencode arch=compute_110a,code=sm_110a --default-stream per-thread -I include \
//        -I kernels/v41 tests/gate_d2.cu -o build/gate_d2
//   build/gate_d2 [--golden DIR] [--bench] [--fmt 0|1|2]
#include "v41_kernels.h"
#include "v41_config.h"
#include "v41_kq_mma.cuh"
#include "v41_d2_mma.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <random>
#include <algorithm>

using namespace v41g;
#define CU(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
struct Unit { int e, start, cnt; };
static const char* FN[3] = {"iq2_xxs", "iq2_xs", "iq1_m"};

static std::vector<uint8_t> rd(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { printf("cannot open %s\n", p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); const long n = ftell(f); rewind(f);
    std::vector<uint8_t> v(n); if (fread(v.data(), 1, n, f) != (size_t)n) exit(1); fclose(f); return v;
}
template <class T> static T* up(const void* h, size_t n) { T* d; CU(cudaMalloc(&d, n)); CU(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)); return d; }
static uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }
static float e4m3_host(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    const float v = e == 0 ? m / 8.f * ldexpf(1.f, -6) : (1.f + m / 8.f) * ldexpf(1.f, e - 7);
    return s ? -v : v;
}

// ---- kernel instantiation tables: H = 0 k_d2m (e4m3 mma), 1 k_d2h (f16 HMMA)
template <int H, int F, int MT, int SM, int RT> static void* kptr() {
    if (H == 2) return (void*)k_d2p<F, MT, Unit, RT, SM>;
    if (H) return (void*)k_d2h<F, MT, Unit, RT, true, SM>;
    return (void*)k_d2m<F, MT, Unit, RT, true, SM>;
}
template <int H, int F, int SM, int RT> static void* kmt(int mt) {
    switch (mt) {
        case 1: return kptr<H, F, 1, SM, RT>(); case 2: return kptr<H, F, 2, SM, RT>(); case 3: return kptr<H, F, 3, SM, RT>();
        case 4: return kptr<H, F, 4, SM, RT>(); case 5: return kptr<H, F, 5, SM, RT>(); case 6: return kptr<H, F, 6, SM, RT>();
        case 7: return kptr<H, F, 7, SM, RT>(); default: return kptr<H, F, 8, SM, RT>();
    }
}
template <int H, int F> static void* kf_(int mt, int SM, int RT) {
    if (RT == 2) return SM ? kmt<H, F, 1, 2>(mt) : kmt<H, F, 0, 2>(mt);
    return SM ? kmt<H, F, 1, 1>(mt) : kmt<H, F, 0, 1>(mt);
}
static void* kget(int F, int mt, int SM, int RT = 1, int H = 0) {
    if (H == 2) return F == 0 ? kf_<2, 0>(mt, SM, RT) : F == 1 ? kf_<2, 1>(mt, SM, RT) : kf_<2, 2>(mt, SM, RT);
    if (H) return F == 0 ? kf_<1, 0>(mt, SM, RT) : F == 1 ? kf_<1, 1>(mt, SM, RT) : kf_<1, 2>(mt, SM, RT);
    return F == 0 ? kf_<0, 0>(mt, SM, RT) : F == 1 ? kf_<0, 1>(mt, SM, RT) : kf_<0, 2>(mt, SM, RT);
}
static size_t ksmem(int F, int mt, int K, int H, int RT) {
    return H == 2 ? d2p_smem_bytes(F, mt, K, RT) : H ? d2h_smem_bytes(F, mt, K) : d2_smem_bytes(F, mt, K);
}
#include <map>
static int resident_ctas(void* kf, size_t sm) {               // persistent grid size, cached per kernel
    static std::map<void*, int> c;
    auto it = c.find(kf); if (it != c.end()) return it->second;
    int nb = 0, nsm = 0; CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kf, 256, sm));
    CU(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    return c[kf] = nb * nsm;
}
static const char* KN[] = {"k_d2m", "k_d2h", "k_d2p.KS1", "k_d2p.KS2"};
struct Launch {
    int F, N, K; KQTab tab; XSrc X; const uint4* gtab; int* dnu; int* ptok;
    void operator()(float* out, const Unit* units, int nunits_grid, int mt, int SM, int RT = 1, int H = 0, cudaStream_t st = 0) const {
        void* kf = kget(F, mt, SM, RT, H);
        const size_t sm = ksmem(F, mt, K, H, RT);
        CU(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
        dim3 grid((N + D2_ROWS_PER_CTA * RT - 1) / (D2_ROWS_PER_CTA * RT), nunits_grid);
        if (H == 2) grid = dim3(resident_ctas(kf, sm), 1);
        bool xbp = true; int cmin = 1, cmax = 1 << 30;
        int ldo = N; int n = N; int k = K;
        void* args[] = {&out, &ldo, (void*)&X, &xbp, &units, (void*)&dnu, (void*)&ptok, (void*)&tab, &n, &k, (void*)&gtab, &cmin, &cmax};
        CU(cudaLaunchKernel(kf, grid, dim3(256), args, sm, st));
    }
};

static void make_x(int P, int K, std::mt19937& g, std::vector<uint8_t>& hx, std::vector<float>& hs) {
    hx.resize((size_t)P * K); hs.resize((size_t)P * K / 32);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& b : hx) b = (uint8_t)__nv_cvt_float_to_fp8(nd(g) * 40.f, __NV_SATFINITE, __NV_E4M3);
    for (auto& s : hs) s = ldexpf(1.f, -(int)(g() % 8) - 4);
}

// ------------------------------------------------------------------------------------ correctness
static bool golden(int F, const std::string& dir) {
    bool ok = true;
    const std::vector<uint32_t> T = d2_build_table(F);
    {
        const auto pt = rd(dir + "/" + FN[F] + ".table.bin");
        const bool same = pt.size() == T.size() * 4 && memcmp(pt.data(), T.data(), pt.size()) == 0;
        printf("%s: table %zu B host vs python: %s\n", FN[F], T.size() * 4, same ? "bit-exact" : "FAIL");
        ok &= same;
    }
    const uint4* gtab = up<uint4>(T.data(), T.size() * 4);
    // load the three tensors
    const char* nm[3] = {"w1", "w3", "w2"};
    const int R[3] = {v41::MOE_INTER, v41::MOE_INTER, v41::DIM}, KK[3] = {v41::DIM, v41::DIM, v41::MOE_INTER};
    std::vector<uint8_t*> dW(3); std::vector<std::vector<float>> deq(3);
    for (int i = 0; i < 3; ++i) {
        const auto b = rd(dir + "/" + FN[F] + "." + nm[i] + ".d2.bin");
        const auto f = rd(dir + "/" + FN[F] + "." + nm[i] + ".deq.f32");
        if (b.size() != d2_tensor_bytes(F, R[i], KK[i]) || f.size() != (size_t)R[i] * KK[i] * 4) { printf("golden %s.%s has the wrong size (rows capped?)\n", FN[F], nm[i]); return false; }
        dW[i] = up<uint8_t>(b.data(), b.size());
        deq[i].resize(f.size() / 4); memcpy(deq[i].data(), f.data(), f.size());
        float* dq; CU(cudaMalloc(&dq, f.size()));
        const int cnt = R[i] / 16 * (KK[i] / 256);
        CU(cudaFuncSetAttribute(k_d2_dequant<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CU(cudaFuncSetAttribute(k_d2_dequant<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CU(cudaFuncSetAttribute(k_d2_dequant<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        if (F == 0) k_d2_dequant<0><<<(cnt + 7) / 8, 256, d2_tab_bytes(0)>>>(dq, dW[i], R[i], KK[i], gtab);
        if (F == 1) k_d2_dequant<1><<<(cnt + 7) / 8, 256, d2_tab_bytes(1)>>>(dq, dW[i], R[i], KK[i], gtab);
        if (F == 2) k_d2_dequant<2><<<(cnt + 7) / 8, 256, d2_tab_bytes(2)>>>(dq, dW[i], R[i], KK[i], gtab);
        CU(cudaGetLastError()); CU(cudaDeviceSynchronize());
        std::vector<float> h(deq[i].size()); CU(cudaMemcpy(h.data(), dq, f.size(), cudaMemcpyDeviceToHost));
        long diff = 0; for (size_t k = 0; k < h.size(); ++k) diff += memcmp(&h[k], &deq[i][k], 4) != 0;
        printf("  %s %dx%d: GPU decode vs python dequant: %ld / %zu differ %s\n", nm[i], R[i], KK[i], diff, h.size(), diff ? "FAIL" : "bit-exact");
        ok &= diff == 0; cudaFree(dq);
    }
    // GEMV vs fp64 reference, gate|up (pass 0) and down (pass 1); P = 8 tokens
    const uint8_t** t1 = up<const uint8_t*>(&dW[0], 8); const uint8_t** t3 = up<const uint8_t*>(&dW[1], 8);
    const uint8_t** t2 = up<const uint8_t*>(&dW[2], 8);
    std::mt19937 g(99);
    for (int pass = 0; pass < 2; ++pass) {
        const int N = pass == 0 ? 2 * v41::MOE_INTER : v41::DIM, K = pass == 0 ? v41::DIM : v41::MOE_INTER, P = 8;
        std::vector<uint8_t> hx; std::vector<float> hs; make_x(P, K, g, hx, hs);
        uint8_t* dx = up<uint8_t>(hx.data(), hx.size()); float* dxs = up<float>(hs.data(), hs.size() * 4);
        XSrc X; X.xq = dx; X.xs = dxs; X.ldx = K;
        std::vector<double> ref((size_t)P * N);
        for (int p = 0; p < P; ++p) {
            std::vector<double> xv(K); for (int k = 0; k < K; ++k) xv[k] = (double)e4m3_host(hx[(size_t)p * K + k]) * hs[((size_t)p * K + k) / 32];
            for (int r = 0; r < N; ++r) {
                const float* w = pass == 1 ? &deq[2][(size_t)r * K] : r < v41::MOE_INTER ? &deq[0][(size_t)r * K] : &deq[1][(size_t)(r - v41::MOE_INTER) * K];
                double s = 0; for (int k = 0; k < K; ++k) s += (double)w[k] * xv[k];
                ref[(size_t)p * N + r] = s;
            }
        }
        int* dnu; int* ptok; CU(cudaMalloc(&dnu, 4)); CU(cudaMalloc(&ptok, P * 4));
        std::vector<int> id(P); for (int i = 0; i < P; ++i) id[i] = i; CU(cudaMemcpy(ptok, id.data(), P * 4, cudaMemcpyHostToDevice));
        Launch L{F, N, K, KQTab{t1, t3, t2, pass}, X, gtab, dnu, ptok};
        float* o; CU(cudaMalloc(&o, (size_t)P * N * 4));
        std::vector<Unit> h1; for (int p = 0; p < P; ++p) h1.push_back(Unit{0, p, 1});
        Unit* d1 = up<Unit>(h1.data(), P * sizeof(Unit));
        std::vector<float> base0;
        for (int H = 0; H < 3; ++H) for (int KS = 1; KS <= (H == 2 ? 2 : 1); ++KS) {
        // baseline: MT=1, one unit per token
        CU(cudaMemcpy(dnu, &P, 4, cudaMemcpyHostToDevice));
        CU(cudaMemset(o, 0xff, (size_t)P * N * 4));
        L(o, d1, P, 1, 0, KS, H); CU(cudaGetLastError()); CU(cudaDeviceSynchronize());
        std::vector<float> base((size_t)P * N); CU(cudaMemcpy(base.data(), o, base.size() * 4, cudaMemcpyDeviceToHost));
        double rms = 0; for (double v : ref) rms += v * v; rms = sqrt(rms / ref.size());
        double worst = 0, wrel = 0; long bad = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double err = fabs(base[i] - ref[i]), tol = std::max(2e-3 * rms, 2.0 * fabs(ref[i]) / 256.0);
            worst = std::max(worst, err); wrel = std::max(wrel, err / rms); if (err > tol) ++bad;
        }
        printf("  GEMV %s %s M=1 vs fp64 ref: rms %.4g, max abs err %.3g (%.3g rms), out of tol %ld / %zu %s\n",
               KN[H + KS - 1], pass ? "down   " : "gate|up", rms, worst, wrel, bad, ref.size(), bad ? "FAIL" : "ok");
        ok &= bad == 0;
        // M = 1..8 bit identity: MT=M unit of M tokens, MT=8 unit of M tokens, both scale modes
        long mdiff = 0, cases = 0;
        for (int M = 1; M <= 8; ++M)
            for (int SM = 0; SM < 2; ++SM)
                for (int mt : {M, 8}) {
                    Unit hu{0, 0, M}; Unit* du = up<Unit>(&hu, sizeof(Unit)); int one = 1; CU(cudaMemcpy(dnu, &one, 4, cudaMemcpyHostToDevice));
                    CU(cudaMemset(o, 0xff, (size_t)P * N * 4));
                    L(o, du, 1, mt, SM, KS, H); CU(cudaGetLastError()); CU(cudaDeviceSynchronize());
                    std::vector<float> h((size_t)M * N); CU(cudaMemcpy(h.data(), o, h.size() * 4, cudaMemcpyDeviceToHost));
                    long d = 0; for (size_t i = 0; i < h.size(); ++i) d += memcmp(&h[i], &base[i], 4) != 0;
                    mdiff += d; ++cases; cudaFree(du);
                }
        printf("  GEMV %s %s M=1..8 (MT=M and MT=8 units, scale modes 0/1, %ld cases) vs per-token MT=1: %ld differ %s\n",
               KN[H + KS - 1], pass ? "down   " : "gate|up", cases, mdiff, mdiff ? "FAIL" : "bitwise ok");
        ok &= mdiff == 0;
        if (H == 0) base0 = base;
        else { long d = 0; for (size_t i = 0; i < base.size(); ++i) d += memcmp(&base[i], &base0[i], 4) != 0;
               printf("  GEMV %s %s vs k_d2m outputs: %ld / %zu differ (informational)\n", pass ? "down   " : "gate|up", KN[H + KS - 1], d, base.size()); }
        }
        cudaFree(o); cudaFree(dx); cudaFree(dxs); cudaFree(dnu); cudaFree(ptok); cudaFree(d1);
    }
    for (auto p : dW) cudaFree(p);
    cudaFree((void*)gtab); cudaFree(t1); cudaFree(t2); cudaFree(t3);
    return ok;
}

// ------------------------------------------------------------------------------------------ bench
// random D2 bytes with sane fp16 d fields (any code bits are valid)
static std::vector<uint8_t> rand_d2(int F, int rows, int K, std::mt19937& g) {
    const size_t n = d2_tensor_bytes(F, rows, K), cnt = (size_t)(rows / 16) * (K / 256);
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; i += 4) { const uint32_t r = g(); memcpy(&v[i], &r, std::min<size_t>(4, n - i)); }
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    if (F == D2_IQ1M) {
        for (size_t i = 0; i < cnt * 16; ++i) { const uint16_t d = f2h(ud(g)); memcpy(&v[cnt * 768 + i * 8 + 6], &d, 2); }
    } else {
        const size_t off = cnt * (F == D2_XS ? 1152 : 1024);
        for (size_t i = 0; i < cnt * 16; ++i) { const uint16_t d = f2h(ud(g)); memcpy(&v[off + i * 2], &d, 2); }
    }
    return v;
}
static std::vector<uint8_t> rand_q2k(int rows, int K, std::mt19937& g) {   // ggml Q2_K AoS
    const int nsb = K / 256; std::vector<uint8_t> v((size_t)rows * nsb * 84);
    for (auto& b : v) b = (uint8_t)g();
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    for (size_t s = 0; s < (size_t)rows * nsb; ++s) { uint16_t d = f2h(ud(g)), m = f2h(ud(g)); memcpy(&v[s * 84 + 80], &d, 2); memcpy(&v[s * 84 + 82], &m, 2); }
    return v;
}

struct Pool { std::vector<uint8_t*> w1, w3, w2; const uint8_t **t1, **t3, **t2; size_t bpe[2]; };
static Pool make_pool(int F /* 3 = Q2_K repacked */, int POOL, std::mt19937& g) {
    Pool P; P.w1.resize(POOL); P.w3.resize(POOL); P.w2.resize(POOL);
    auto put = [&](int rows, int k) {
        if (F == 3) {
            auto h = rand_q2k(rows, k, g); uint8_t* src = up<uint8_t>(h.data(), h.size()); uint8_t* d; CU(cudaMalloc(&d, h.size()));
            const size_t th = (size_t)(rows / 16) * (k / 256) * 32;
            k_kq_mma_repack<<<(unsigned)((th + 255) / 256), 256>>>(d, src, rows, k / 256, 2); CU(cudaDeviceSynchronize()); cudaFree(src); return d;
        }
        auto h = rand_d2(F, rows, k, g); return up<uint8_t>(h.data(), h.size());
    };
    for (int e = 0; e < POOL; ++e) { P.w1[e] = put(v41::MOE_INTER, v41::DIM); P.w3[e] = put(v41::MOE_INTER, v41::DIM); P.w2[e] = put(v41::DIM, v41::MOE_INTER); }
    P.t1 = up<const uint8_t*>(P.w1.data(), POOL * 8); P.t3 = up<const uint8_t*>(P.w3.data(), POOL * 8); P.t2 = up<const uint8_t*>(P.w2.data(), POOL * 8);
    const size_t rsb = F == 3 ? 84 : d2_row_sb_bytes(F);
    P.bpe[0] = (size_t)2 * v41::MOE_INTER * (v41::DIM / 256) * rsb; P.bpe[1] = (size_t)v41::DIM * (v41::MOE_INTER / 256) * rsb;
    return P;
}
static void free_pool(Pool& P) {
    for (size_t e = 0; e < P.w1.size(); ++e) { cudaFree(P.w1[e]); cudaFree(P.w3[e]); cudaFree(P.w2[e]); }
    cudaFree(P.t1); cudaFree(P.t3); cudaFree(P.t2);
}

static __global__ void k_stream(const uint4* __restrict__ p, size_t n, uint32_t* sink) {
    uint32_t a = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { const uint4 v = p[i]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (a == 0x12345678u) *sink = a;
}

// --prof F,H,SM,pass: 24 M=1 launches over rotating sets, for ncu (--launch-skip 16 --launch-count 1)
static void prof(int F, int H, int SM, int pass, std::mt19937& g) {
    const int POOL = 48;
    Pool P = make_pool(F, POOL, g);
    std::vector<uint32_t> T = d2_build_table(F);
    const uint4* gtab = up<uint4>(T.data(), T.size() * 4);
    int* dnu; CU(cudaMalloc(&dnu, 4)); int six = 6; CU(cudaMemcpy(dnu, &six, 4, cudaMemcpyHostToDevice));
    int* ptok; CU(cudaMalloc(&ptok, 64 * 4)); CU(cudaMemset(ptok, 0, 256));
    const int N = pass == 0 ? 2 * v41::MOE_INTER : v41::DIM, K = pass == 0 ? v41::DIM : v41::MOE_INTER;
    std::vector<uint8_t> hx; std::vector<float> hs; make_x(8, K, g, hx, hs);
    XSrc X; X.xq = up<uint8_t>(hx.data(), hx.size()); X.xs = up<float>(hs.data(), hs.size() * 4); X.ldx = K;
    float* o; CU(cudaMalloc(&o, (size_t)8 * N * 4));
    Launch L{F, N, K, KQTab{P.t1, P.t3, P.t2, pass}, X, gtab, dnu, ptok};
    std::vector<Unit*> sets;
    for (int s = 0; s < POOL / 6; ++s) { std::vector<Unit> u; for (int k = 0; k < 6; ++k) u.push_back(Unit{s * 6 + k, 0, 1}); sets.push_back(up<Unit>(u.data(), 6 * sizeof(Unit))); }
    for (int i = 0; i < 24; ++i) L(o, sets[i % sets.size()], 6, 1, SM, 1, H);
    CU(cudaDeviceSynchronize());
    printf("prof F%d H%d SM%d pass %d done\n", F, H, SM, pass);
}

static void bench(int F, std::mt19937& g, bool sweep) {
    const int POOL = 48, SETS = POOL / 6, REPS = 160;
    Pool P = make_pool(F, POOL, g);
    std::vector<uint32_t> T = F < 3 ? d2_build_table(F) : std::vector<uint32_t>(4, 0);
    const uint4* gtab = up<uint4>(T.data(), T.size() * 4);
    const char* name = F == 3 ? "q2_k(k_kqm)" : FN[F];
    int* dnu; CU(cudaMalloc(&dnu, 4)); int six = 6; CU(cudaMemcpy(dnu, &six, 4, cudaMemcpyHostToDevice));
    int* ptok; CU(cudaMalloc(&ptok, 64 * 4)); std::vector<int> id(64); for (int i = 0; i < 64; ++i) id[i] = i; CU(cudaMemcpy(ptok, id.data(), 256, cudaMemcpyHostToDevice));
    for (int pass = 0; pass < 2; ++pass) {
        const int N = pass == 0 ? 2 * v41::MOE_INTER : v41::DIM, K = pass == 0 ? v41::DIM : v41::MOE_INTER;
        std::vector<uint8_t> hx; std::vector<float> hs; make_x(8, K, g, hx, hs);
        uint8_t* dx = up<uint8_t>(hx.data(), hx.size()); float* dxs = up<float>(hs.data(), hs.size() * 4);
        XSrc X; X.xq = dx; X.xs = dxs; X.ldx = K;
        float* o; CU(cudaMalloc(&o, (size_t)8 * N * 4));
        KQTab tab{P.t1, P.t3, P.t2, pass};
        const double bytes = 6.0 * P.bpe[pass] * REPS;
        printf("%s %s pool %.0f MB:", name, pass ? "down   " : "gate|up", POOL * P.bpe[pass] / 1e6);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        for (int M = 1; M <= 8; ++M) {
            if (!sweep && M > 1) break;
            std::vector<Unit*> sets(SETS);
            for (int s = 0; s < SETS; ++s) {
                std::vector<Unit> u; for (int k = 0; k < 6; ++k) u.push_back(Unit{s * 6 + k, 0, M});
                sets[s] = up<Unit>(u.data(), 6 * sizeof(Unit));
            }
            auto run = [&](auto&& launch) {
                float ms = 0;
                for (int w = 0; w < 2; ++w) {
                    cudaEventRecord(a); for (int i = 0; i < REPS; ++i) launch(sets[i % SETS]);
                    cudaEventRecord(b); CU(cudaEventSynchronize(b)); cudaEventElapsedTime(&ms, a, b);
                }
                CU(cudaGetLastError());
                return bytes / ms / 1e6;
            };
            if (F == 3) {
                const double gbs = run([&](const Unit* s) {
                    if (M == 1) k_kqm<2, 1, Unit><<<dim3((N + 127) / 128, 6), 256, kqm_stage_bytes(K)>>>(o, N, X, true, s, dnu, ptok, tab, N, K, 1, 1 << 30);
                    else { auto kf = k_kqm<2, 8, Unit>; CU(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(8 * kqm_stage_bytes(K))));
                           kf<<<dim3((N + 127) / 128, 6), 256, 8 * kqm_stage_bytes(K)>>>(o, N, X, true, s, dnu, ptok, tab, N, K, 1, 1 << 30); } });
                printf("  M=%d %.1f", M, gbs);
            } else {
                Launch L{F, N, K, tab, X, gtab, dnu, ptok};
                if (M == 1) {
                    for (int H : {0, 2})
                        for (int RT : {1, 2})
                            for (int SM : {0, 1}) printf("  %s%s%d SM%d %.1f", H ? "p" : "m", H ? " KS" : " RT", RT, SM, run([&](const Unit* s) { L(o, s, 6, 1, SM, RT, H); }));
                    printf("\n   ");
                } else printf("  M=%d m%.1f/%.1f pKS1 %.1f/%.1f pKS2 %.1f/%.1f", M, run([&](const Unit* s) { L(o, s, 6, M, 0); }), run([&](const Unit* s) { L(o, s, 6, M, 1); }),
                              run([&](const Unit* s) { L(o, s, 6, M, 0, 1, 2); }), run([&](const Unit* s) { L(o, s, 6, M, 1, 1, 2); }),
                              run([&](const Unit* s) { L(o, s, 6, M, 0, 2, 2); }), run([&](const Unit* s) { L(o, s, 6, M, 1, 2, 2); }));
            }
            fflush(stdout);
            for (auto s : sets) cudaFree(s);
        }
        printf("  GB/s\n");
        cudaFree(o); cudaFree(dx); cudaFree(dxs);
    }
    cudaFree(dnu); cudaFree(ptok); cudaFree((void*)gtab);
    free_pool(P);
}

int main(int argc, char** argv) {
    std::string gdir; bool do_bench = false, sweep = true; int only = -1;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--golden") && i + 1 < argc) gdir = argv[++i];
        else if (!strcmp(argv[i], "--bench")) do_bench = true;
        else if (!strcmp(argv[i], "--m1")) sweep = false;
        else if (!strcmp(argv[i], "--fmt") && i + 1 < argc) only = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prof") && i + 1 < argc) {
            int F, H, SM, pass; sscanf(argv[++i], "%d,%d,%d,%d", &F, &H, &SM, &pass); std::mt19937 g(5); prof(F, H, SM, pass, g); return 0; }
    }
    cudaDeviceProp pr; CU(cudaGetDeviceProperties(&pr, 0));
    printf("[gate_d2] %s, %d SMs, smem/SM %zu KB\n", pr.name, pr.multiProcessorCount, pr.sharedMemPerMultiprocessor / 1024);
    for (int F = 0; F < 3; ++F) {
        cudaFuncAttributes fa; CU(cudaFuncGetAttributes(&fa, kget(F, 1, 0))); int nb = 0;
        CU(cudaFuncSetAttribute(kget(F, 1, 0), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)d2_smem_bytes(F, 1, v41::DIM)));
        CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kget(F, 1, 0), 256, d2_smem_bytes(F, 1, v41::DIM)));
        cudaFuncAttributes f8; CU(cudaFuncGetAttributes(&f8, kget(F, 8, 0)));
        int nh = 0, nh8 = 0, nm8 = 0;
        CU(cudaFuncSetAttribute(kget(F, 1, 0, 1, 1), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)d2h_smem_bytes(F, 1, v41::DIM)));
        CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nh, kget(F, 1, 0, 1, 1), 256, d2h_smem_bytes(F, 1, v41::DIM)));
        CU(cudaFuncSetAttribute(kget(F, 8, 0, 1, 1), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)d2h_smem_bytes(F, 8, v41::DIM)));
        CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nh8, kget(F, 8, 0, 1, 1), 256, d2h_smem_bytes(F, 8, v41::DIM)));
        CU(cudaFuncSetAttribute(kget(F, 8, 0), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)d2_smem_bytes(F, 8, v41::DIM)));
        CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nm8, kget(F, 8, 0), 256, d2_smem_bytes(F, 8, v41::DIM)));
        printf("  %s: k_d2m MT1 %d regs %zu B local %d CTAs/SM, MT8 %d regs %d CTAs/SM; k_d2h MT1 %d CTAs/SM, MT8 %d CTAs/SM (K=5120)\n",
               FN[F], fa.numRegs, fa.localSizeBytes, nb, f8.numRegs, nm8, nh, nh8);
    }
    bool ok = true;
    if (!gdir.empty())
        for (int F = 0; F < 3; ++F) if (only < 0 || only == F) ok &= golden(F, gdir);
    if (do_bench) {
        std::mt19937 g(1234);
        {   // streaming read of a 512 MB buffer: the reachable roof
            const size_t n = (size_t)512 << 20; uint4* p; uint32_t* sink; CU(cudaMalloc(&p, n)); CU(cudaMalloc(&sink, 4)); CU(cudaMemset(p, 1, n));
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float ms = 0;
            for (int w = 0; w < 3; ++w) { cudaEventRecord(a); k_stream<<<pr.multiProcessorCount * 8, 256>>>(p, n / 16, sink); cudaEventRecord(b); CU(cudaEventSynchronize(b)); cudaEventElapsedTime(&ms, a, b); }
            printf("stream read 512 MB: %.1f GB/s\n", n / ms / 1e6); cudaFree(p); cudaFree(sink);
        }
        bench(3, g, false);
        for (int F = 0; F < 3; ++F) if (only < 0 || only == F) bench(F, g, sweep);
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
