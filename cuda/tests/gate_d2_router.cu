// gate_d2_router.cu — D2 integration item 4: router over all 384 rows with a resident mask + miss telemetry.
//   R1 every row resident, slot_of = identity: (w, idx) bit-identical to the unmasked router (M = 1..8, 64)
//   R2 288 of 384 resident (random rows), slot_of = identity on them (the static build) and a random slot
//      permutation: idx / w == a host reference over the kernel's own scores (sel selects among resident rows,
//      ties to the lower row; unbiased sc weights renormalised in rank order; idx = slot_of[row]); no non-resident
//      row ever selected
//   R3 telemetry ring == host unmasked top-6 per token, head advanced by M, wrap-around
//   R4 determinism: repeated calls md5-identical; rows of an M-token call == the M = 1 call (verify == AR)
//   nvcc ... -Xcompiler -ffp-contract=off tests/gate_d2_router.cu $KOBJ -lcuda -o build/gate_d2_router
#include "v41_kernels.h"
#include "v41_config.h"
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

#define CU(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
template <class T> static T* up(const void* h, size_t n) { T* d; CU(cudaMalloc(&d, n)); CU(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)); return d; }
template <class T> static std::vector<T> dn(const T* d, size_t n) { std::vector<T> h(n); CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
static const int E = 384, K = v41::DIM, TOPK = v41::N_ACT;
static const float RS = v41::ROUTE_SCALE;

struct Out { std::vector<float> w, sc, sel; std::vector<int> idx; };
static Out call(const float* dx, int M, const uint16_t* Wg, const float* bias, const v41k::RouteMask* mask) {
    float *w, *scr; int* idx;
    CU(cudaMalloc(&w, M * TOPK * 4)); CU(cudaMalloc(&idx, M * TOPK * 4)); CU(cudaMalloc(&scr, v41k::router_scratch_bytes(M, E)));
    v41k::router(w, idx, dx, Wg, bias, nullptr, nullptr, M, E, TOPK, RS, 0, scr, mask);
    CU(cudaGetLastError()); CU(cudaDeviceSynchronize());
    Out o; o.w = dn(w, M * TOPK); o.idx = dn(idx, M * TOPK); o.sc = dn(scr, (size_t)M * E); o.sel = dn(scr + (size_t)M * E, (size_t)M * E);
    cudaFree(w); cudaFree(idx); cudaFree(scr);
    return o;
}
// host reference over the kernel's scores: top-k of sel among rows with ok[row] (ties -> lower row)
static void ref_topk(const float* sel, const std::vector<int>& ok, int* rows) {
    std::vector<int> c; for (int r = 0; r < E; ++r) if (ok[r]) c.push_back(r);
    std::stable_sort(c.begin(), c.end(), [&](int a, int b) { return sel[a] > sel[b]; });
    for (int k = 0; k < TOPK; ++k) rows[k] = c[k];
}

int main() {
    std::mt19937 g(4242);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> hw((size_t)E * K);
    for (auto& v : hw) { __nv_bfloat16 b = __float2bfloat16(nd(g) * 0.02f); memcpy(&v, &b, 2); }
    std::vector<float> hb(E); for (auto& b : hb) b = nd(g) * 0.05f;
    uint16_t* Wg = up<uint16_t>(hw.data(), hw.size() * 2); float* bias = up<float>(hb.data(), E * 4);
    if (!v41k::router_permute(Wg, E, K, 0)) { printf("router_permute failed\n"); return 1; }
    CU(cudaDeviceSynchronize());
    const int MX = 64;
    std::vector<float> hx((size_t)MX * K); for (auto& v : hx) v = nd(g);
    float* dx = up<float>(hx.data(), hx.size() * 4);
    bool ok = true;
    // R1
    {
        std::vector<int> id(E); for (int r = 0; r < E; ++r) id[r] = r;
        int* so = up<int>(id.data(), E * 4); v41k::RouteMask mk; mk.slot_of = so;
        long bad = 0;
        for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 64}) {
            const Out a = call(dx, M, Wg, bias, nullptr), b = call(dx, M, Wg, bias, &mk);
            bad += memcmp(a.w.data(), b.w.data(), a.w.size() * 4) != 0 || a.idx != b.idx;
        }
        printf("R1 all 384 resident, identity slots vs unmasked router: %ld of 9 widths differ %s\n", bad, bad ? "FAIL" : "bit-identical");
        ok &= bad == 0; cudaFree(so);
    }
    // R2 + R3
    std::vector<int> res(E, 0);
    { std::vector<int> p(E); for (int r = 0; r < E; ++r) p[r] = r; std::shuffle(p.begin(), p.end(), g); for (int i = 0; i < 288; ++i) res[p[i]] = 1; }
    for (int perm = 0; perm < 2; ++perm) {
        std::vector<int> slot(E, -1); int nres = 0;
        for (int r = 0; r < E; ++r) if (res[r]) slot[r] = nres++;
        if (perm) { std::vector<int> s(nres); for (int i = 0; i < nres; ++i) s[i] = i; std::shuffle(s.begin(), s.end(), g);
                    for (int r = 0; r < E; ++r) if (slot[r] >= 0) slot[r] = s[slot[r]]; }
        int* so = up<int>(slot.data(), E * 4);
        const int CAP = 50;
        int* ring; CU(cudaMalloc(&ring, CAP * TOPK * 4)); CU(cudaMemset(ring, 0xff, CAP * TOPK * 4));
        int* head; CU(cudaMalloc(&head, 4)); CU(cudaMemset(head, 0, 4));
        v41k::RouteMask mk; mk.slot_of = so; mk.ring = ring; mk.head = head; mk.cap = CAP;
        long bad = 0, miss = 0, nonres = 0, tbad = 0, tot = 0; int h0 = 0;
        std::vector<int> hring(CAP * TOPK, -1);
        for (int M : {1, 8, 3, 64, 2}) {
            const Out o = call(dx, M, Wg, bias, &mk);
            for (int m = 0; m < M; ++m) {
                int rows[TOPK], urows[TOPK];
                ref_topk(&o.sel[(size_t)m * E], res, rows);
                std::vector<int> all(E, 1); ref_topk(&o.sel[(size_t)m * E], all, urows);
                float ws[TOPK], sum = 0.f;
                for (int k = 0; k < TOPK; ++k) { ws[k] = o.sc[(size_t)m * E + rows[k]]; sum += ws[k]; }
                for (int k = 0; k < TOPK; ++k) {
                    const float w = ws[k] / (sum + 1e-20f) * RS;
                    bad += memcmp(&w, &o.w[m * TOPK + k], 4) != 0 || o.idx[m * TOPK + k] != slot[rows[k]];
                    nonres += o.idx[m * TOPK + k] < 0;
                    miss += !res[urows[k]];
                    hring[((h0 + m) % CAP) * TOPK + k] = urows[k];
                }
                ++tot;
            }
            h0 = (h0 + M) % CAP;
            const auto dr = dn(ring, CAP * TOPK); const auto dh = dn(head, 1);
            tbad += dr != hring || dh[0] != h0;
        }
        printf("R2 288/384 resident, %s slots: %ld of %ld (w, idx) differ from the host reference, %ld non-resident picks %s\n",
               perm ? "permuted" : "identity", bad, tot * TOPK, nonres, bad + nonres ? "FAIL" : "bit-exact");
        printf("R3 telemetry ring (cap %d, 5 calls, wraps): %ld mismatching states; unmasked top-6 misses %ld / %ld (%.2f per token) %s\n",
               CAP, tbad, miss, tot * TOPK, (double)miss / tot, tbad ? "FAIL" : "ok");
        ok &= bad == 0 && nonres == 0 && tbad == 0;
        // R4
        if (!perm) {
            long dbad = 0;
            const Out a = call(dx, 64, Wg, bias, &mk), b = call(dx, 64, Wg, bias, &mk);
            dbad += memcmp(a.w.data(), b.w.data(), a.w.size() * 4) != 0 || a.idx != b.idx;
            for (int M : {2, 4, 8, 64}) {
                const Out o = call(dx, M, Wg, bias, &mk);
                for (int m = 0; m < M; ++m) {
                    const Out s = call(dx + (size_t)m * K, 1, Wg, bias, &mk);
                    dbad += memcmp(s.w.data(), &o.w[m * TOPK], TOPK * 4) != 0 || memcmp(s.idx.data(), &o.idx[m * TOPK], TOPK * 4) != 0;
                }
            }
            printf("R4 determinism (repeat, M rows vs M=1): %ld differ %s\n", dbad, dbad ? "FAIL" : "bitwise ok");
            ok &= dbad == 0;
        }
        cudaFree(so); cudaFree(ring); cudaFree(head);
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
