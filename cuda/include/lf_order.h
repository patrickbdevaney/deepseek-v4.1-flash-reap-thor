// lf_order.h — the routed-expert combine order, shared by the k_combine kernel (kernels/v41/v41_moe.cu) and the CPU
// tests (tests/gate_lf_policy.cpp), so the tests check the code the GPU runs.
//
// k_combine sums a token's top-k down rows in ascending ORDER KEY. Without lazy-fill the key is the slot id (the
// legacy order, bit for bit). With lazy-fill a tail (pulled) expert's slot depends on cache history (which slot the
// LRU freed), so ordering by slot made the fp32 sum -- and the output -- depend on history, k and I/O luck. The
// lazy-fill key is canonical: resident slot s -> s, a tail expert -> n_resident + its rank among the layer's tail
// rows, whatever slot (cache or spill) it occupies. Same picks => same sum, bit for bit.
#pragma once

#if defined(__CUDACC__)
#define LF_HD __host__ __device__ __forceinline__
#else
#define LF_HD inline
#endif

namespace lf {

// e[0..topk) = keys ascending, p[0..topk) = the matching pair index. Stable insertion sort (ties keep pick order).
// key: per pick ORDER KEY (null = the slot ids `idx`, the legacy order). All arrays point at this token's picks.
LF_HD void combine_order(const int* idx, const int* inv, const int* key, int topk, int* e, int* p) {
    for (int j = 0; j < topk; ++j) {
        const int ej = key ? key[j] : idx[j], pj = inv[j];
        int k = j;
        while (k > 0 && e[k - 1] > ej) { e[k] = e[k - 1]; p[k] = p[k - 1]; --k; }
        e[k] = ej; p[k] = pj;
    }
}

// order key of a slot: resident slots keep their id, tail slots (>= n_res) read the host-maintained table
LF_HD int slot_key(int slot, int n_res, const int* tail_key) { return slot < n_res ? slot : tail_key[slot]; }

} // namespace lf
