// v41_lazy.h — C2 lazy-fill: the tail (pruned) experts of a U312-class build pulled from NVMe on demand into a per-layer
// cache of k slots, on top of a build whose gate covers all 384 experts (D2 item 4: rmask.slot_of maps a gate row to its
// resident slot). Two modes (C2-384, SPRINT_LOG 2026-12-14):
//
//   ASYNC (V41_LF_MODE=async, the C2-E design and the C2a replay policy, d = 1): the router masks rows that are not
//     present; a forward's requests are planned after its MoE (LRU), fetched, and committed before the NEXT forward of
//     the layer (strict logical clock: the GPU waits per layer for the previous forward's reads). A miss is masked for
//     the token that triggers it. Output depends on residency history, never on I/O timing.
//   SYNC (V41_LF_MODE=sync): nothing is masked. After the router the stream signals the host (lf_req) and waits (lf_ack)
//     until every routed tail row is present: a cache hit, a fetch into an LRU slot (pinned rows are never evicted), or
//     -- when the k slots are all pinned by this forward -- a read into a spill slot shared by all layers (spill =
//     n_tail - k records, so one round always suffices for any M). A remap kernel then points each pick at its live
//     slot. Output = the all-384 model's routing (exact top-6), independent of k, history and I/O timing (the combine
//     order is canonical, lf_order.h). Lookahead (V41_LF_LOOKAHEAD=B > 0, decode/verify only): the NEXT layer's router
//     on this layer's FFN input ranks predicted rows; up to B of them per row-0 are fetched into the next layer's cache
//     at low priority (Ergo L-PREFETCH / L-LOOKAHEAD); a true miss promotes them. Prediction only moves stall time.
//
// Data path (Engram's row-store pattern, no CUDA call off the main thread): k slots per layer of 3 x part bytes in a
// cudaHostRegister'd arena read in place by the expert kernels (slots n_routed .. n_routed+k-1 of the last D2 IQ1_M
// pool), spill slots after them; flags, rings, slot maps and the tail key table in mapped host memory. I/O: O_DIRECT
// preads of V41_LF_PIECE_KB pieces by V41_LF_IO_THREADS readers (default 16 = Ergo's measured qd16 sweet spot) from
// two queues (demand first, prefetch below it, Ergo IoPool).
//
// Environment (read once in Engine::load, after every other allocation):
//   V41_LF=1                 on (default off: nothing is allocated, no flag, no ring, graphs unchanged)
//   V41_LF_MODE=async|sync   default async (the C2-E behaviour)
//   V41_LF_K=8               cache slots per layer requested
//   V41_LF_RESERVE_GIB=4     memory floor; effective k (lf::effective_k) keeps
//                            MemAvailable - spill - k*per_k - deferred - margin >= reserve, where deferred = the C1 RAM
//                            tier budget (allocated later, V41_C1_MB) and margin = V41_LF_MARGIN_GIB (default 1.25: the
//                            attach -> run-minimum drop phase 1 r2 measured was 0.7-1.1 GiB)
//   V41_LF_STRICT=1          default 1: abort the load when the effective k < V41_LF_K (a gate must never run a
//                            smaller k silently, as phase 1 r2's b4 did at k 1). 0 = clamp and print.
//   V41_LF_SPILL=n           SYNC spill slots (default n_tail_max - k; smaller is refused: exactness needs one round)
//   V41_LF_LOOKAHEAD=B       SYNC prefetch budget per layer per forward (default 0)
//   V41_LF_DIR=dir           the NVMe tail files L<LL>.v41tail (ops/c2/tail_nvme.py)
//   V41_LF_IO_THREADS=16     O_DIRECT readers; V41_LF_PIECE_KB=1024 read size (records are split across readers)
//   V41_LF_STATS=path        one JSON line appended at exit (counters, latency / stall percentiles)
//   V41_DEMOTE=list.json     (read by Engine::load; needs V41_LF=1) resident D2 IQ1_M experts NOT uploaded, served like tail
//                            rows from their records in place in the build's layer files (lf_demote.h; c384_demote.py).
//                            Their combine key is their original slot: SYNC + demote == SYNC without it, bit for bit.
//   V41_LF_TEST=reloc        GPU selftest (ASYNC): per layer the 3 resident experts in slots n-3..n-1 become "tail" rows,
//                            re-read into alternating slots every forward; output must equal lazy-fill off bit for bit
#pragma once
#include <memory>
#include <string>

namespace v41m { struct Model; }

namespace v41lf {

struct Config {
    bool on = false;
    bool sync = false;
    int k = 8;
    double reserve_gib = 4.0, margin_gib = 1.25;
    double deferred_gib = 0;          // set by the engine: memory allocated after attach (C1 RAM tier budget)
    bool strict = true;
    int spill = -1;                   // -1 = n_tail_max - k (SYNC)
    int lookahead = 0;
    std::string dir;
    int io_threads = 16;
    size_t piece = 1 << 20;
    std::string stats_out;
    std::string test, test_dir;
    static Config from_env();
};

class LazyFill {
public:
    LazyFill();
    ~LazyFill();
    // Attach to every pooled layer of m and start the threads. Returns the effective k (ASYNC: 0 = not attached, too
    // little memory). Throws on a malformed tail file, a layout mismatch, or (strict) an effective k below the request.
    int init(v41m::Model& m, const Config& c);
    void stop();                      // joins the threads, prints the summary (and writes V41_LF_STATS)
    int k() const;
    bool sync() const;
    // C1 prefix-cache fingerprint tag: SYNC output is independent of k ("|lfsync"); ASYNC depends on it ("|lf<k>")
    std::string key_tag() const;
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace v41lf
