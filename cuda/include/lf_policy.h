// lf_policy.h — C2 lazy-fill residency policies (pure C++, no CUDA: the engine's v41_lazy.cpp and the CPU gate
// tests/gate_lf_policy.cpp share it).
//
// A layer has the U312 resident set (never changes) plus k TAIL SLOTS that hold pulled tail (pruned) experts. Each
// forward of R rows (decode R = 1, verify R = K+1, prefill chunk R <= 2048) produces, per row, the router's UNMASKED
// top-6 gate rows ("requests"). After the forward's MoE has finished, the policy sees the requests and returns a Plan:
// the tail rows to fetch (each into a named slot) and the rows that leave their slot. The engine applies the plan
// before the NEXT forward's router of this layer (strict logical clock: the GPU waits for the fetches), so the
// residency a forward routes with depends only on the requests of earlier forwards, never on I/O timing.
//
// LruPolicy = the C2a U312L policy (ops/levers/c2a_lazy.py LazyCache, d = 1):
//   * a requested tail row in the cache is a hit (moved to MRU);
//   * otherwise it is fetched once (dedupe within the forward), and arrives before the next forward, inserted MRU in
//     request order, evicting from the LRU end above k.
// For R = 1 this is LazyCache.step token for token. For R > 1 every row of the forward routes with the same residency
// (one forward), and the pending list is trimmed to its last k entries: exactly the rows that would survive the
// insertion, so no fetched bytes are thrown away.
#pragma once
#include <algorithm>
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace lf {

struct Fetch { int row, slot; };
struct Plan {
    std::vector<Fetch> fetch;       // rows to read into slots (row's bytes -> slot)
    std::vector<int> evict;         // rows that leave the cache (their slots are reused by `fetch` or freed)
    // telemetry of this forward
    long rows = 0, req_tail = 0, hits = 0, fetches = 0, evictions = 0, trimmed = 0;
    void clear() { fetch.clear(); evict.clear(); rows = req_tail = hits = fetches = evictions = trimmed = 0; }
};

class Policy {
public:
    virtual ~Policy() = default;
    virtual const char* name() const = 0;
    // req: R rows x topk gate rows (unmasked top-k, rank order). Fills `p` (cleared by the caller).
    virtual void on_forward(const int* req, int R, int topk, Plan& p) = 0;
    // slot of a row now (after the last plan was applied), -1 = not cached
    virtual int slot_of(int row) const = 0;
    virtual int size() const = 0;
    virtual void reset() = 0;
};

class LruPolicy : public Policy {
public:
    // is_tail[row] (gate rows, E entries); k slots numbered 0..k-1 (the engine adds the slot base)
    LruPolicy(std::vector<uint8_t> is_tail, int k) : tail_(std::move(is_tail)), k_(k) { reset(); }
    const char* name() const override { return "lru"; }
    void reset() override {
        lru_.clear(); pos_.clear(); slot_.assign(tail_.size(), -1);
        free_.clear(); for (int s = k_ - 1; s >= 0; --s) free_.push_back(s);   // pop_back hands out slot 0 first
    }
    int slot_of(int row) const override { return slot_[row]; }
    int size() const override { return (int)lru_.size(); }
    // the LRU order, LRU first (tests)
    std::vector<int> order() const { return std::vector<int>(lru_.begin(), lru_.end()); }

    void on_forward(const int* req, int R, int topk, Plan& p) override {
        p.rows += R;
        pend_.clear();
        for (int i = 0; i < R; ++i)
            for (int j = 0; j < topk; ++j) {
                const int e = req[i * topk + j];
                if (e < 0 || e >= (int)tail_.size() || !tail_[e]) continue;
                ++p.req_tail;
                auto it = pos_.find(e);
                if (it != pos_.end()) { ++p.hits; lru_.splice(lru_.end(), lru_, it->second); continue; }   // hit: MRU
                if (k_ == 0) continue;
                if (std::find(pend_.begin(), pend_.end(), e) != pend_.end()) continue;               // in flight
                pend_.push_back(e);
            }
        p.fetches += (long)pend_.size();
        if ((int)pend_.size() > k_) {                         // only the last k survive their own insertion
            p.trimmed += (long)pend_.size() - k_;
            pend_.erase(pend_.begin(), pend_.end() - k_);
        }
        p.fetches -= p.trimmed;
        // insert MRU in request order, evict from the LRU end above k
        for (int e : pend_) {
            lru_.push_back(e); pos_[e] = std::prev(lru_.end());
            int s;
            if ((int)lru_.size() > k_) {
                const int v = lru_.front(); lru_.pop_front(); pos_.erase(v);
                s = slot_[v]; slot_[v] = -1;
                p.evict.push_back(v); ++p.evictions;
            } else { s = free_.back(); free_.pop_back(); }
            slot_[e] = s;
            p.fetch.push_back({e, s});
        }
    }
private:
    std::vector<uint8_t> tail_;
    int k_;
    std::list<int> lru_;
    std::unordered_map<int, std::list<int>::iterator> pos_;
    std::vector<int> slot_, free_, pend_;
};

// GPU selftest policy (V41_LF_TEST=reloc): `rows` (ascending by their build slot) are always cached; every forward
// re-fetches all of them, shifted by one slot, so that a slot's bytes change between uses and the rows keep their
// relative slot order (k_combine sums in ascending slot order: the output must equal lazy-off bit
// for bit). Phase A: row i in slot i; phase B: row i in slot i + 1. k = n + 1.
class RelocPolicy : public Policy {
public:
    explicit RelocPolicy(std::vector<int> rows, int E) : rows_(std::move(rows)), slot_(E, -1) { reset(); }
    const char* name() const override { return "reloc"; }
    void reset() override { phase_ = 0; for (size_t i = 0; i < rows_.size(); ++i) slot_[rows_[i]] = (int)i; }
    int slot_of(int row) const override { return slot_[row]; }
    int size() const override { return (int)rows_.size(); }
    void on_forward(const int*, int R, int, Plan& p) override {
        p.rows += R;
        phase_ ^= 1;
        for (size_t i = 0; i < rows_.size(); ++i) {
            const int s = (int)i + phase_;
            slot_[rows_[i]] = s;
            p.fetch.push_back({rows_[i], s});
        }
        p.fetches += (long)rows_.size();
    }
private:
    std::vector<int> rows_, slot_;
    int phase_ = 0;
};

// ===================================================================================================== C2-384 (12-14)
// Tail rank: gate row -> rank among the layer's tail rows (ascending row id), -1 for resident rows. The canonical
// combine key of a tail expert is n_resident + rank (lf_order.h), independent of the slot it occupies.
inline std::vector<int> tail_rank(const std::vector<uint8_t>& is_tail) {
    std::vector<int> r(is_tail.size(), -1);
    int n = 0;
    for (size_t i = 0; i < is_tail.size(); ++i) if (is_tail[i]) r[i] = n++;
    return r;
}

// Memory clause. The slots are pinned host memory taken from the unified pool, and allocations made AFTER lazy-fill
// attaches (the C1 RAM tier, up to V41_C1_MB; graphs; chat/spec workspaces) still come out of MemAvailable. Phase 1 r2
// measured an attach -> run-minimum drop of 0.7-1.1 GiB with the C1 tier nearly empty: an attach-time clamp that
// ignores them let the run sit below the floor (k 1: 3.51 GiB < 4). effective k = the largest k <= k_req with
//   avail - fixed_gib - k * per_k_gib - deferred_gib - margin_gib >= reserve_gib       (fixed = the SYNC spill arena)
inline int effective_k(double avail_gib, double reserve_gib, double deferred_gib, double margin_gib, double fixed_gib,
                       double per_k_gib, int k_req) {
    if (k_req <= 0 || per_k_gib <= 0) return 0;
    const double room = avail_gib - reserve_gib - deferred_gib - margin_gib - fixed_gib;
    if (room < per_k_gib) return 0;
    const int k = (int)(room / per_k_gib);
    return k < k_req ? k : k_req;
}

// SYNC policy (exact all-384): every tail row a forward routes to is made present BEFORE that forward's experts run
// (the GPU stalls at the layer until the reads land). k LRU cache slots per layer plus a spill area shared by all
// layers (spill >= n_tail - k, so one round always suffices, whatever M). Within one forward:
//   * the distinct tail rows are taken in row-priority order (row 0's picks first, rank order inside a row);
//   * a cached row is a hit (MRU) and is PINNED for this forward;
//   * a miss takes a free slot, else the LRU UNPINNED slot (eviction), else a spill index (this forward only, never
//     cached). Pins are dropped at the end of on_demand.
// prefetch() (lookahead, Ergo L-PREFETCH/L-LOOKAHEAD): predicted rows that are not cached are fetched into the cache at
// low priority, at most `budget` per call, inserted MRU; never a spill. Output never depends on any of this.
struct SyncPlan {
    std::vector<Fetch> fetch;       // misses -> cache slot (the GPU waits for them)
    std::vector<Fetch> spill;       // misses that did not fit the cache -> spill index (slot field), this forward only
    std::vector<int> evict;         // rows that left the cache
    std::vector<Fetch> hit;         // cached rows used by this forward (row, slot)
    long rows = 0, req_tail = 0, distinct = 0, hits = 0, fetches = 0, spills = 0, evictions = 0;
    void clear() { fetch.clear(); spill.clear(); evict.clear(); hit.clear(); rows = req_tail = distinct = hits = fetches = spills = evictions = 0; }
};
struct PrefetchPlan {
    std::vector<Fetch> fetch; std::vector<int> evict;
    long issued = 0, skipped_cached = 0;
    void clear() { fetch.clear(); evict.clear(); issued = skipped_cached = 0; }
};

class SyncPolicy {
public:
    SyncPolicy(std::vector<uint8_t> is_tail, int k) : tail_(std::move(is_tail)), k_(k) { reset(); }
    void reset() {
        lru_.clear(); pos_.clear(); slot_.assign(tail_.size(), -1); row_of_.assign(k_, -1);
        free_.clear(); for (int s = k_ - 1; s >= 0; --s) free_.push_back(s);
        pinned_.assign(tail_.size(), 0); used_prefetch_.assign(tail_.size(), 0);
    }
    int k() const { return k_; }
    int slot_of(int row) const { return slot_[row]; }
    int row_in(int slot) const { return row_of_[slot]; }
    int size() const { return (int)lru_.size(); }
    std::vector<int> order() const { return std::vector<int>(lru_.begin(), lru_.end()); }
    bool is_tail(int row) const { return row >= 0 && row < (int)tail_.size() && tail_[row]; }
    long prefetch_used = 0;         // prefetched rows later served as a hit (telemetry)

    void on_demand(const int* req, int R, int topk, SyncPlan& p) {
        p.rows += R;
        need_.clear();
        for (int i = 0; i < R; ++i)
            for (int j = 0; j < topk; ++j) {
                const int e = req[i * topk + j];
                if (!is_tail(e)) continue;
                ++p.req_tail;
                if (std::find(need_.begin(), need_.end(), e) == need_.end()) need_.push_back(e);
            }
        p.distinct += (long)need_.size();
        int nspill = 0;
        for (int e : need_) {                                    // hits first: they pin before any miss evicts
            auto it = pos_.find(e);
            if (it == pos_.end()) continue;
            lru_.splice(lru_.end(), lru_, it->second);
            pinned_[e] = 1; ++p.hits; p.hit.push_back({e, slot_[e]});
            if (used_prefetch_[e]) { ++prefetch_used; used_prefetch_[e] = 0; }
        }
        for (int e : need_) {
            if (pinned_[e]) continue;
            int s = -1;
            if (!free_.empty()) { s = free_.back(); free_.pop_back(); }
            else {
                for (auto it = lru_.begin(); it != lru_.end(); ++it)
                    if (!pinned_[*it]) { const int v = *it; s = slot_[v]; drop(v); p.evict.push_back(v); ++p.evictions; break; }
            }
            if (s < 0) { p.spill.push_back({e, nspill++}); ++p.spills; continue; }
            insert(e, s); pinned_[e] = 1;
            p.fetch.push_back({e, s}); ++p.fetches;
        }
        for (int e : need_) pinned_[e] = 0;
    }
    // ranked predictions (best first); fetch at most budget non-cached tail rows (the GPU never waits for these)
    void prefetch(const int* rows, int n, int budget, PrefetchPlan& p) {
        for (int i = 0; i < n && budget > 0; ++i) {
            const int e = rows[i];
            if (!is_tail(e)) continue;
            if (slot_[e] >= 0) { ++p.skipped_cached; continue; }
            if (std::find_if(p.fetch.begin(), p.fetch.end(), [&](const Fetch& f) { return f.row == e; }) != p.fetch.end()) continue;
            if (k_ == 0) return;
            int s;
            if (!free_.empty()) { s = free_.back(); free_.pop_back(); }
            else { const int v = lru_.front(); s = slot_[v]; drop(v); p.evict.push_back(v); }
            insert(e, s); used_prefetch_[e] = 1;
            p.fetch.push_back({e, s}); ++p.issued; --budget;
        }
    }
private:
    void drop(int v) { lru_.erase(pos_[v]); pos_.erase(v); row_of_[slot_[v]] = -1; slot_[v] = -1; used_prefetch_[v] = 0; }
    void insert(int e, int s) { lru_.push_back(e); pos_[e] = std::prev(lru_.end()); slot_[e] = s; row_of_[s] = e; }
    std::vector<uint8_t> tail_;
    int k_;
    std::list<int> lru_;
    std::unordered_map<int, std::list<int>::iterator> pos_;
    std::vector<int> slot_, row_of_, free_, need_;
    std::vector<uint8_t> pinned_, used_prefetch_;
};

} // namespace lf
