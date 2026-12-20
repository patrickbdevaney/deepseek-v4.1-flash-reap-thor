// gate_lf_policy.cpp — CPU gate for include/lf_policy.h (C2 lazy-fill), no CUDA.
//   build/gate_lf_policy <ref.bin from ops/c2/lf_policy_ref.py>
// 1. LruPolicy driven one row per forward reproduces the C2a LazyCache (d = 1) token for token: the tail rows the
//    token may route to (cache contents at its routing) and the counters req_tail / hits(=served) / fetches / evictions.
// 2. Multi-row forwards: the trimmed plan leaves the same cache (order included) as inserting every pending row, and
//    never fetches a row that is evicted by the same plan.
// 3. Slot bookkeeping: slots are unique, in [0, k), cached rows == rows with a slot, every fetch targets a slot that
//    the plan freed or that was free.
// 4. RelocPolicy: rows alternate between slot i and i + 1, keeping their relative order.
#include "lf_policy.h"
#include <cstdio>
#include <cstdlib>
#include <list>
#include <random>
#include <set>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; if (fails < 20) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } } while (0)

static bool slots_consistent(const lf::LruPolicy& P, int E, int k) {
    std::set<int> used; int n = 0;
    for (int r = 0; r < E; ++r) { const int s = P.slot_of(r); if (s < 0) continue; ++n; if (s >= k || !used.insert(s).second) return false; }
    return n == P.size();
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: gate_lf_policy ref.bin\n"); return 2; }
    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    auto rd = [&](void* p, size_t n) { if (fread(p, 1, n, f) != n) { fprintf(stderr, "short ref file\n"); exit(2); } };
    int hdr[4]; rd(hdr, 16);
    const int ncase = hdr[0], E = hdr[1], topk = hdr[2];
    long tokens_checked = 0;
    for (int c = 0; c < ncase; ++c) {
        int ch[4]; rd(ch, 16);
        const int k = ch[0], T = ch[2], nt = ch[3];
        std::vector<int> tail(nt), req((size_t)T * topk); rd(tail.data(), nt * 4); rd(req.data(), req.size() * 4);
        std::vector<uint8_t> is_tail(E, 0); for (int r : tail) is_tail[r] = 1;
        lf::LruPolicy P(is_tail, k);
        lf::Plan tot, p; long last_ev = 0;   // C2a inserts (and evicts for) the last token's fetches only at T, never reached
        for (int t = 0; t < T; ++t) {
            int n; rd(&n, 4); std::vector<int> want(n); rd(want.data(), n * 4);
            std::vector<int> have;
            for (int r : tail) if (P.slot_of(r) >= 0) have.push_back(r);
            CHECK(have == want, "case %d (k %d) token %d: allowed tail set differs (%zu vs %d)", c, k, t, have.size(), n);
            p.clear(); P.on_forward(&req[(size_t)t * topk], 1, topk, p);
            tot.rows += p.rows; tot.req_tail += p.req_tail; tot.hits += p.hits; tot.fetches += p.fetches; tot.evictions += p.evictions; last_ev = p.evictions;
            if (k >= topk) CHECK(p.trimmed == 0, "R=1 never trims when k >= topk (k %d)", k);
            CHECK(slots_consistent(P, E, k), "case %d token %d: slot bookkeeping", c, t);
            ++tokens_checked;
        }
        long long st[6]; rd(st, 48);
        // counters: C2a counts a fetch even when k < topk drops it at once (k 0, k 1); compare where nothing is trimmed
        if (k >= topk) CHECK(tot.rows == st[0] && tot.req_tail == st[1] && tot.hits == st[2] && tot.hits == st[3] && tot.fetches == st[4] &&
              tot.evictions - last_ev == st[5], "case %d k %d: stats %ld %ld %ld %ld %ld vs ref %lld %lld %lld(served %lld) %lld %lld", c, k,
              tot.rows, tot.req_tail, tot.hits, tot.fetches, tot.evictions, st[0], st[1], st[2], st[3], st[4], st[5]);
        printf("case %2d k %2d T %4d: req_tail %6ld served %.3f fetches/tok %.3f  %s\n", c, k, T, tot.req_tail,
               tot.req_tail ? (double)tot.hits / tot.req_tail : 0.0, (double)tot.fetches / T, fails ? "" : "ok");
    }
    fclose(f);
    // 2 + 3: multi-row forwards vs an untrimmed reference LRU
    std::mt19937 g(7);
    for (int k : {1, 4, 8, 16}) for (int R : {2, 4, 64, 1024}) {
        const int E2 = 384; std::vector<uint8_t> is_tail(E2, 0); for (int r = 0; r < 72; ++r) is_tail[r * 5] = 1;
        lf::LruPolicy P(is_tail, k);
        std::list<int> ref;                                   // untrimmed: insert all pending, evict above k
        for (int it = 0; it < 30; ++it) {
            std::vector<int> req((size_t)R * 6);
            for (auto& v : req) v = (int)(g() % E2);
            std::set<int> before; for (int r = 0; r < E2; ++r) if (P.slot_of(r) >= 0) before.insert(r);
            std::vector<int> pend;
            for (int v : req) {
                if (!is_tail[v]) continue;
                auto i = std::find(ref.begin(), ref.end(), v);
                if (i != ref.end()) { ref.splice(ref.end(), ref, i); continue; }
                if (std::find(pend.begin(), pend.end(), v) == pend.end()) pend.push_back(v);
            }
            for (int v : pend) { ref.push_back(v); if ((int)ref.size() > k) ref.pop_front(); }
            lf::Plan p; P.on_forward(req.data(), R, 6, p);
            CHECK(P.order() == std::vector<int>(ref.begin(), ref.end()), "k %d R %d it %d: trimmed LRU != untrimmed", k, R, it);
            std::set<int> ev(p.evict.begin(), p.evict.end());
            for (auto& fe : p.fetch) {
                CHECK(!ev.count(fe.row), "fetched row evicted by its own plan");
                CHECK(!before.count(fe.row), "fetch of a cached row");
            }
            CHECK((int)p.fetch.size() <= k, "more fetches than slots");
            CHECK(slots_consistent(P, E2, k), "k %d R %d: slot bookkeeping", k, R);
        }
    }
    // 4: reloc
    {
        lf::RelocPolicy Rp({10, 20, 30}, 384);
        int last[3] = {0, 1, 2};
        for (int it = 0; it < 6; ++it) {
            lf::Plan p; Rp.on_forward(nullptr, 1, 6, p);
            CHECK(p.fetch.size() == 3 && p.evict.empty(), "reloc plan shape");
            for (int i = 0; i < 3; ++i) { CHECK(p.fetch[i].slot == i + ((it + 1) & 1), "reloc slot"); CHECK(p.fetch[i].slot != last[i], "reloc moves"); last[i] = p.fetch[i].slot; }
            CHECK(p.fetch[0].slot < p.fetch[1].slot && p.fetch[1].slot < p.fetch[2].slot, "reloc order");
        }
    }
    printf("gate_lf_policy: %ld reference tokens; %s (%d failures)\n", tokens_checked, fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
