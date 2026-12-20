// gate_lf_384.cpp — CPU unit tests for the C2-384 fixes and the SYNC policy (no CUDA, no model data).
//   g++ -O2 -std=c++17 -Wall -I include tests/gate_lf_384.cpp -o build/gate_lf_384 && build/gate_lf_384
// T1 combine order (lf_order.h, the code k_combine runs): key == null is the legacy slot order bit for bit; with the
//    canonical key the fp32 routed sum of a token is identical whichever tail slots its experts occupy (the C2-E
//    engine ordered by slot, so the sum depended on LRU history: a history-dependent output).
// T2 memory clause (effective_k): reproduces the phase-1 r2 b4 clamp (attach 4.3-4.6 GiB -> k 1, run minimum 3.5 GiB
//    under the 4 GiB floor) and shows the corrected clause refuses k > 0 there; the 200k k16 budget arithmetic.
// T3 SyncPolicy: every distinct tail row a forward routes to is served exactly once (hit | fetch | spill); a row needed
//    by the forward is never evicted by it; spills == max(0, distinct - k) and never exceed n_tail - k; slot
//    bookkeeping; prefetch never touches the demand result and its rows are reused.
// T4 SYNC == exact: over random routing streams the computed expert set of every row equals its unmasked top-k for
//    every k in {0, 4, 8, 16} and with/without prefetch; ASYNC (LruPolicy, d = 1) is reported for contrast.
// T5 V41_DEMOTE lookup mapping (lf_demote.h, the code the engine runs; synthetic build, no model data): the Store's
//    compacted positions skip exactly the demoted stacked rows; the served slot_of drops exactly the demoted rows and
//    refuses a non-resident / wrong-slot entry; served = tail-file rows + demoted rows == the non-resident rows; the
//    combine keys (demoted row -> its original slot) give the SAME order, so the same fp32 sum, as the no-demote build
//    for every token; SyncPolicy over the served set stays exact with spill = n_tail + D - k; the memory arithmetic
//    of the C2-384 resolve (D = 15 frees 40 x 15 records, k16 fits where it did not); pread_aligned at unaligned
//    offsets and an unaligned EOF (temp file).
#include "lf_order.h"
#include "lf_policy.h"
#include "lf_demote.h"
#include <fcntl.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; if (fails < 30) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } } while (0)

// the pre-12-14 k_combine loop, verbatim (slot order)
static void legacy_order(const int* idx, const int* inv, int topk, int* e, int* p) {
    for (int j = 0; j < topk; ++j) {
        int ej = idx[j], pj = inv[j], k = j;
        while (k > 0 && e[k - 1] > ej) { e[k] = e[k - 1]; p[k] = p[k - 1]; --k; }
        e[k] = ej; p[k] = pj;
    }
}
static float routed_sum(const int* idx, const int* inv, const int* key, int topk, const std::vector<float>& down, int D, int d) {
    int e[16], p[16];
    lf::combine_order(idx, inv, key, topk, e, p);
    float s = 0.f;
    for (int j = 0; j < topk; ++j) s += down[(size_t)p[j] * D + d];
    return s;
}

static void t1_combine(std::mt19937& g) {
    const int topk = 6, S = 312, k = 16, D = 64;
    long checked = 0, slot_order_diffs = 0;
    for (int it = 0; it < 4000; ++it) {
        // legacy equivalence on random slots (with ties)
        int idx[16], inv[16], e0[16], p0[16], e1[16], p1[16];
        for (int j = 0; j < topk; ++j) { idx[j] = (int)(g() % 40); inv[j] = j; }
        legacy_order(idx, inv, topk, e0, p0);
        lf::combine_order(idx, inv, nullptr, topk, e1, p1);
        CHECK(!memcmp(e0, e1, topk * 4) && !memcmp(p0, p1, topk * 4), "null key must be the legacy order");
        // a token: 6 distinct experts, some resident (slot < S), some tail (rank r -> key S + r); two histories put the
        // same tail experts in different cache slots. The down rows are the expert outputs (same expert => same row).
        std::set<int> ex; while ((int)ex.size() < topk) ex.insert((int)(g() % 384));
        std::vector<int> rows(ex.begin(), ex.end()); std::shuffle(rows.begin(), rows.end(), g);   // router rank order
        std::vector<float> val((size_t)384 * D);
        for (auto& v : val) v = std::ldexp((float)((int)(g() % 2000001) - 1000000), -(int)(g() % 30));
        auto run = [&](unsigned seed) {
            std::mt19937 h(seed);
            std::vector<int> perm(k); for (int i = 0; i < k; ++i) perm[i] = i; std::shuffle(perm.begin(), perm.end(), h);
            int sidx[16], skey[16], sinv[16]; std::vector<float> down((size_t)topk * D);
            int t = 0;
            for (int j = 0; j < topk; ++j) {
                const int r = rows[j];
                const bool tail = r >= S;                          // toy build: rows >= 312 are the tail
                sidx[j] = tail ? S + perm[t++] : r;                // tail slot = wherever the LRU put it
                skey[j] = tail ? S + (r - S) : r;                  // canonical: n_res + tail rank
                sinv[j] = j;
                memcpy(&down[(size_t)j * D], &val[(size_t)r * D], D * 4);
            }
            std::vector<float> a(D), b(D);
            for (int d = 0; d < D; ++d) { a[d] = routed_sum(sidx, sinv, skey, topk, down, D, d); b[d] = routed_sum(sidx, sinv, nullptr, topk, down, D, d); }
            return std::make_pair(a, b);
        };
        auto h1 = run(g()), h2 = run(g());
        CHECK(!memcmp(h1.first.data(), h2.first.data(), D * 4), "canonical key: the sum must not depend on the tail slots");
        slot_order_diffs += memcmp(h1.second.data(), h2.second.data(), D * 4) != 0;
        ++checked;
    }
    printf("T1 combine order: %ld tokens; canonical key history-invariant; slot order (C2-E engine) differed in %ld (%.1f%%)\n",
           checked, slot_order_diffs, 100.0 * slot_order_diffs / checked);
    CHECK(slot_order_diffs > 0, "the test should be able to see the slot-order defect");
}

static void t2_memory() {
    const double per_k = 40 * 7741440.0 / 1073741824.0;          // 0.2884 GiB per slot over 40 layers
    // phase 1 r2 b4: k8 requested, reserve 4, attach-time MemAvailable that yields effective 1 (summary "k 1")
    for (double avail = 4.30; avail < 4.57; avail += 0.05)
        CHECK(lf::effective_k(avail, 4.0, 0, 0, 0, per_k, 8) == 1, "old clause at %.2f GiB should give k 1", avail);
    // the run then fell 0.7-1.1 GiB (min 3.59 / 3.51): the corrected clause (margin 1.25 + C1 RAM tier 2 GiB) gives 0
    CHECK(lf::effective_k(4.45, 4.0, 2.0, 1.25, 0, per_k, 8) == 0, "corrected clause must refuse k > 0 at 4.45 GiB");
    // k8 at the C2-E floor needs attach avail >= 4 + 1.25 + 2 + 8 * per_k
    const double need8 = 4.0 + 1.25 + 2.0 + 8 * per_k;
    CHECK(lf::effective_k(need8 + 1e-9, 4.0, 2.0, 1.25, 0, per_k, 8) == 8, "k8 fits at %.2f", need8);
    CHECK(lf::effective_k(need8 - 0.01, 4.0, 2.0, 1.25, 0, per_k, 8) == 7, "k7 just below");
    // SYNC k16 + spill (72 - 16 records shared by all layers) at the 3 GiB floor, C1 tier capped at 512 MiB
    const double spill = 56 * 7741440.0 / 1073741824.0;
    const double need16 = 3.0 + 0.5 + 1.25 + spill + 16 * per_k;
    CHECK(lf::effective_k(need16, 3.0, 0.5, 1.25, spill, per_k, 16) == 16, "k16 SYNC budget");
    printf("T2 memory: r2 clamp reproduced (k 1 at 4.30-4.55 GiB); k8 needs attach avail >= %.2f GiB (C1 2 GiB); "
           "SYNC k16 + spill %.2f GiB needs >= %.2f GiB at the 3 GiB floor (C1 0.5 GiB)\n", need8, spill, need16);
}

struct Stream { int E, ntail; std::vector<uint8_t> is_tail; std::vector<int> req; std::vector<int> R; };
static Stream make_stream(std::mt19937& g, int E, int ntail, int forwards, int maxR, double tail_p) {
    Stream s; s.E = E; s.ntail = ntail; s.is_tail.assign(E, 0);
    std::vector<int> all(E); for (int i = 0; i < E; ++i) all[i] = i; std::shuffle(all.begin(), all.end(), g);
    std::vector<int> tail(all.begin(), all.begin() + ntail), res(all.begin() + ntail, all.end());
    for (int r : tail) s.is_tail[r] = 1;
    std::discrete_distribution<int> hot(ntail, 0, 1, [](double x) { return std::pow(x + 0.02, -0.8); });   // skewed tail
    for (int f = 0; f < forwards; ++f) {
        const int R = 1 + (int)(g() % maxR); s.R.push_back(R);
        for (int i = 0; i < R; ++i) {
            std::set<int> picks;
            while ((int)picks.size() < 6) {
                const bool t = std::uniform_real_distribution<double>(0, 1)(g) < tail_p;
                picks.insert(t ? tail[hot(g)] : res[g() % res.size()]);
            }
            std::vector<int> v(picks.begin(), picks.end()); std::shuffle(v.begin(), v.end(), g);
            s.req.insert(s.req.end(), v.begin(), v.end());
        }
    }
    return s;
}

static void t3_t4_sync(std::mt19937& g) {
    const int E = 384, ntail = 72, topk = 6;
    for (int maxR : {1, 4, 8, 64}) {
        Stream st = make_stream(g, E, ntail, 3000, maxR, 0.15);
        for (int k : {0, 4, 8, 16}) for (int pf : {0, 2}) {
            lf::SyncPolicy P(st.is_tail, k);
            lf::LruPolicy A(st.is_tail, k);
            long off = 0, exact_rows = 0, rows = 0, async_masked = 0, spills = 0, fetches = 0, hits = 0, max_spill = 0;
            for (size_t f = 0; f < st.R.size(); ++f) {
                const int R = st.R[f];
                const int* rq = &st.req[off];
                std::set<int> cached_before;
                for (int r = 0; r < E; ++r) if (P.slot_of(r) >= 0) cached_before.insert(r);
                lf::SyncPlan p; P.on_demand(rq, R, topk, p);
                // T3: coverage, exactly once
                std::set<int> need, served;
                for (int i = 0; i < R * topk; ++i) if (st.is_tail[rq[i]]) need.insert(rq[i]);
                for (auto& x : p.hit) { CHECK(served.insert(x.row).second, "row served twice"); CHECK(cached_before.count(x.row), "hit not cached"); }
                for (auto& x : p.fetch) { CHECK(served.insert(x.row).second, "row served twice"); CHECK(!cached_before.count(x.row), "fetch of a cached row"); CHECK(x.slot >= 0 && x.slot < k, "bad slot"); }
                for (auto& x : p.spill) { CHECK(served.insert(x.row).second, "row served twice"); CHECK(x.slot >= 0 && x.slot < ntail - k, "spill index %d >= n_tail - k", x.slot); }
                CHECK(served == need, "forward %zu: served set != needed tail set", f);
                for (int v : p.evict) CHECK(!need.count(v), "evicted a row this forward needs");
                CHECK((long)p.spill.size() == std::max(0L, (long)need.size() - k), "spills %zu != max(0, distinct %zu - k %d)", p.spill.size(), need.size(), k);
                // slot bookkeeping: unique, in range, cached rows have a slot, fetched rows now cached at their slot
                std::set<int> used; int n = 0;
                for (int r = 0; r < E; ++r) { const int s = P.slot_of(r); if (s < 0) continue; ++n; CHECK(s < k && used.insert(s).second, "slot clash"); CHECK(P.row_in(s) == r, "row_in"); }
                CHECK(n == P.size() && n <= k, "cache size");
                for (auto& x : p.fetch) CHECK(P.slot_of(x.row) == x.slot, "fetched row not at its slot");
                // T4: SYNC computes the exact top-k of every row (every tail pick is present: hit, fetch or spill)
                for (int i = 0; i < R; ++i) {
                    bool ok = true;
                    for (int j = 0; j < topk; ++j) { const int e = rq[i * topk + j]; if (st.is_tail[e] && !served.count(e)) ok = false; }
                    exact_rows += ok; ++rows;
                }
                // ASYNC contrast: a tail pick not cached before the forward is masked for it (d = 1)
                std::set<int> a_before; for (int r = 0; r < E; ++r) if (A.slot_of(r) >= 0) a_before.insert(r);
                for (int i = 0; i < R * topk; ++i) if (st.is_tail[rq[i]] && !a_before.count(rq[i])) ++async_masked;
                lf::Plan ap; A.on_forward(rq, R, topk, ap);
                spills += (long)p.spill.size(); fetches += (long)p.fetch.size(); hits += (long)p.hit.size();
                max_spill = std::max(max_spill, (long)p.spill.size());
                // lookahead: rank the next forward's true picks first (an oracle predictor), budget pf
                if (pf && f + 1 < st.R.size()) {
                    lf::PrefetchPlan pp; P.prefetch(&st.req[off + (size_t)R * topk], st.R[f + 1] * topk, pf, pp);
                    for (auto& x : pp.fetch) CHECK(P.slot_of(x.row) == x.slot, "prefetched row not at its slot");
                    CHECK((int)pp.fetch.size() <= pf, "prefetch over budget");
                }
                off += (size_t)R * topk;
            }
            CHECK(exact_rows == rows, "SYNC must be exact on every row");
            if (maxR == 1 || maxR == 4)
                printf("T3/T4 maxR %2d k %2d prefetch %d: %ld rows exact %ld | SYNC hits %ld fetches %ld spills %ld (max %ld/forward) "
                       "prefetch_used %ld | ASYNC masked picks %ld\n", maxR, k, pf, rows, exact_rows, hits, fetches, spills, max_spill,
                       P.prefetch_used, async_masked);
        }
    }
}


static void t5_demote(std::mt19937& g) {
    const int E = 384, S = 312, topk = 6, D = 15, lo = 1;
    long tokens = 0, sync_rows = 0, sync_exact = 0;
    for (int it = 0; it < 200; ++it) {
        // a synthetic U312 layer: 312 residents in slots 0..311 (pool [1, 312) is D2 IQ1_M), 72 tail rows
        std::vector<int> rows(E); for (int i = 0; i < E; ++i) rows[i] = i; std::shuffle(rows.begin(), rows.end(), g);
        std::vector<int> slot_of(E, -1); for (int s = 0; s < S; ++s) slot_of[rows[s]] = s;
        std::vector<uint8_t> is_tail(E, 0); for (int i = S; i < E; ++i) is_tail[rows[i]] = 1;
        lfd::Layer ly; ly.L = 7; ly.lo = lo; ly.hi = S;
        std::set<int> dslots; while ((int)dslots.size() < D) dslots.insert(lo + (int)(g() % (S - lo)));
        for (int s : dslots) { lfd::Rec r; r.row = rows[s]; r.slot = s; r.stacked = s - lo; for (int q = 0; q < 3; ++q) r.off[q] = 4096 + q * 1000003ull + r.stacked * lfd::PART; ly.recs.push_back(r); }
        // Store compaction: dropped stacked rows -> -1, the rest keep their order densely
        std::vector<int> drop; for (auto& r : ly.recs) drop.push_back(r.stacked); std::sort(drop.begin(), drop.end());
        const std::vector<int> pos = lfd::compact_pos(S - lo, drop);
        int c = 0, nd = 0;
        for (int i = 0; i < S - lo; ++i) {
            if (std::binary_search(drop.begin(), drop.end(), i)) { CHECK(pos[i] == -1, "dropped row %d has a position", i); ++nd; }
            else { CHECK(pos[i] == c, "row %d at %d != %d", i, pos[i], c); ++c; }
        }
        CHECK(nd == D && c == S - lo - D, "compaction counts");
        // served slot_of
        const std::vector<int> s2 = lfd::demoted_slot_of(slot_of, ly);
        int nres = 0; for (int r = 0; r < E; ++r) { nres += s2[r] >= 0; if (s2[r] >= 0) CHECK(s2[r] == slot_of[r] && !dslots.count(s2[r]), "resident moved"); }
        CHECK(nres == S - D, "residents %d != %d", nres, S - D);
        std::vector<uint8_t> served = is_tail; for (auto& r : ly.recs) served[r.row] = 1;
        for (int r = 0; r < E; ++r) CHECK((s2[r] < 0) == (bool)served[r], "served set != non-resident rows (row %d)", r);
        bool threw = false;
        { lfd::Layer bad = ly; bad.recs[0].slot = (bad.recs[0].slot + 1) % S; try { lfd::demoted_slot_of(slot_of, bad); } catch (...) { threw = true; } }
        CHECK(threw, "a wrong slot must be refused");
        threw = false;
        { lfd::Layer bad = ly; bad.recs[0].row = rows[S]; try { lfd::demoted_slot_of(slot_of, bad); } catch (...) { threw = true; } }
        CHECK(threw, "a tail row must be refused as a demote entry");
        // combine keys: engine rule (v41_lazy.cpp): tail-file row -> S + tail rank; demoted row -> original slot
        const std::vector<int> rank = lf::tail_rank(is_tail);
        std::vector<int> key(E, -1);
        for (int r = 0; r < E; ++r) if (rank[r] >= 0) key[r] = S + rank[r];
        for (auto& r : ly.recs) key[r.row] = r.slot;
        for (int tok = 0; tok < 50; ++tok) {
            std::set<int> ex; while ((int)ex.size() < topk) ex.insert((int)(g() % E));
            std::vector<int> pk(ex.begin(), ex.end()); std::shuffle(pk.begin(), pk.end(), g);
            int inv[16], k_ref[16], k_dm[16], e0[16], p0[16], e1[16], p1[16], idx_ref[16], idx_dm[16];
            // tail-slot key tables as the host fills them (lf_tkey); the GPU's key = lf::slot_key(slot, n_res, table)
            std::vector<int> tk_ref(S + 64, -1), tk_dm(S + 64, -1);
            int t = 0;
            for (int j = 0; j < topk; ++j) {
                const int r = pk[j]; inv[j] = j;
                // reference (SYNC, no demote): resident slot s -> key s; a tail row at some tail slot -> S + rank
                idx_ref[j] = slot_of[r] >= 0 ? slot_of[r] : S + 20 + t;
                if (slot_of[r] < 0) tk_ref[idx_ref[j]] = S + rank[r];
                // demote: residents keep their slot; a served (tail or demoted) row at some other tail slot -> key[r]
                idx_dm[j] = s2[r] >= 0 ? s2[r] : S + 40 + t;
                if (s2[r] < 0) tk_dm[idx_dm[j]] = key[r];
                ++t;
                k_ref[j] = lf::slot_key(idx_ref[j], S, tk_ref.data());
                k_dm[j] = lf::slot_key(idx_dm[j], S, tk_dm.data());
            }
            lf::combine_order(idx_ref, inv, k_ref, topk, e0, p0);
            lf::combine_order(idx_dm, inv, k_dm, topk, e1, p1);
            CHECK(!memcmp(e0, e1, topk * 4) && !memcmp(p0, p1, topk * 4), "demote changed the combine order");
            ++tokens;
        }
        // SYNC over the served set: exact, spill bounded by n_tail + D - k
        const int k = 16, ntail = E - S + D;
        lf::SyncPolicy P(served, k);
        for (int f = 0; f < 200; ++f) {
            const int R = 1 + (int)(g() % 8);
            std::vector<int> rq;
            for (int i = 0; i < R; ++i) { std::set<int> ex; while ((int)ex.size() < topk) ex.insert((int)(g() % E)); rq.insert(rq.end(), ex.begin(), ex.end()); }
            lf::SyncPlan p; P.on_demand(rq.data(), R, topk, p);
            std::set<int> need, got;
            for (int e : rq) if (served[e]) need.insert(e);
            for (auto& x : p.hit) got.insert(x.row);
            for (auto& x : p.fetch) got.insert(x.row);
            for (auto& x : p.spill) { got.insert(x.row); CHECK(x.slot < ntail - k, "spill %d >= n_tail + D - k", x.slot); }
            ++sync_rows; sync_exact += got == need;
        }
    }
    CHECK(sync_exact == sync_rows, "SYNC over the served set must be exact");
    // C2-384 resolve memory: avail 5.72 GiB after load, floor 3 + margin 1.25 + C1 0.5; D = 15 frees 40 x 15 records
    const double rec = 7741440.0 / 1073741824.0, per_k = 40 * rec, A = 5.722286224365234, freed = 40 * D * rec;
    const int k_before = lf::effective_k(A, 3.0, 0.5, 1.25, 0, per_k, 16);
    const int k_async = lf::effective_k(A + freed, 3.0, 0.5, 1.25, 0, per_k, 16);
    const int k_sync = lf::effective_k(A + freed, 3.0, 0.5, 1.25, (72 + D - 16) * rec, per_k, 16);
    CHECK(k_before == 3 && k_async == 16 && k_sync == 16, "resolve memory: k before %d, ASYNC %d, SYNC %d", k_before, k_async, k_sync);
    // pread_aligned: unaligned offsets / lengths and an unaligned EOF against a plain buffered read (temp file)
    char tmpl[] = "/tmp/gate_lf_demote_XXXXXX";
    const int wfd = mkstemp(tmpl);
    long pr_checked = 0;
    if (wfd >= 0) {
        std::vector<uint8_t> data(3 * 1048576 + 1792);
        for (auto& b : data) b = (uint8_t)g();
        CHECK(write(wfd, data.data(), data.size()) == (ssize_t)data.size(), "temp write");
        fsync(wfd); close(wfd);
        int fd = open(tmpl, O_RDONLY | O_DIRECT);
        if (fd < 0) fd = open(tmpl, O_RDONLY);           // tmpfs: no O_DIRECT; the bounce logic is the same
        uint8_t* bounce = nullptr; size_t cap = 0; uint8_t* dst = nullptr;
        CHECK(!posix_memalign((void**)&dst, 4096, 1 << 21), "alloc");
        const size_t offs[] = {0, 256, 1792, 4095, 4096, 1048576 + 512, data.size() - 1048576, data.size() - 4097};
        for (size_t o : offs) for (size_t n : {(size_t)1, (size_t)4096, (size_t)483328, (size_t)1048576}) {
            if (o + n > data.size()) continue;
            CHECK(lfd::pread_aligned(fd, dst, n, (off_t)o, bounce, cap), "pread_aligned off %zu len %zu", o, n);
            CHECK(!memcmp(dst, data.data() + o, n), "pread_aligned bytes off %zu len %zu", o, n);
            ++pr_checked;
        }
        CHECK(!lfd::pread_aligned(fd, dst, 4096, (off_t)(data.size() - 100), bounce, cap), "a read past EOF must fail");
        close(fd); unlink(tmpl); free(bounce); free(dst);
    } else CHECK(false, "mkstemp");
    printf("T5 demote: 200 synthetic layers x D %d: compaction, served slot_of, refusals, %ld tokens same combine order as "
           "no-demote, SYNC exact over the served set (%ld forwards, spill <= n_tail + D - k); resolve memory k %d -> ASYNC %d / "
           "SYNC %d; pread_aligned %ld cases\n", D, tokens, sync_rows, k_before, k_async, k_sync, pr_checked);
}

int main() {
    std::mt19937 g(1214);
    t1_combine(g);
    t2_memory();
    t3_t4_sync(g);
    t5_demote(g);
    printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
