// gate_det_widths.cpp — CPU gate for C5-DET (include/spec_width.h). No CUDA.
//   g++ -O2 -std=c++17 -Wall -I include tests/gate_det_widths.cpp -o build/gate_det_widths && build/gate_det_widths
// 1. DetCost::from_env: on by default exactly under ASYNC lazy-fill, V41_DET_WIDTHS overrides, V41_DET_COST parses.
// 2. A toy ASYNC engine: lf::LruPolicy residency (the real policy) + the real ConfStop / Sfx / AdaptK width policies.
//    The toy "model" emits tokens and acceptances that depend on the residency each row routed with (like ASYNC).
//    Two runs with different wall-clock jitter: with DetCost on, the token stream, the width sequence and the policy
//    counters are identical; with it off (the pre-fix engine) they diverge -- the C5 failure mechanism.
#include "spec_width.h"
#include "lf_policy.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { printf("FAIL: %s\n", msg); ++fails; } else printf("ok: %s\n", msg); } while (0)

static uint64_t mix(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33; return x; }

struct Trace { std::vector<int> toks, widths; long hits = 0, fetches = 0; };

// One "generation" of n tokens over NL layers. Each forward of M rows: per layer, every row requests 6 gate rows
// (hash of its token + layer); a requested tail row that is not resident is masked (its contribution changes the
// row's output hash), exactly the ASYNC semantics: the residency was decided by the earlier forwards' requests.
static Trace run(bool det_on, uint64_t jitter_seed, int n_tok, int mode /*0 = ConfStop DSpark, 1 = Sfx AR*/) {
    const int NL = 4, E = 64, K = 3;
    std::vector<uint8_t> tail(E, 0); for (int e = 40; e < E; ++e) tail[e] = 1;
    std::vector<lf::LruPolicy> pol; for (int l = 0; l < NL; ++l) pol.emplace_back(tail, 4);
    v41w::ConfStop cs; v41w::Sfx sfx; v41w::AdaptK ad; ad.reset_accept();
    v41w::DetCost det; det.on = det_on;
    std::mt19937_64 jit(jitter_seed);
    std::uniform_real_distribution<double> J(0.85, 1.25);   // wall time = model * jitter (I/O, other tenants)
    Trace tr;
    std::vector<int> ctx = {1, 2, 3, 1, 2, 3, 4};
    int tok = 5;
    // forward: rows' tokens -> per-row output tokens (residency-dependent), then the policy plans the next residency
    auto forward = [&](const std::vector<int>& rows) {
        std::vector<int> out(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) out[i] = (int)(mix((uint64_t)rows[i] * 131 + i) % 7);
        for (int l = 0; l < NL; ++l) {
            std::vector<int> req(rows.size() * 6);
            for (size_t i = 0; i < rows.size(); ++i)
                for (int j = 0; j < 6; ++j) {
                    const int e = (int)(mix((uint64_t)rows[i] * 1000003 + l * 977 + j) % E);
                    req[i * 6 + j] = e;
                    const bool present = !tail[e] || pol[l].slot_of(e) >= 0;
                    if (!present) out[i] = (out[i] * 3 + e) % 7;   // masked expert: the row's output changes
                }
            lf::Plan p; pol[l].on_forward(req.data(), (int)rows.size(), 6, p);
            tr.hits += p.hits; tr.fetches += (long)p.fetch.size();
        }
        return out;
    };
    for (int n = 0; n < n_tok; ++n) {
        if (mode == 0) {
            float conf[K];
            for (int i = 0; i < K; ++i) conf[i] = (float)((mix((uint64_t)tok * 7 + i) % 100) / 100.0);
            const int k = cs.pick(conf, K);
            std::vector<int> rows = {tok};
            for (int i = 1; i <= k; ++i) rows.push_back((tok + i) % 7);           // drafts
            const auto out = forward(rows);
            int a = 0; while (a < k && out[a] == rows[a + 1]) ++a;
            const double model = det.dspark(k);
            cs.update(conf, k, a, det.ms(det.td, det.td * J(jit)), det.ms(det.verify(k + 1), det.verify(k + 1) * J(jit)));
            ad.update(k, a, det.ms(model, model * J(jit)));
            tr.widths.push_back(k);
            for (int i = 0; i <= a; ++i) { tr.toks.push_back(out[i]); ctx.push_back(out[i]); }
            tok = out[a];
        } else {
            sfx.clear(); sfx.sync(ctx);
            if (sfx.Tb == 0) { sfx.Tb = 40.0; sfx.Eb = 1.0; }
            int from = 0; const int L = sfx.find(ctx, &from);
            int sk = 0;
            if (L > 0) sk = sfx.pick(L, (int)ctx.size() - from, 7);
            std::vector<int> rows = {tok};
            for (int i = 0; i < sk; ++i) rows.push_back(ctx[from + i]);
            const auto out = forward(rows);
            int a = 0; while (a < sk && out[a] == rows[a + 1]) ++a;
            const double model = det.verify(sk + 1);
            if (sk > 0) sfx.upd_sfx(L, sk, a, det.ms(model, model * J(jit)));
            else sfx.upd_base(1, 1, det.ms(model, model * J(jit)));
            tr.widths.push_back(sk);
            for (int i = 0; i <= a; ++i) { tr.toks.push_back(out[i]); ctx.push_back(out[i]); }
            tok = out[a];
        }
    }
    return tr;
}

static bool same(const Trace& a, const Trace& b) { return a.toks == b.toks && a.widths == b.widths && a.hits == b.hits && a.fetches == b.fetches; }

int main() {
    // 1. environment
    unsetenv("V41_DET_WIDTHS"); unsetenv("V41_DET_COST");
    CHECK(v41w::DetCost::from_env(true).on, "default: on under ASYNC lazy-fill");
    CHECK(!v41w::DetCost::from_env(false).on, "default: off without ASYNC (OFF / SYNC keep measured widths)");
    setenv("V41_DET_WIDTHS", "0", 1); CHECK(!v41w::DetCost::from_env(true).on, "V41_DET_WIDTHS=0 forces off");
    setenv("V41_DET_WIDTHS", "1", 1); CHECK(v41w::DetCost::from_env(false).on, "V41_DET_WIDTHS=1 forces on");
    unsetenv("V41_DET_WIDTHS");
    setenv("V41_DET_COST", "50,0.2,10", 1);
    { std::string err; auto c = v41w::DetCost::from_env(true, &err); CHECK(err.empty() && c.t1 == 50 && c.slope == 0.2 && c.td == 10, "V41_DET_COST parses"); }
    setenv("V41_DET_COST", "fast", 1);
    { std::string err; v41w::DetCost::from_env(true, &err); CHECK(!err.empty(), "malformed V41_DET_COST is an error"); }
    unsetenv("V41_DET_COST");
    { v41w::DetCost c; CHECK(c.verify(1) == 43.0 && c.dspark(3) == 12.0 + 43.0 * 1.9, "default model 43 ms/step, 0.3/row, 12 ms draft"); }

    // 2. toy ASYNC engine: determinism with the logical clock, divergence without it
    for (int mode = 0; mode < 2; ++mode) {
        const char* nm = mode == 0 ? "DSpark+ConfStop" : "AR+Sfx";
        int det_same = 0, wall_diff = 0;
        for (uint64_t s = 1; s <= 20; ++s) {
            det_same += same(run(true, s, 300, mode), run(true, s + 1000, 300, mode));
            wall_diff += !same(run(false, s, 300, mode), run(false, s + 1000, 300, mode));
        }
        char b[160];
        snprintf(b, sizeof b, "%s: DetCost on, 20 jitter pairs -> %d/20 identical (tokens, widths, residency counters)", nm, det_same);
        CHECK(det_same == 20, b);
        snprintf(b, sizeof b, "%s: wall-clock widths (pre-fix), 20 jitter pairs -> %d/20 diverge (mechanism reproduced)", nm, wall_diff);
        CHECK(wall_diff > 0, b);
    }
    // the logical model still adapts widths to acceptance (not a fixed K)
    {
        const Trace t = run(true, 7, 300, 0);
        int w[4] = {0, 0, 0, 0}; for (int k : t.widths) ++w[k];
        char b[128]; snprintf(b, sizeof b, "ConfStop under DetCost still varies K' with confidence (K' 0..3 rounds: %d %d %d %d)", w[0], w[1], w[2], w[3]);
        CHECK((w[0] + w[1] + w[2]) > 0 && w[3] > 0, b);
    }
    printf(fails ? "gate_det_widths: FAIL (%d)\n" : "gate_det_widths: PASS\n", fails);
    return fails ? 1 : 0;
}
