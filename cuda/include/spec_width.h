// spec_width.h — the speculative-width policies of v41_engine.cu (S5 AdaptK, S8 Sfx, S9 ConfStop), moved out of
// Engine::Impl unchanged so that a CPU gate (tests/gate_det_widths.cpp) can drive them, plus C5-DET's logical cost
// model (DetCost).
//
// C5-DET (2026-12-17). Every policy here picks a round's verify width from expected tokens / ms, where ms is an EMA
// of MEASURED wall time. With lazy-fill OFF or SYNC that only changes speed: every width is exact. With ASYNC
// lazy-fill it changes the OUTPUT: the residency a forward routes with is a function of the requests of the earlier
// forwards of its layer (lf_policy.h, a strict logical clock), and a verify of M rows (a) routes rows 1..M-1 with the
// residency of row 0's forward and (b) requests their tail experts, so the forward SHAPES are part of the function.
// Wall-clock widths therefore made two identical ASYNC runs diverge (C5 r15 3/6, r16 5/6: ConfStop flips K' 1 <-> 3,
// and a spec run's residency carries into the next prompt's AR run and prefill, e.g. long0 at token 0).
// DetCost replaces every measured ms fed to these policies with a logical cost that depends only on the round's
// shape: verify(M) = t1 * (1 + slope * (M - 1)), a DSpark round = td + verify(K' + 1), a plain step = verify(1).
// The acceptance EMAs are functions of the token history already, so every width (and the whole ASYNC output) is
// then a pure function of the token history. On by default exactly when ASYNC lazy-fill is attached; OFF and SYNC
// keep measured timing (their code path and speed are unchanged).
//   V41_DET_WIDTHS=1|0   force on / off (0 with ASYNC = the old wall-clock widths: C5 fails, diagnostic only)
//   V41_DET_COST=t1,slope,td   the model (ms); default 43,0.3,12 = the Thor ASYNC k16 c5 runs (AR 42-48 ms/token,
//                        a K'=3 DSpark round 83-94 ms) and the policies' own priors (tv slope 0.3, Td 12)
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace v41w {

struct DetCost {
    bool on = false;
    double t1 = 43.0, slope = 0.3, td = 12.0;
    double verify(int M) const { return t1 * (1.0 + slope * (M - 1)); }      // a verify / step of M rows
    double dspark(int K) const { return td + verify(K + 1); }                 // drafter run + verify of K drafts
    // the ms a policy sees: logical when on, else the measured wall
    double ms(double logical, double measured) const { return on ? logical : measured; }
    // async_lf: ASYNC lazy-fill attached. Returns false (and leaves *err set) on a malformed V41_DET_COST.
    static DetCost from_env(bool async_lf, std::string* err = nullptr) {
        DetCost c;
        const char* f = getenv("V41_DET_WIDTHS");
        c.on = f && *f ? *f == '1' : async_lf;
        if (const char* e = getenv("V41_DET_COST"); e && *e) {
            double a, b, d;
            if (sscanf(e, "%lf,%lf,%lf", &a, &b, &d) == 3 && a > 0 && b >= 0 && d >= 0) { c.t1 = a; c.slope = b; c.td = d; }
            else if (err) *err = std::string("V41_DET_COST must be t1,slope,td (ms), got '") + e + "'";
        }
        return c;
    }
};

// S5 adaptive K (V41_SPEC_ADAPT=1): see Engine::Impl::adapt
struct AdaptK {
    static constexpr int MK = 8;
    double T[MK + 1] = {}, pa[MK + 1] = {};
    int cnt[MK + 1] = {};                       // rounds timed per K; the first is dropped (graph capture)
    int round = 0;
    void reset_accept() { for (int i = 0; i <= MK; ++i) pa[i] = 0.65; round = 0; }
    int pick(int kmax) {
        kmax = std::min(kmax, MK);
        for (int k = 0; k <= kmax; ++k) if (cnt[k] < 2) return k;           // time every K (after its capture)
        int best = 0; double bv = -1, e = 1, prod = 1;
        for (int k = 0; k <= kmax; ++k) {
            if (k > 0) { prod *= pa[k]; e += prod; }
            const double v = e / T[k];
            if (v > bv) { bv = v; best = k; }
        }
        if (++round % 8 == 0) best = kmax;
        return best;
    }
    void update(int k, int a, double ms) {
        if (cnt[k]++ > 0) T[k] = T[k] > 0 ? 0.9 * T[k] + 0.1 * ms : ms;
        for (int i = 1; i <= std::min(a + 1, k); ++i) pa[i] = 0.8 * pa[i] + 0.2 * (i <= a ? 1.0 : 0.0);
    }
};

// S8 suffix drafts: see Engine::Impl::sfx
struct Sfx {
    static constexpr int G = 3;
    std::unordered_map<uint64_t, std::vector<int>> m;     // 3-gram (21 bits a token) -> its end positions
    int n = 0;
    static uint64_t key(const int* t) { return (uint64_t)t[0] << 42 | (uint64_t)t[1] << 21 | (uint64_t)t[2]; }
    void clear() { m.clear(); n = 0; }
    void sync(const std::vector<int>& c) {
        for (; n < (int)c.size(); ++n) if (n >= G - 1) m[key(&c[n - G + 1])].push_back(n);
    }
    // longest earlier match of c's suffix; *from = the continuation's first index (< c.size())
    int find(const std::vector<int>& c, int* from) const {
        const int N = (int)c.size();
        if (N < G + 1) return 0;
        const auto it = m.find(key(&c[N - G]));
        if (it == m.end()) return 0;
        int best = 0, seen = 0;
        for (auto e = it->second.rbegin(); e != it->second.rend() && seen < 64; ++e) {
            if (*e >= N - 1) continue;
            ++seen;
            int L = G;
            while (L < 256 && *e - L >= 0 && c[*e - L] == c[N - 1 - L]) ++L;
            if (L > best) { best = L; *from = *e + 1; }
        }
        return best;
    }
    // arbitration state
    double q[4] = {0.5, 0.65, 0.8, 0.9};                  // P(next draft accepted | previous were), by match length 3 / 4-7 / 8-15 / 16+
    double Tv[33] = {};                                    // verify-only round wall by rows (ms), EMA
    double Tb = 0, Eb = 0;                                 // the alternative round: wall (ms), tokens
    static int bucket(int L) { return L >= 16 ? 3 : L >= 8 ? 2 : L >= 4 ? 1 : 0; }
    double tv(int M) const { return Tv[M] > 0 ? Tv[M] : (Tv[1] > 0 ? Tv[1] : 40.0) * (1.0 + 0.3 * (M - 1)); }
    // drafts to take from a match of length L with `avail` continuation tokens; 0 = do the alternative
    int pick(int L, int avail, int kmax) const {
        // V41_SFX_FORCE=1 (debug): every match proposes all it can, no timing -- reproducible verify widths
        static const bool force = [] { const char* e = getenv("V41_SFX_FORCE"); return e && *e == '1'; }();
        if (force) return std::min(avail, kmax);
        const double qq = q[bucket(L)];
        const double base = Tb > 0 ? Eb / Tb : 0.0;
        int best = 0; double bv = base, e = 1, pw = 1;
        for (int k = 1; k <= std::min(avail, kmax); ++k) {
            pw *= qq; e += pw;
            const double v = e / tv(k + 1);
            if (v > bv * 1.02) { bv = v; best = k; }
        }
        return best;
    }
    void upd_sfx(int L, int K, int a, double ms) {
        double& t = Tv[K + 1]; t = t > 0 ? 0.8 * t + 0.2 * ms : ms;
        double& qq = q[bucket(L)];
        for (int i = 1; i <= std::min(a + 1, K); ++i) qq = 0.85 * qq + 0.15 * (i <= a ? 1.0 : 0.0);
    }
    void upd_base(int M, int toks, double ms) {
        Tb = Tb > 0 ? 0.9 * Tb + 0.1 * ms : ms; Eb = Eb > 0 ? 0.9 * Eb + 0.1 * toks : toks;
        if (M == 1) { double& t = Tv[1]; t = t > 0 ? 0.9 * t + 0.1 * ms : ms; }
    }
};

// S9 confidence stop (V41_SPEC_CONF): see Engine::Impl::verify
struct ConfStop {
    double q[10], Tv[9] = {}, Td = 0;
    ConfStop() { for (int b = 0; b < 10; ++b) q[b] = 0.05 + 0.1 * b; }
    static int bucket(float c) { return std::min(9, std::max(0, (int)(c * 10.f))); }
    double tv(int M) const { return Tv[M] > 0 ? Tv[M] : (Tv[1] > 0 ? Tv[1] : 40.0) * (1.0 + 0.3 * (M - 1)); }
    int pick(const float* c, int K) const {
        int best = K; double bv = -1, e = 1, pr = 1;
        for (int k = 0; k <= K; ++k) {
            if (k > 0) { pr *= q[bucket(c[k - 1])]; e += pr; }
            const double v = e / ((Td > 0 ? Td : 12.0) + tv(k + 1));
            if (v > bv) { bv = v; best = k; }
        }
        return best;
    }
    void update(const float* c, int K, int a, double td, double tvm) {
        Td = Td > 0 ? 0.9 * Td + 0.1 * td : td;
        double& t = Tv[K + 1]; t = t > 0 ? 0.8 * t + 0.2 * tvm : tvm;
        for (int i = 1; i <= std::min(a + 1, K); ++i) { double& v = q[bucket(c[i - 1])]; v = 0.9 * v + 0.1 * (i <= a ? 1.0 : 0.0); }
    }
};

} // namespace v41w
