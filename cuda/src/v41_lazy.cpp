// v41_lazy.cpp — C2 lazy-fill runtime, ASYNC and SYNC modes (design: include/v41_lazy.h). CUDA calls happen only in
// init() on the calling (main) thread; the request thread and the I/O threads touch mapped host memory and files only.
#include "v41_lazy.h"
#include "lf_policy.h"
#include "lf_demote.h"
#include "v41_model.h"
#include "v41_config.h"
#include "v41_kernels.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>
#include <cuda_runtime.h>

namespace v41lf {

static constexpr int HDR = 4096;
static constexpr int RING_CAP = 4096;                 // > the largest rows per forward (MAX_CHUNK 2048)
static constexpr int LA_CAP = 64;                     // lookahead ring rows (M <= LF_LA_MAXM per forward)
static constexpr int TOPK = v41::N_ACT;
using clk = std::chrono::steady_clock;

static std::string genv(const char* n) { const char* e = getenv(n); return e && *e ? std::string(e) : std::string(); }

Config Config::from_env() {
    Config c;
    c.on = genv("V41_LF") == "1";
    const std::string mode = genv("V41_LF_MODE");
    if (!mode.empty() && mode != "async" && mode != "sync") throw std::runtime_error("V41_LF_MODE must be async or sync, not '" + mode + "'");
    c.sync = mode == "sync";
    if (!genv("V41_LF_K").empty()) c.k = std::max(0, atoi(genv("V41_LF_K").c_str()));
    if (!genv("V41_LF_RESERVE_GIB").empty()) c.reserve_gib = atof(genv("V41_LF_RESERVE_GIB").c_str());
    if (!genv("V41_LF_MARGIN_GIB").empty()) c.margin_gib = atof(genv("V41_LF_MARGIN_GIB").c_str());
    if (!genv("V41_LF_STRICT").empty()) c.strict = genv("V41_LF_STRICT") != "0";
    if (!genv("V41_LF_SPILL").empty()) c.spill = std::max(0, atoi(genv("V41_LF_SPILL").c_str()));
    if (!genv("V41_LF_LOOKAHEAD").empty()) c.lookahead = std::max(0, atoi(genv("V41_LF_LOOKAHEAD").c_str()));
    c.dir = genv("V41_LF_DIR");
    if (c.dir.empty()) c.dir = std::string(getenv("HOME") ? getenv("HOME") : ".") + "/models/v41-work/c2/tail_nvme";
    if (!genv("V41_LF_IO_THREADS").empty()) c.io_threads = std::max(1, atoi(genv("V41_LF_IO_THREADS").c_str()));
    if (!genv("V41_LF_PIECE_KB").empty()) c.piece = (size_t)std::max(4, atoi(genv("V41_LF_PIECE_KB").c_str())) << 10;
    c.piece = (c.piece + 4095) / 4096 * 4096;
    c.stats_out = genv("V41_LF_STATS");
    c.test = genv("V41_LF_TEST");
    c.test_dir = genv("V41_LF_TEST_DIR");
    return c;
}

static double mem_avail_gib() {
    std::ifstream f("/proc/meminfo"); std::string k; long v; std::string u;
    while (f >> k >> v >> u) if (k == "MemAvailable:") return v / 1048576.0;
    return 0;
}
static inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

// ------------------------------------------------------------------------------------------- I/O pool (Ergo IoPool)
struct Ticket {
    std::atomic<int> left{0};
    std::function<void()> on_done;                    // run by the I/O thread that lands the last piece
};
using TicketP = std::shared_ptr<Ticket>;
struct Job { int fd; off_t off; size_t len; uint8_t* dst; TicketP t; int L, row; };

class IoPool {
public:
    void start(int n) { for (int i = 0; i < n; ++i) th_.emplace_back([this] { run(); }); }
    void stop() { { std::lock_guard<std::mutex> g(mu_); stop_ = true; } cv_.notify_all(); for (auto& t : th_) if (t.joinable()) t.join(); th_.clear(); }
    void submit(std::vector<Job>& js, bool lo) {
        { std::lock_guard<std::mutex> g(mu_); for (auto& j : js) (lo ? qlo_ : qhi_).push_back(std::move(j)); }
        cv_.notify_all();
    }
    void promote(const TicketP& t) {                  // queued low-priority pieces of t move to the demand queue
        std::lock_guard<std::mutex> g(mu_);
        for (auto it = qlo_.begin(); it != qlo_.end();) {
            if (it->t == t) { qhi_.push_front(std::move(*it)); it = qlo_.erase(it); } else ++it;
        }
    }
    void wait(const TicketP& t) {
        if (!t || t->left.load(std::memory_order_acquire) == 0) return;
        std::unique_lock<std::mutex> lk(dmu_);
        dcv_.wait(lk, [&] { return t->left.load(std::memory_order_acquire) == 0; });
    }
    double busy_ms() const { return busy_us_.load() / 1e3; }
    long bytes() const { return bytes_.load(); }
private:
    void run() {
        uint8_t* bounce = nullptr; size_t bcap = 0;    // per reader thread (V41_DEMOTE unaligned reads)
        struct Free { uint8_t*& b; ~Free() { free(b); } } fr{bounce};
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !qhi_.empty() || !qlo_.empty(); });
                if (qhi_.empty() && qlo_.empty()) return;
                std::deque<Job>& q = qhi_.empty() ? qlo_ : qhi_;
                j = std::move(q.front()); q.pop_front();
            }
            const auto t0 = clk::now();
            size_t got = 0;
            if (((uintptr_t)j.dst | (uintptr_t)j.off | j.len) & (lfd::ALIGN - 1)) {
                // V41_DEMOTE in-place record parts: the layer file's offsets are not 4 KiB aligned (O_DIRECT bounce)
                if (!lfd::pread_aligned(j.fd, j.dst, j.len, j.off, bounce, bcap)) {
                    fprintf(stderr, "[lazy] FATAL: L%d row %d unaligned read failed (%s) -- aborting rather than serve a partial expert\n",
                            j.L, j.row, strerror(errno));
                    std::abort();
                }
                got = j.len;
            }
            while (got < j.len) {
                const ssize_t r = pread(j.fd, j.dst + got, j.len - got, j.off + (off_t)got);
                if (r <= 0) {
                    fprintf(stderr, "[lazy] FATAL: L%d row %d read failed (%s) -- aborting rather than serve a partial expert\n",
                            j.L, j.row, r < 0 ? strerror(errno) : "short read");
                    std::abort();
                }
                got += (size_t)r;
            }
            busy_us_ += (long)std::chrono::duration<double, std::micro>(clk::now() - t0).count();
            bytes_ += (long)j.len;
            if (j.t->left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                if (j.t->on_done) j.t->on_done();
                { std::lock_guard<std::mutex> g(dmu_); }
                dcv_.notify_all();
            }
        }
    }
    std::vector<std::thread> th_;
    std::mutex mu_; std::condition_variable cv_; std::deque<Job> qhi_, qlo_; bool stop_ = false;
    std::mutex dmu_; std::condition_variable dcv_;
    std::atomic<long> busy_us_{0}, bytes_{0};
};

// ------------------------------------------------------------------------------------------------------ per layer
struct Layer {
    int L = -1, S = 0, k = 0, nspill = 0;             // S = resident slots; cache slots S..S+k-1; spill S+k..S+k+nspill-1
    int fd = -1;
    size_t part = 0, rec = 0;
    std::vector<int> recidx;                          // gate row -> record in the file, -1 = not a tail-file row
    int fd_dm = -1;                                   // V41_DEMOTE: the layer's safetensors file (O_DIRECT)
    std::vector<std::array<uint64_t, 3>> dm_off;      // gate row -> its w1 / w3 / w2 offsets there ({0,0,0} = not demoted)
    std::vector<int> key_of_row;                      // canonical combine key of a row placed in a tail slot
    uint8_t* slots_host = nullptr; uint8_t* slots_dev = nullptr;
    int* live = nullptr;                              // mapped [E]: ASYNC = the router's slot_of; SYNC = remap's live slot
    int* tkey = nullptr;                              // mapped [S2]: combine key of each tail slot
    int* ring = nullptr; int* head = nullptr;         // mapped
    int* la_ring = nullptr; int* la_head = nullptr;   // mapped (SYNC lookahead: predictions for the NEXT layer)
    volatile uint32_t *ready = nullptr, *done = nullptr, *req = nullptr, *ack = nullptr;
    int cons = 0, la_cons = 0;
    std::unique_ptr<lf::Policy> pol;                  // ASYNC
    std::unique_ptr<lf::SyncPolicy> spol;             // SYNC
    lf::Plan plan;
    std::vector<TicketP> slot_t;                      // last read into each cache slot (in flight until left == 0)
    std::vector<int> spilled;                         // SYNC: rows in spill slots for the current forward
    clk::time_point t_req;
};

struct LazyFill::Impl {
    Config cfg;
    bool sync = false;
    int k = 0, k_req = 0, E = 0, nspill = 0;
    std::vector<std::unique_ptr<Layer>> lay;           // layers with lazy-fill, ascending L
    void* ctrl = nullptr;                              // mapped control block
    uint8_t* spill_host = nullptr;
    IoPool io;
    std::thread req;
    std::atomic<bool> stopping{false};
    // telemetry (request thread only, except lat_ms / commits_io under smu)
    std::mutex smu;
    long forwards = 0, rows = 0, req_tail = 0, hits = 0, fetches = 0, evictions = 0, trimmed = 0, commits_io = 0;
    long distinct = 0, spills = 0, pf_issued = 0;
    std::vector<double> lat_ms;                        // ASYNC: per layer-commit with I/O; SYNC: per demand (req -> ack)
    double stall_ms = 0;
    std::string dm_tag;                                // V41_DEMOTE list tag for the C1 fingerprint

    std::vector<Job> pieces(Layer& ly, int row, uint8_t* dst, const TicketP& t) {
        std::vector<Job> js;
        if (ly.recidx[row] < 0) {                     // V41_DEMOTE: three parts in place in the layer file
            if (ly.fd_dm < 0 || ly.dm_off.empty() || !ly.dm_off[row][0]) { fprintf(stderr, "[lazy] FATAL: L%d row %d has no source\n", ly.L, row); std::abort(); }
            const auto& o = ly.dm_off[row];
            for (int q = 0; q < 3; ++q)
                for (size_t x = 0; x < ly.part; x += cfg.piece)
                    js.push_back({ly.fd_dm, (off_t)(o[q] + x), std::min(cfg.piece, ly.part - x), dst + (size_t)q * ly.part + x, t, ly.L, row});
            t->left += (int)js.size();
            return js;
        }
        const off_t base = (off_t)HDR + (off_t)ly.recidx[row] * (off_t)ly.rec;
        for (size_t o = 0; o < ly.rec; o += cfg.piece) js.push_back({ly.fd, base + (off_t)o, std::min(cfg.piece, ly.rec - o), dst + o, t, ly.L, row});
        t->left += (int)js.size();
        return js;
    }
    uint8_t* slot_ptr(Layer& ly, int slot) { return ly.slots_host + (size_t)slot * ly.rec; }
    uint8_t* spill_ptr(Layer& ly, int j) { return spill_host + (size_t)j * ly.rec; }
    void wait_slot(Layer& ly, int slot) {             // a slot is re-targeted only after its previous read landed
        TicketP& t = ly.slot_t[slot];
        if (t && t->left.load() > 0) { io.promote(t); io.wait(t); }
    }

    // ---------------------------------------------------------------------------------------------------- ASYNC
    void commit(Layer& ly) {
        for (int v : ly.plan.evict) ly.live[v] = -1;
        for (const auto& f : ly.plan.fetch) { ly.live[f.row] = ly.S + f.slot; ly.tkey[ly.S + f.slot] = ly.key_of_row[f.row]; }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *ly.ready = 1;
    }
    bool wait_flag(volatile uint32_t* f, uint32_t& v) {
        int spins = 0;
        while ((v = *f) == 0) {
            if (stopping) return false;
            if (++spins < 256) cpu_relax();
            else { timespec ts{0, 20000}; nanosleep(&ts, nullptr); }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        *f = 0;
        return true;
    }
    int read_ring(Layer& ly, std::vector<int>& rq) {
        const int head = *(volatile int*)ly.head;
        const int n = (head - ly.cons + RING_CAP) % RING_CAP;
        rq.resize((size_t)n * TOPK);
        for (int i = 0; i < n; ++i) {
            const int e = (ly.cons + i) % RING_CAP;
            for (int t = 0; t < TOPK; ++t) rq[(size_t)i * TOPK + t] = ((volatile int*)ly.ring)[(size_t)e * TOPK + t];
        }
        ly.cons = head;
        return n;
    }
    void async_loop() {
        std::vector<int> rq;
        for (;;) {
            for (auto& lp : lay) {
                Layer& ly = *lp;
                uint32_t v;
                if (!wait_flag(ly.done, v)) return;
                const int n = read_ring(ly, rq);
                ly.plan.clear();
                ly.pol->on_forward(rq.data(), n, TOPK, ly.plan);
                rows += ly.plan.rows; req_tail += ly.plan.req_tail; hits += ly.plan.hits; fetches += (long)ly.plan.fetch.size();
                evictions += ly.plan.evictions; trimmed += ly.plan.trimmed;
                if (ly.plan.fetch.empty()) { commit(ly); continue; }
                ly.t_req = clk::now();
                TicketP t = std::make_shared<Ticket>();
                Layer* lyp = &ly;
                t->on_done = [this, lyp] {
                    const double ms = std::chrono::duration<double, std::milli>(clk::now() - lyp->t_req).count();
                    commit(*lyp);
                    std::lock_guard<std::mutex> g(smu); lat_ms.push_back(ms); ++commits_io;
                };
                std::vector<Job> js;
                t->left = 1;                                   // guard: on_done cannot fire before every piece is queued
                for (const auto& f : ly.plan.fetch) {
                    auto p = pieces(ly, f.row, slot_ptr(ly, f.slot), t);
                    js.insert(js.end(), std::make_move_iterator(p.begin()), std::make_move_iterator(p.end()));
                }
                io.submit(js, false);
                if (t->left.fetch_sub(1) == 1) t->on_done();   // (only if every piece already landed)
            }
            ++forwards;
        }
    }

    // ----------------------------------------------------------------------------------------------------- SYNC
    void sync_loop() {
        std::vector<int> rq, la;
        for (;;) {
            for (size_t li = 0; li < lay.size(); ++li) {
                Layer& ly = *lay[li];
                uint32_t r;
                if (!wait_flag(ly.req, r)) return;
                if (r == 1) {
                    const auto t0 = clk::now();
                    const int n = read_ring(ly, rq);
                    lf::SyncPlan p;
                    ly.spol->on_demand(rq.data(), n, TOPK, p);
                    rows += p.rows; req_tail += p.req_tail; distinct += p.distinct; hits += p.hits; fetches += p.fetches;
                    spills += p.spills; evictions += p.evictions;
                    std::vector<TicketP> wl;
                    for (int v : p.evict) ly.live[v] = -1;
                    for (const auto& h : p.hit) { TicketP& t = ly.slot_t[h.slot]; if (t && t->left.load() > 0) { io.promote(t); wl.push_back(t); } }
                    std::vector<Job> js;
                    for (const auto& f : p.fetch) {
                        wait_slot(ly, f.slot);
                        TicketP t = std::make_shared<Ticket>();
                        auto pc = pieces(ly, f.row, slot_ptr(ly, f.slot), t);
                        js.insert(js.end(), std::make_move_iterator(pc.begin()), std::make_move_iterator(pc.end()));
                        ly.slot_t[f.slot] = t; wl.push_back(t);
                    }
                    for (const auto& sp : p.spill) {
                        if (sp.slot >= nspill) { fprintf(stderr, "[lazy] FATAL: L%d spill %d >= %d\n", ly.L, sp.slot, nspill); std::abort(); }
                        TicketP t = std::make_shared<Ticket>();
                        auto pc = pieces(ly, sp.row, spill_ptr(ly, sp.slot), t);
                        js.insert(js.end(), std::make_move_iterator(pc.begin()), std::make_move_iterator(pc.end()));
                        wl.push_back(t);
                    }
                    if (!js.empty()) io.submit(js, false);
                    for (auto& t : wl) io.wait(t);
                    for (const auto& f : p.fetch) { ly.live[f.row] = ly.S + f.slot; ly.tkey[ly.S + f.slot] = ly.key_of_row[f.row]; }
                    for (const auto& sp : p.spill) {
                        const int s = ly.S + ly.k + sp.slot;
                        ly.live[sp.row] = s; ly.tkey[s] = ly.key_of_row[sp.row]; ly.spilled.push_back(sp.row);
                    }
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    *ly.ack = 1;
                    const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
                    stall_ms += ms;
                    if (!wl.empty()) { std::lock_guard<std::mutex> g(smu); lat_ms.push_back(ms); ++commits_io; }
                    // lookahead: the next layer's predicted rows (row-major: row 0's ranked picks first)
                    const int lh = *(volatile int*)ly.la_head;
                    const int ln = (lh - ly.la_cons + LA_CAP) % LA_CAP;
                    la.resize((size_t)ln * TOPK);
                    for (int i = 0; i < ln; ++i) {
                        const int e = (ly.la_cons + i) % LA_CAP;
                        for (int t = 0; t < TOPK; ++t) la[(size_t)i * TOPK + t] = ((volatile int*)ly.la_ring)[(size_t)e * TOPK + t];
                    }
                    ly.la_cons = lh;
                    if (cfg.lookahead > 0 && ln > 0 && li + 1 < lay.size()) {
                        Layer& nx = *lay[li + 1];
                        lf::PrefetchPlan pp;
                        nx.spol->prefetch(la.data(), ln * TOPK, cfg.lookahead, pp);
                        pf_issued += pp.issued;
                        for (int v : pp.evict) nx.live[v] = -1;
                        std::vector<Job> pj;
                        for (const auto& f : pp.fetch) {
                            wait_slot(nx, f.slot);
                            TicketP t = std::make_shared<Ticket>();
                            auto pc = pieces(nx, f.row, slot_ptr(nx, f.slot), t);
                            pj.insert(pj.end(), std::make_move_iterator(pc.begin()), std::make_move_iterator(pc.end()));
                            nx.slot_t[f.slot] = t;
                            // the GPU reads nx.live only after nx's ack, and the host waits this read before that ack
                            nx.live[f.row] = nx.S + f.slot; nx.tkey[nx.S + f.slot] = nx.key_of_row[f.row];
                        }
                        if (!pj.empty()) io.submit(pj, true);
                    }
                }
                uint32_t d;
                if (!wait_flag(ly.done, d)) return;
                for (int row : ly.spilled) ly.live[row] = -1;   // spill slots belong to this forward only
                ly.spilled.clear();
            }
            ++forwards;
        }
    }
};

LazyFill::LazyFill() : p_(new Impl) {}
LazyFill::~LazyFill() { stop(); }
int LazyFill::k() const { return p_->k; }
bool LazyFill::sync() const { return p_->sync; }
std::string LazyFill::key_tag() const {
    if (p_->lay.empty()) return std::string();
    return (p_->sync ? std::string("|lfsync") : "|lf" + std::to_string(p_->k)) + p_->dm_tag;   // + "|dm<list>" (V41_DEMOTE)
}

static void read_full(int fd, void* buf, size_t n, off_t off, const std::string& what) {
    size_t got = 0;
    while (got < n) {
        const ssize_t r = pread(fd, (char*)buf + got, n - got, off + (off_t)got);
        if (r <= 0) throw std::runtime_error("lazy-fill: read " + what + ": " + (r < 0 ? strerror(errno) : "short"));
        got += (size_t)r;
    }
}

int LazyFill::init(v41m::Model& m, const Config& c) {
    Impl& I = *p_;
    I.cfg = c;
    I.sync = c.sync;
    const bool reloc = c.test == "reloc";
    if (!c.test.empty() && !reloc) throw std::runtime_error("V41_LF_TEST: unknown test '" + c.test + "'");
    if (reloc && I.sync) throw std::runtime_error("V41_LF_TEST=reloc is an ASYNC selftest (unset V41_LF_MODE)");
    if (I.sync && !genv("V41_SPEC_BUDGET").empty() && atoi(genv("V41_SPEC_BUDGET").c_str()) > 0)
        throw std::runtime_error("V41_LF_MODE=sync is exact all-384 routing: the lossy S7 V41_SPEC_BUDGET cannot be combined with it");
    std::vector<int> Ls;
    for (int L = 0; L < (int)m.layers.size(); ++L) if (m.loaded[L] && m.layers[L].gate_rows && m.layers[L].rmask.slot_of) Ls.push_back(L);
    if (Ls.empty()) throw std::runtime_error("lazy-fill: no pooled layer with a resident mask (not a U312 D2 build?)");
    if (getenv("V41_ROUTE_TELE")) throw std::runtime_error("lazy-fill uses the router's telemetry ring: unset V41_ROUTE_TELE");
    const size_t part = 2580480, rec = 3 * part;
    const lfd::Plan* dp = m.demote.get();             // V41_DEMOTE (lf_demote.h): resident rows served from the layer files
    if (dp && reloc) throw std::runtime_error("V41_LF_TEST=reloc cannot run with V41_DEMOTE");
    if (dp && part != lfd::PART) throw std::runtime_error("lazy-fill: demote part bytes mismatch");
    I.E = m.layers[Ls[0]].gate_rows;
    int ntail_max = 0, Smax = 0;
    for (int L : Ls) {                                // non-resident rows = gate rows - n_slots (+ the demoted ones)
        const lfd::Layer* dl = dp ? dp->layer(L) : nullptr;
        ntail_max = std::max(ntail_max, I.E - m.layers[L].ex.n_routed + (dl ? (int)dl->recs.size() : 0));
        Smax = std::max(Smax, m.layers[L].ex.n_routed);
    }
    if (dp) for (const auto& kv : dp->layers)
        if (std::find(Ls.begin(), Ls.end(), kv.first) == Ls.end()) throw std::runtime_error("V41_DEMOTE: layer " + std::to_string(kv.first) + " is not a lazy-fill layer");
    I.k_req = reloc ? 4 : c.k;
    // memory clause (lf::effective_k): the slots and the spill are pinned host memory from the same unified pool, and
    // allocations after attach (C1 RAM tier, graphs, workspaces) are charged up front
    const double avail = mem_avail_gib(), per_k = (double)Ls.size() * rec / 1073741824.0;
    auto spill_of = [&](int k) { return I.sync ? (c.spill >= 0 ? c.spill : std::max(0, ntail_max - k)) : 0; };
    auto gib = [&](int recs) { return (double)recs * rec / 1073741824.0; };
    if (reloc) I.k = 4;
    else {
        I.k = -1;
        for (int k = I.k_req; k >= 1 && I.k < 0; --k)
            if (lf::effective_k(avail, c.reserve_gib, c.deferred_gib, c.margin_gib, gib(spill_of(k)), per_k, k) == k) I.k = k;
        if (I.k < 0) I.k = (I.sync && avail - c.reserve_gib - c.deferred_gib - c.margin_gib - gib(spill_of(0)) >= 0) ? 0 : (I.sync ? -1 : 0);
    }
    I.nspill = I.k >= 0 ? spill_of(I.k) : spill_of(0);
    printf("[lazy] C2 lazy-fill (%s): k requested %d, effective %d (MemAvailable %.2f GiB, reserve %.2f, deferred %.2f, margin %.2f, "
           "%.3f GiB per slot over %zu layers, spill %d = %.2f GiB)%s\n",
           I.sync ? "SYNC" : "ASYNC", I.k_req, I.k, avail, c.reserve_gib, c.deferred_gib, c.margin_gib, per_k, Ls.size(), I.nspill,
           gib(I.nspill), reloc ? " [SELFTEST reloc]" : "");
    if (c.strict && !reloc && I.k != I.k_req)
        throw std::runtime_error("lazy-fill: effective k " + std::to_string(I.k) + " < requested " + std::to_string(I.k_req) +
                                 " at the " + std::to_string(c.reserve_gib) + " GiB floor (V41_LF_STRICT=1); lower V41_LF_K or V41_C1_MB, or free memory");
    if (I.sync && I.k < 0) throw std::runtime_error("lazy-fill SYNC: the spill area alone does not fit the memory floor");
    if (I.sync && I.nspill < ntail_max - I.k)
        throw std::runtime_error("lazy-fill SYNC: V41_LF_SPILL " + std::to_string(I.nspill) + " < n_tail - k = " + std::to_string(ntail_max - I.k) +
                                 " (one round must always suffice; exactness)");
    if (!I.sync && I.k == 0) {
        if (dp) throw std::runtime_error("lazy-fill: effective k 0 with V41_DEMOTE: the demoted experts would be masked for good");
        printf("[lazy] effective k 0: lazy-fill NOT attached (the engine is plain U312)\n"); return 0;
    }
    // mapped control block per layer: flags (64 B apart), heads, live [E], ring [RING_CAP x TOPK], la ring, tkey [S2]
    const int S2max = Smax + I.k + I.nspill + 4;
    const size_t per = 512 + (size_t)I.E * 4 + (size_t)RING_CAP * TOPK * 4 + (size_t)LA_CAP * TOPK * 4 + (size_t)S2max * 4;
    const size_t per_al = (per + 255) / 256 * 256;
    if (cudaHostAlloc(&I.ctrl, per_al * Ls.size(), cudaHostAllocMapped) != cudaSuccess) throw std::runtime_error("lazy-fill: control alloc");
    memset(I.ctrl, 0, per_al * Ls.size());
    auto dev = [](void* h) { void* d = nullptr; if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) throw std::runtime_error("lazy-fill: no device pointer"); return d; };
    if (reloc && c.test_dir.empty()) throw std::runtime_error("V41_LF_TEST=reloc needs V41_LF_TEST_DIR");
    // shared device buffers: per-pick keys; lookahead router outputs + scratch; SYNC spill arena (pinned, mapped)
    int* pkey = nullptr;
    if (cudaMalloc(&pkey, (size_t)RING_CAP * TOPK * 4) != cudaSuccess) throw std::runtime_error("lazy-fill: pkey alloc");
    float *la_w = nullptr, *la_scr = nullptr; int* la_idx = nullptr;
    if (I.sync && c.lookahead > 0) {
        if (cudaMalloc(&la_w, (size_t)v41m::LF_LA_MAXM * TOPK * 4) != cudaSuccess || cudaMalloc(&la_idx, (size_t)v41m::LF_LA_MAXM * TOPK * 4) != cudaSuccess ||
            cudaMalloc(&la_scr, v41k::router_scratch_bytes(v41m::LF_LA_MAXM, I.E)) != cudaSuccess)
            throw std::runtime_error("lazy-fill: lookahead alloc");
    }
    uint8_t* spill_dev = nullptr;
    if (I.nspill > 0) {
        const size_t sb = (size_t)I.nspill * rec;
        if (posix_memalign((void**)&I.spill_host, 4096, sb)) throw std::runtime_error("lazy-fill: spill alloc");
        memset(I.spill_host, 0, sb);
        if (cudaHostRegister(I.spill_host, sb, cudaHostRegisterMapped) != cudaSuccess) throw std::runtime_error("lazy-fill: cudaHostRegister of the spill failed");
        spill_dev = (uint8_t*)dev(I.spill_host);
    }
    for (size_t li = 0; li < Ls.size(); ++li) {
        const int L = Ls[li];
        v41m::LayerW& w = m.layers[L];
        auto ly = std::make_unique<Layer>();
        ly->L = L; ly->S = w.ex.n_routed; ly->k = I.k; ly->nspill = I.nspill; ly->part = part; ly->rec = rec;
        char* b = (char*)I.ctrl + li * per_al;
        ly->ready = (volatile uint32_t*)b; ly->done = (volatile uint32_t*)(b + 64); ly->head = (int*)(b + 128);
        ly->req = (volatile uint32_t*)(b + 192); ly->ack = (volatile uint32_t*)(b + 256); ly->la_head = (int*)(b + 320);
        ly->live = (int*)(b + 512); ly->ring = (int*)(b + 512 + (size_t)I.E * 4);
        ly->la_ring = ly->ring + (size_t)RING_CAP * TOPK;
        ly->tkey = ly->la_ring + (size_t)LA_CAP * TOPK;
        // the resident map: a synchronous copy, then a device sync (cuda-d2d-memcpy-stream-race: nothing queued on another
        // stream may still be writing it)
        if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(ly->live, w.rmask.slot_of, (size_t)I.E * 4, cudaMemcpyDefault) != cudaSuccess)
            throw std::runtime_error("lazy-fill: slot_of copy");
        for (int r = 0; r < RING_CAP * TOPK; ++r) ly->ring[r] = -1;
        for (int r = 0; r < LA_CAP * TOPK; ++r) ly->la_ring[r] = -1;
        for (int s = 0; s < S2max; ++s) ly->tkey[s] = s;
        // tail file (or, for the selftest, one written from the build's own bytes)
        char fn[64]; snprintf(fn, sizeof fn, "/L%02d.v41tail", L);
        std::vector<int> rows;
        std::string path = (reloc ? c.test_dir : c.dir) + fn;
        if (reloc) {
            for (int s = ly->S - 3; s < ly->S; ++s)
                for (int r = 0; r < I.E; ++r) if (ly->live[r] == s) rows.push_back(r);
            if (rows.size() != 3) throw std::runtime_error("lazy-fill reloc: slots n-3..n-1 not all mapped");
            std::vector<uint8_t> buf(HDR + 3 * rec, 0);
            memcpy(buf.data(), "V41TAIL1", 8);
            const uint32_t hv[4] = {1, (uint32_t)L, 3, (uint32_t)part}; memcpy(buf.data() + 8, hv, 16);
            const uint64_t rv = rec; memcpy(buf.data() + 24, &rv, 8);
            memcpy(buf.data() + 32, "D2_IQ1_M", 8);
            for (int i = 0; i < 3; ++i) {
                memcpy(buf.data() + 112 + 4 * i, &rows[i], 4);
                const uint8_t* p[3]; v41m::slot_ptrs(w, ly->S - 3 + i, p);
                for (int j = 0; j < 3; ++j)
                    if (cudaMemcpy(buf.data() + HDR + i * rec + j * part, p[j], part, cudaMemcpyDefault) != cudaSuccess)
                        throw std::runtime_error("lazy-fill reloc: build bytes copy");
            }
            FILE* f = fopen(path.c_str(), "wb");
            if (!f || fwrite(buf.data(), 1, buf.size(), f) != buf.size()) throw std::runtime_error("lazy-fill reloc: cannot write " + path);
            fflush(f); fsync(fileno(f)); fclose(f);
        }
        ly->fd = open(path.c_str(), O_RDONLY | O_DIRECT);
        if (ly->fd < 0) throw std::runtime_error("lazy-fill: cannot open " + path + " (O_DIRECT): " + strerror(errno));
        void* hb = nullptr;
        if (posix_memalign(&hb, 4096, HDR)) throw std::runtime_error("lazy-fill: header alloc");
        read_full(ly->fd, hb, HDR, 0, path);
        const uint8_t* h = (const uint8_t*)hb;
        uint32_t hv[4]; uint64_t rv; memcpy(hv, h + 8, 16); memcpy(&rv, h + 24, 8);
        const bool okh = !memcmp(h, "V41TAIL1", 8) && hv[0] == 1 && (int)hv[1] == L && hv[3] == part && rv == rec &&
                         !strncmp((const char*)h + 32, "D2_IQ1_M", 16);
        const int n = (int)hv[2];
        if (!okh || n < 0 || 112 + 4 * (size_t)n > HDR) { free(hb); throw std::runtime_error("lazy-fill: " + path + ": bad header (magic/layer/record size/qtype)"); }
        std::vector<int> ids(n); memcpy(ids.data(), h + 112, 4 * (size_t)n);
        free(hb);
        struct stat sb; fstat(ly->fd, &sb);
        if ((size_t)sb.st_size != HDR + (size_t)n * rec) throw std::runtime_error("lazy-fill: " + path + ": size mismatch");
        ly->recidx.assign(I.E, -1);
        std::vector<uint8_t> is_tail(I.E, 0);
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= I.E || is_tail[ids[i]]) throw std::runtime_error("lazy-fill: " + path + ": bad ids");
            is_tail[ids[i]] = 1; ly->recidx[ids[i]] = i;
        }
        // V41_DEMOTE: this layer's demoted residents join the lazily served set, read in place from the layer file
        std::vector<uint8_t> served = is_tail;          // tail-file rows + demoted rows (what the policies manage)
        const lfd::Layer* dl = dp ? dp->layer(L) : nullptr;
        if (dl) {
            ly->dm_off.assign(I.E, {0, 0, 0});
            for (const auto& r : dl->recs) {
                if (is_tail[r.row] || served[r.row]) throw std::runtime_error("lazy-fill: demoted row " + std::to_string(r.row) + " is already a tail row");
                served[r.row] = 1; ly->dm_off[r.row] = {r.off[0], r.off[1], r.off[2]};
            }
            ly->fd_dm = open(dl->file.c_str(), O_RDONLY | O_DIRECT);
            if (ly->fd_dm < 0) throw std::runtime_error("lazy-fill: cannot open " + dl->file + " (O_DIRECT): " + strerror(errno));
        }
        if (!reloc) {                                   // the served rows must be exactly the non-resident rows
            for (int r = 0; r < I.E; ++r)
                if ((ly->live[r] < 0) != (bool)served[r])
                    throw std::runtime_error("lazy-fill: " + path + ": tail ids (+ demoted) != the build's non-resident gate rows (keep-set mismatch)");
        }
        // canonical combine keys: a tail row -> S + its tail rank; a reloc row -> its original slot (= lazy-off order);
        // a demoted row -> its original resident slot (< S), so SYNC + demote sums in the order of SYNC without it
        ly->key_of_row.assign(I.E, -1);
        {
            const std::vector<int> rank = lf::tail_rank(is_tail);
            for (int r = 0; r < I.E; ++r) if (rank[r] >= 0) ly->key_of_row[r] = ly->S + rank[r];
            if (reloc) for (int i = 0; i < 3; ++i) ly->key_of_row[rows[i]] = ly->S - 3 + i;
            if (dl) for (const auto& r : dl->recs) ly->key_of_row[r.row] = r.slot;
        }
        // cache slots: pinned + mapped host arena (Engram's pattern)
        if (I.k > 0) {
            const size_t sbytes = (size_t)I.k * rec;
            if (posix_memalign((void**)&ly->slots_host, 4096, sbytes)) throw std::runtime_error("lazy-fill: slot alloc");
            memset(ly->slots_host, 0, sbytes);
            if (cudaHostRegister(ly->slots_host, sbytes, cudaHostRegisterMapped) != cudaSuccess)
                throw std::runtime_error("lazy-fill: cudaHostRegister of the slots failed");
            ly->slots_dev = (uint8_t*)dev(ly->slots_host);
        }
        ly->slot_t.assign(std::max(I.k, 1), nullptr);
        if (reloc) {
            ly->pol.reset(new lf::RelocPolicy(rows, I.E));
            for (int i = 0; i < 3; ++i) {                    // phase A preloaded: row i in slot i
                read_full(ly->fd, ly->slots_host + (size_t)i * rec, rec, HDR + (off_t)i * rec, path);
                ly->live[rows[i]] = ly->S + i; ly->tkey[ly->S + i] = ly->key_of_row[rows[i]];
            }
        } else if (I.sync) ly->spol.reset(new lf::SyncPolicy(served, I.k));
        else ly->pol.reset(new lf::LruPolicy(served, I.k));
        // attach: extended tables, keys, ring + head, flags
        const int S = ly->S;
        v41m::lazy_extend_layer2(w, I.k, ly->slots_dev, I.nspill, spill_dev, part);
        w.lf_pkey = pkey; w.lf_tkey = (const int*)dev(ly->tkey); w.lf_nres = S;
        w.rmask.ring = (int*)dev(ly->ring); w.rmask.head = (int*)dev(ly->head); w.rmask.cap = RING_CAP; w.rmask.ring_masked = 0;
        *ly->ready = 1; *ly->done = 0; *ly->head = 0; *ly->req = 0; *ly->ack = 0; *ly->la_head = 0;
        w.lf_done = (uint32_t*)dev((void*)ly->done);
        if (I.sync) {
            // the router selects over every row (nothing masked): resident rows map to their slot, tail rows to a
            // placeholder 0 that k_lf_remap overwrites from the live map after the host's ack
            std::vector<int> sel(I.E);
            for (int r = 0; r < I.E; ++r) sel[r] = ly->live[r] >= 0 ? ly->live[r] : 0;
            int* d_sel = nullptr;
            if (cudaMalloc(&d_sel, (size_t)I.E * 4) != cudaSuccess || cudaMemcpy(d_sel, sel.data(), (size_t)I.E * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                throw std::runtime_error("lazy-fill: select map");
            w.rmask.slot_of = d_sel;
            w.lf_sync = true; w.lf_ready = nullptr;
            w.lf_req = (uint32_t*)dev((void*)ly->req); w.lf_ack = (uint32_t*)dev((void*)ly->ack); w.lf_live = (const int*)dev(ly->live);
            if (c.lookahead > 0) {
                w.lf_la_w = la_w; w.lf_la_idx = la_idx; w.lf_la_scr = la_scr;
                w.lf_la_mask = v41k::RouteMask{}; w.lf_la_mask.ring = (int*)dev(ly->la_ring); w.lf_la_mask.head = (int*)dev(ly->la_head);
                w.lf_la_mask.cap = LA_CAP; w.lf_la_mask.ring_masked = 0;
            }
        } else {
            w.rmask.slot_of = (const int*)dev(ly->live);
            w.lf_ready = (uint32_t*)dev((void*)ly->ready);
        }
        I.lay.push_back(std::move(ly));
    }
    if (I.sync && c.lookahead > 0)                      // layer li predicts layer li + 1 (the last layer predicts nothing)
        for (size_t li = 0; li + 1 < Ls.size(); ++li) m.layers[Ls[li]].lf_next = &m.layers[Ls[li + 1]];
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("lazy-fill: device sync after attach");
    std::atomic_thread_fence(std::memory_order_seq_cst);
    I.io.start(c.io_threads);
    I.req = std::thread([&I] { if (I.sync) I.sync_loop(); else I.async_loop(); });
    printf("[lazy] attached (%s) to %zu layers: %d cache slots each (%.2f GiB) + %d shared spill (%.2f GiB), policy %s, lookahead %d, "
           "%d I/O threads, %zu KiB reads, files %s\n",
           I.sync ? "SYNC" : "ASYNC", I.lay.size(), I.k, (double)I.lay.size() * I.k * rec / 1073741824.0, I.nspill, gib(I.nspill),
           I.sync ? "sync-lru" : I.lay[0]->pol->name(), I.sync ? c.lookahead : 0, c.io_threads, c.piece >> 10,
           reloc ? c.test_dir.c_str() : c.dir.c_str());
    if (dp) {
        I.dm_tag = dp->tag();
        printf("[lazy] V41_DEMOTE: %d demoted residents over %zu layers served in place from the layer files (n_tail max %d, list %s)\n",
               dp->total(), dp->layers.size(), ntail_max, dp->list_sha256.substr(0, 12).c_str());
    }
    return I.k;
}

void LazyFill::stop() {
    Impl& I = *p_;
    if (I.lay.empty() || I.stopping) return;
    I.stopping = true;
    if (I.req.joinable()) I.req.join();
    I.io.stop();
    std::vector<double> l = I.lat_ms; std::sort(l.begin(), l.end());
    auto pct = [&](double q) { return l.empty() ? 0.0 : l[std::min(l.size() - 1, (size_t)(q * l.size()))]; };
    const double rec_mb = 3.0 * 2580480 / 1e6;
    const double tok = I.rows ? (double)I.rows / I.lay.size() : 0;   // rows seen per layer = rows run
    const long reads = I.fetches + I.spills;
    long pf_used = 0; for (auto& ly : I.lay) if (ly->spol) pf_used += ly->spol->prefetch_used;
    fprintf(stderr, "[lazy] summary (%s): k %d, spill %d, forwards %ld, rows/layer %.0f, tail requests %ld, served %.4f, fetches %ld + spills %ld "
                    "(%.3f/row, %.1f MB/row), evictions %ld, trimmed %ld, prefetch %ld issued / %ld used; latency ms p50 %.2f p95 %.2f p99 %.2f "
                    "max %.2f; SYNC stall %.1f ms total (%.3f ms/row); I/O %.2f GB, %.2f GB/s while busy\n",
            I.sync ? "SYNC" : "ASYNC", I.k, I.nspill, I.forwards, tok, I.req_tail, I.req_tail ? (double)I.hits / I.req_tail : 0.0, I.fetches,
            I.spills, tok ? reads / tok : 0.0, tok ? reads * rec_mb / tok : 0.0, I.evictions, I.trimmed, I.pf_issued, pf_used, pct(0.5),
            pct(0.95), pct(0.99), l.empty() ? 0.0 : l.back(), I.stall_ms, tok ? I.stall_ms / tok : 0.0, I.io.bytes() / 1e9,
            I.io.busy_ms() > 0 ? I.io.bytes() / 1e9 / (I.io.busy_ms() / 1e3 / I.cfg.io_threads) : 0.0);   // bytes / (thread-busy time / threads)
    if (!I.cfg.stats_out.empty()) {
        if (FILE* f = fopen(I.cfg.stats_out.c_str(), "a")) {   // one JSON line per process
            fprintf(f, "{\"mode\": \"%s\", \"k\": %d, \"k_req\": %d, \"spill\": %d, \"lookahead\": %d, \"layers\": %zu, \"policy\": \"%s\", "
                       "\"forwards\": %ld, \"rows_per_layer\": %.0f, \"req_tail\": %ld, \"distinct\": %ld, \"hits\": %ld, \"served\": %.6f, "
                       "\"fetches\": %ld, \"spills\": %ld, \"fetches_per_row\": %.5f, \"mb_per_row\": %.3f, \"evictions\": %ld, \"trimmed\": %ld, "
                       "\"prefetch_issued\": %ld, \"prefetch_used\": %ld, \"io_commits\": %ld, \"stall_ms_total\": %.3f, \"stall_ms_per_row\": %.4f, "
                       "\"io_gb\": %.4f, \"lat_ms\": {\"p50\": %.3f, \"p95\": %.3f, \"p99\": %.3f, \"max\": %.3f}}\n",
                    I.sync ? "sync" : "async", I.k, I.k_req, I.nspill, I.sync ? I.cfg.lookahead : 0, I.lay.size(),
                    I.sync ? "sync-lru" : I.lay[0]->pol->name(), I.forwards, tok, I.req_tail, I.distinct, I.hits,
                    I.req_tail ? (double)I.hits / I.req_tail : 0.0, I.fetches, I.spills, tok ? reads / tok : 0.0, tok ? reads * rec_mb / tok : 0.0,
                    I.evictions, I.trimmed, I.pf_issued, pf_used, I.commits_io, I.stall_ms, tok ? I.stall_ms / tok : 0.0, I.io.bytes() / 1e9,
                    pct(0.5), pct(0.95), pct(0.99), l.empty() ? 0.0 : l.back());
            fclose(f);
        }
    }
    for (auto& ly : I.lay) { if (ly->fd >= 0) close(ly->fd); if (ly->fd_dm >= 0) close(ly->fd_dm); }
    // slots / control stay mapped until exit: graphs captured over them may still be alive in the engine
}

} // namespace v41lf
