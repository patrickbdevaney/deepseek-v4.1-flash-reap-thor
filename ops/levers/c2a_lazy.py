#!/usr/bin/env python3
"""Wave C2a: lazy-fill KL screen (a REPORTED lever screen, not a release gate). REGISTERED in docs/SPRINT_LOG.md before data.

QUESTION  If the 72 pruned experts per layer live on a cold tier and are pulled on demand into a small per-layer LRU
          of k slots, with a fetch latency of d tokens, how much of Gate 0's U312 -> U384 kl32 gap does that close?
POLICY    per layer L, per row (cache cold at the start of every row), tokens in order:
            1. experts whose fetch was requested at token t - d arrive now: inserted as most-recently-used, LRU
               eviction while the cache holds > k experts;
            2. requested = the router's top-6 over ALL 384 experts with the arm's own hidden state (teacher gate,
               noaux_tc: score + bias SELECTS); for each requested tail (pruned) expert: in the cache -> hit (moved to
               MRU); else, if not already in flight -> one fetch, usable from token t + d (d = 0: inserted at once);
            3. allowed = U312 keep-set + the cache contents; the token's top-6 is taken over the allowed set exactly as
               U312r masks (bias -inf on the disallowed experts), weights = the UNBIASED scores of the selected
               experts renormalised by the reference Gate (norm_topk_prob, route_scale). Cache hits refresh recency
               only on a request (a cached tail expert picked as a substitute does not refresh it).
          k = 0 reproduces U312r's routing bit for bit; k = 72, d = 0 reproduces U384r's (selftest).
POOL      (P384L, amendment 12-08, research_notes/Thor model scaling frontier/retro_sim/full_lru_lazy.py "(b*)"): ONE
          per-layer LRU of C = 312 slots over all 384 experts (same memory as U312), seeded at row start with the U312
          keep-set (ascending id order = LRU order, as the sim), every requested expert present is a hit (refreshed),
          a requested expert absent (a tail expert, or a kept one that was evicted) is excluded from the token's top-6
          and queued once (FIFO); fills are delivered at token boundaries once t >= t_request + d and a fill credit is
          available (credit += q per token, capped at depth; each fill costs 1). Fetches are counted at delivery.
          DEVIATION from the sim, forced by the layer-major replay: the sim has ONE global queue and credit shared by
          all 40 layers (q = 2.5 fetches/token, depth max(q,1)*4 = 10); layer L's deliveries there depend on requests
          from layers > L at earlier tokens, which a layer-streamed replay has not computed yet. Here every layer has
          its own bucket: rate q/40 = 0.0625 per token, depth 10. Long-run total fill rate <= 2.5/token is kept; bursts
          can be larger (per-layer depth) or later (per-layer FIFO) than in the global queue. The per-token total of
          deliveries over the 40 layers is saved and reported (mean / p90 / p99 / max) so the real rate is visible.
          q = 0 reproduces U312r bit for bit; C = 384, unlimited q, d = 0 reproduces U384r (selftest); with one layer
          the pool equals the sim's loop exactly (selftest).
HARNESS   Gate 0's replay unchanged (ops/levers/gate0.py imported, never edited): same streams, rows, replay prep, KU312
          pools + tail384 (Seagate) at D2 IQ1_M, GPTQ NVFP4 overlay, tilelang, token chunk 8192, skip_routed. The arms are
          the U384r arm (all 384 experts in the table) with the lazy policy installed as an instance forward on the
          layer's Gate (replay.configure is wrapped); the row's tokens reach the gate in order (chunks ascending), and
          every row asserts the gate saw each token exactly once.
CACHE40   (P384L-C154, amendment 12-08b, owner request "register the 40% cache arm in c2a"): the P384L pool with
          C = 154 slots per layer (40% of 384 experts; the fraction of Ergo's experts Thor's RAM could hold), seeded at row
          start with the layer's 154 hottest experts by s03 routing frequency (ops/levers/c2a_seed_c154.json, sha pinned;
          static mass 0.653 mean), d 1, the same per-layer fill bucket (2.5/token total, depth 10). Kept (U312) experts can
          be absent here, so misses substitute the next-best cached expert exactly like P384L. REPORTED ONLY: not a GO arm.
          It measures what cache-aware routing over a 40% resident set costs in kl32 (closure can be < 0 = worse than U312r).
CACHE16   (P384L-C62, amendment 12-08c, owner request "add the 16% kimi arm to c2a"): same as CACHE40 with C = 62 slots
          per layer (16% of 384; the fraction of Kimi K3.1 Pro's experts Thor's RAM could hold at ~1.75 bpw), seeded with
          the layer's 62 hottest experts by s03 frequency (ops/levers/c2a_seed_c62.json, sha pinned; static mass 0.376
          mean / 0.309 min). REPORTED ONLY: not a GO arm; a weak proxy for Kimi (896 experts, top-16).
ARMS      U312L-k8, U312L-k16 (d = 1), P384L (C 312, d 1, q 2.5 total), P384L-C154 and P384L-C62 (reported only). Pilot adds U312L-k0 on its one row as the validity control (must reproduce Gate 0's
          U312r on the same row). References U312r / U384r = Gate 0's own per-row metrics in $W/gate0/run (not recomputed).
METRICS   kl32 per token (replay.unit_head formulas via gate0.head); per (arm, layer, row) the cache counters: tokens,
          req_tail (requested tail experts), hits, served (requested tail experts allowed for that token), fetches,
          evictions. Fetched MB/token uses the tail record bytes (w1 + w3 + w2 of one expert, read from the tail header).
HEADLINE  gap closure = (kl U312r - kl U312L-k) / (kl U312r - kl U384r), token-weighted ratio of sums pooled over every
          Gate 0 row, row-cluster bootstrap (10,000 draws, seed 1207; rows resampled jointly for numerator and
          denominator). GO for wave C2 engine work iff max(closure(k16), closure(P384L)) >= 0.5 with that arm's CI
          lower bound > 0 (amendment 12-08); the winning design is named (higher closure among the qualifying arms).
          NVMe: fetched MB/token reported, plus NVMe ms/token at the MEASURED 1.9 GB/s (SN5000S sequential).
SKIP      if Gate 0's registered decision says build_wave_c = false: log SKIP, exit 0, no GPU work.

  gatecheck    CPU: exit 0 GO / 10 SKIP / 1 STOP (Gate 0 report, decision, per-row metrics present)
  pilot        GPU: cov_d row 0, arms k0/k8/k16 -> timing + estimate + P0 -> $W/c2a/pilot.json
  run          GPU: every Gate 0 stream, k8 + k16, layer-major in disk-bounded groups (resumable)
  all          GPU: gatecheck -> pilot (cached) -> STOP if P0 fails or estimate > CAP_H (C2A_OVER_CAP_OK=1) -> run
  report       CPU: $W/c2a/report.json + docs/levers/C2A_RESULT.md
  plan         CPU: streams, tokens, groups
  selftest     CPU only (forces CUDA_VISIBLE_DEVICES=""): cache simulation, routing equivalences, closure statistics
  unit ...     internal (one subprocess per (stream, unit))
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "ops" / "levers"))
from ops.lib import env  # noqa: E402
import gate0 as G0  # noqa: E402  (imported, never edited)

W = env.WORK
OUT = W / "c2a"
RUNS = OUT / "run"
PILOT_ROOT = OUT / "pilot"
N_LAYERS, N_EXP, TOPK = G0.N_LAYERS, 384, 6
P_Q, P_C = 2.5, 312                                          # P384L: total fills/token (Engram-safe 0.5 GB/s), slots
ARMS = {"U312L-k8": {"k": 8, "d": 1}, "U312L-k16": {"k": 16, "d": 1},
        "P384L": {"pool": True, "C": P_C, "d": 1, "q_total": P_Q, "q_layer": P_Q / N_LAYERS,
                  "depth": max(P_Q, 1.0) * 4},
        "P384L-C154": {"pool": True, "C": 154, "d": 1, "q_total": P_Q, "q_layer": P_Q / N_LAYERS,
                       "depth": max(P_Q, 1.0) * 4, "seed_file": "c2a_seed_c154.json",
                       "seed_sha256": "2df83f76e5f6f11e8b14db33cf1db1de684fc71fd117d7b41078a494ec3511b0"},
        "P384L-C62": {"pool": True, "C": 62, "d": 1, "q_total": P_Q, "q_layer": P_Q / N_LAYERS,
                      "depth": max(P_Q, 1.0) * 4, "seed_file": "c2a_seed_c62.json",
                      "seed_sha256": "2de315f245328b657ba19c8f1860c35234736f9835d15aeeed5d78d432b3e647"}}
CONTROL = {"U312L-k0": {"k": 0, "d": 1}}                     # pilot-only validity control
GO_ARMS = ("U312L-k16", "P384L")                             # amendment 12-08: either design can carry the GO
NVME_GBPS = 1.9                                              # measured SN5000S sequential (do not assume 5-6 GB/s)
# ---- registered constants (SPRINT_LOG C2a registration + 12-08 amendment) ----
SEED, DRAWS = G0.SEED, G0.DRAWS                              # 1207, 10,000
GO_MIN = 0.5                                                 # max closure(k16, P384L) >= 0.5 and its CI lo > 0
CAP_H = 14.0                                                 # full run only if the pilot estimate <= this (8 for 3 arms;
                                                             # 12-08b 11 for 4; 12-08c ~13.3 pro rata for 5 -> 14)
PILOT_TOL = G0.PILOT_TOL                                     # k0 vs Gate 0 U312r on the pilot row (0.001)
REC_BYTES_FALLBACK = 3 * 2_580_480                           # D2 IQ1_M w1+w3+w2 of one expert (tail384 header)
SKIP_RC = 10


def log(m):
    env.log(m, "c2a")


# ============================================================================ lazy-fill caches (pure python)
KEYS = ("tokens", "req_tail", "hits", "served", "fetches", "evictions", "enqueued", "miss_kept")


class LazyCache:
    """U312 pinned + k LRU slots for tail experts. Per-(arm, layer) state for one row at a time. step() consumes the
    requested top-k ids of the next n tokens (in token order; may be called once per token chunk) and returns the
    [n, E] allowed mask. Fetches are counted when issued (unlimited fill bandwidth); ft = fetches per token."""

    KEYS = KEYS

    def __init__(self, resident: np.ndarray, k: int, d: int):
        self.resident = np.asarray(resident, bool)
        self.k, self.d = int(k), int(d)
        if self.k < 0 or self.d < 0:
            raise ValueError("k, d must be >= 0")
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.lru: OrderedDict = OrderedDict()
        self.pending: dict[int, list[int]] = {}
        self.inflight: set[int] = set()
        self.st = {k: 0 for k in self.KEYS}
        self.ft: list[int] = []

    def _insert(self, e: int) -> None:
        self.lru[e] = None
        self.lru.move_to_end(e)
        while len(self.lru) > self.k:
            self.lru.popitem(last=False)
            self.st["evictions"] += 1

    def step(self, req: np.ndarray) -> np.ndarray:
        req = np.asarray(req)
        n = req.shape[0]
        allowed = np.broadcast_to(self.resident, (n, self.resident.size)).copy()
        tail = ~self.resident[req]
        st = self.st
        for i in range(n):
            t = self.t
            nf = 0
            arr = self.pending.pop(t, None)
            if arr:
                for e in arr:
                    self.inflight.discard(e)
                    self._insert(e)
            rq = req[i][tail[i]].tolist() if tail[i].any() else ()
            for e in rq:
                st["req_tail"] += 1
                if e in self.lru:
                    st["hits"] += 1
                    self.lru.move_to_end(e)
                elif e not in self.inflight:
                    st["fetches"] += 1
                    st["enqueued"] += 1
                    nf += 1
                    if self.d == 0:
                        self._insert(e)
                    else:
                        self.pending.setdefault(t + self.d, []).append(e)
                        self.inflight.add(e)
            if self.lru:
                allowed[i, list(self.lru)] = True
                st["served"] += sum(1 for e in rq if e in self.lru)
            self.ft.append(nf)
            self.t += 1
        st["tokens"] += n
        return allowed


class PoolCache:
    """P384L: one LRU of C slots over all experts, seeded with the resident set, lazy FIFO fills at token boundaries
    (eligible from t_request + d) limited by a token-bucket credit (rate q per token, depth). q=None: unlimited.
    Fetches counted at delivery (as retro_sim/full_lru_lazy.py); ft = deliveries per token."""

    KEYS = KEYS

    def __init__(self, resident: np.ndarray, C: int, d: int, q: float | None, depth: float | None = None,
                 seed_ids: list | None = None):
        self.resident = np.asarray(resident, bool)
        if seed_ids is None:
            self.seed = [int(e) for e in np.nonzero(self.resident)[0]]
        else:                          # hottest-first list -> LRU order coldest first, so the hottest is MRU
            if len(seed_ids) != int(C) or len(set(seed_ids)) != len(seed_ids):
                raise ValueError("seed_ids must be C unique experts")
            self.seed = [int(e) for e in reversed(list(seed_ids))]
        self.C, self.d = int(C), int(d)
        self.q = None if q is None else float(q)
        self.depth = (max(self.q, 1.0) * 4 if depth is None else float(depth)) if self.q is not None else None
        if self.C < 1 or self.d < 0 or (self.q is not None and self.q < 0):
            raise ValueError("C >= 1, d >= 0, q >= 0")
        self.reset()

    def reset(self) -> None:
        from collections import deque
        self.t = 0
        self.lru = OrderedDict((e, None) for e in self.seed)
        self.cur = np.zeros(self.resident.size, bool)
        self.cur[self.seed] = True
        while len(self.lru) > self.C:
            e, _ = self.lru.popitem(last=False)
            self.cur[e] = False
        self.queue = deque()
        self.inq: set[int] = set()
        self.credit = 0.0
        self.st = {k: 0 for k in self.KEYS}
        self.ft: list[int] = []

    def _deliver(self, t: int) -> int:
        nf = 0
        while self.queue and self.queue[0][1] + self.d <= t and (self.q is None or self.credit >= 1.0):
            e, _ = self.queue.popleft()
            self.inq.discard(e)
            self.lru[e] = None
            self.lru.move_to_end(e)
            self.cur[e] = True
            while len(self.lru) > self.C:
                x, _ = self.lru.popitem(last=False)
                self.cur[x] = False
                self.st["evictions"] += 1
            if self.q is not None:
                self.credit -= 1.0
            self.st["fetches"] += 1
            nf += 1
        return nf

    def step(self, req: np.ndarray) -> np.ndarray:
        req = np.asarray(req)
        n = req.shape[0]
        allowed = np.empty((n, self.resident.size), bool)
        res, st, lru = self.resident, self.st, self.lru
        for i in range(n):
            t = self.t
            if self.q is not None:
                self.credit = min(self.credit + self.q, self.depth)
            nf = self._deliver(t)
            rq = req[i].tolist()
            for e in rq:
                tl = not res[e]
                if tl:
                    st["req_tail"] += 1
                if e in lru:
                    lru.move_to_end(e)
                    if tl:
                        st["hits"] += 1
                else:
                    if not tl:
                        st["miss_kept"] += 1
                    if e not in self.inq:
                        self.queue.append((e, t))
                        self.inq.add(e)
                        st["enqueued"] += 1
            if self.d == 0:
                nf += self._deliver(t)
            allowed[i] = self.cur
            st["served"] += sum(1 for e in rq if not res[e] and self.cur[e])
            self.ft.append(nf)
            self.t += 1
        st["tokens"] += n
        return allowed


_SEEDS: dict = {}


def load_seed(spec: dict) -> dict:
    """the arm's sha-pinned per-layer seed lists (hottest first)"""
    import hashlib
    f = spec["seed_file"]
    if f not in _SEEDS:
        z = json.load(open(Path(__file__).with_name(f)))
        canon = json.dumps(z["seed"], sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(canon).hexdigest() != spec["seed_sha256"] or z["sha256"] != spec["seed_sha256"]:
            raise SystemExit(f"c2a: seed file {f} sha != registered {spec['seed_sha256']}")
        _SEEDS[f] = z["seed"]
    return _SEEDS[f]


def make_cache(spec: dict, resident: np.ndarray, L: int | None = None):
    if spec.get("pool"):
        seed = None
        if spec.get("seed_file"):
            if L is None:
                raise ValueError("seeded pool needs the layer")
            seed = load_seed(spec)[str(L)]
        return PoolCache(resident, spec["C"], spec["d"], spec["q_layer"], spec["depth"], seed)
    return LazyCache(resident, spec["k"], spec["d"])


# ============================================================================ routing (torch; the reference Gate formula)
def gate_scores(g, x, lin):
    """Gate.forward's scores, line for line (model.py Gate.forward)"""
    import torch.nn.functional as F
    scores = lin(x.float(), g.weight.float()) / g.gate_temp
    if g.score_func == "softmax":
        scores = scores.softmax(dim=-1)
    elif g.score_func == "sigmoid":
        scores = scores.sigmoid()
    else:
        scores = F.softplus(scores).sqrt()
    return scores


def gate_bias(g, image_mask):
    import torch
    bias = g.bias
    if image_mask is not None and g.bias_vl is not None:
        bias = torch.where(image_mask.unsqueeze(-1), g.bias_vl, bias)
    return bias


def gate_select(g, scores, bias):
    """bias [E] or [n, E]: selection on scores + bias, weights from the unbiased scores (model.py Gate.forward)"""
    indices = (scores + bias).topk(g.topk, dim=-1)[1]
    weights = scores.gather(1, indices)
    if g.norm_topk_prob and g.topk > 1:
        weights /= weights.sum(dim=-1, keepdim=True) + 1e-20
    weights *= g.route_scale
    return weights, indices


def lazy_route(g, x, image_mask, cache, lin):
    """(weights, indices) under the lazy policy. g.bias must be the unmasked teacher bias (the arm keeps all 384)."""
    import torch
    scores = gate_scores(g, x, lin)
    bias = gate_bias(g, image_mask)
    req = (scores + bias).topk(g.topk, dim=-1)[1]
    allowed = torch.from_numpy(cache.step(req.cpu().numpy())).to(scores.device)
    add = torch.zeros(allowed.shape, dtype=torch.float32, device=scores.device)
    add[~allowed] = float("-inf")
    return gate_select(g, scores, bias + add)


_SELF_CHECKED = {"done": False}


def _lazy_forward(self, x, image_mask=None):
    """instance forward installed on a layer's Gate; falls back to the class forward when no lazy arm is configured"""
    import torch
    cache = getattr(self, "_c2a", None)
    ref = type(self).forward
    if cache is None:
        return ref(self, x, image_mask)
    lin = sys.modules[type(self).__module__].linear
    if not _SELF_CHECKED["done"]:      # once per process: the copied formula == the reference Gate on this input
        w0, i0 = ref(self, x, image_mask)
        w1, i1 = gate_select(self, gate_scores(self, x, lin), gate_bias(self, image_mask))
        if not (torch.equal(i0, i1) and torch.equal(w0, w1)):
            raise SystemExit("c2a: copied gate formula != reference Gate.forward (unmasked); refusing to run")
        _SELF_CHECKED["done"] = True
    return lazy_route(self, x, image_mask, cache, lin)


# ============================================================================ arms + replay hooks (GPU side)
_RES: dict = {}


def resident() -> tuple[dict, str]:
    if "keep" not in _RES:
        from ops.lib import keepset
        _RES["keep"], _RES["fp"] = keepset.load(G0.BUILD / "keepset.json")
    return _RES["keep"], _RES["fp"]


def resident_mask(L: int) -> np.ndarray:
    keep, _ = resident()
    m = np.zeros(N_EXP, bool)
    m[np.asarray(keep[str(L)], int)] = True
    if m.sum() != 312:
        raise SystemExit(f"L{L}: resident set has {m.sum()} experts, expected 312")
    return m


def arms(names: list[str]) -> list[dict]:
    base = G0.arms()[1]                    # U384r: keep all 384, KU312 pools + tail, overlay (G0 verifies the shas)
    if base["name"] != G0.ARM384:
        raise SystemExit("gate0.arms()[1] is not U384r")
    _, fp = resident()
    spec = {**ARMS, **CONTROL}
    return [dict(base, name=n, lazy={**spec[n], "resident_sha256": fp}) for n in names]


def stats_path(root: Path, arm: str, L: int, r: int) -> Path:
    return Path(root) / arm / "lazy" / f"L{L:02d}" / f"r{r:05d}.json"


def fet_path(root: Path, arm: str, L: int, r: int) -> Path:
    return Path(root) / arm / "lazy" / f"L{L:02d}" / f"r{r:05d}.fet.npy"


def install() -> None:
    """gate0.install() (KU312 + tail tables, timing) + the lazy policy: arm_layer_for attaches a LazyCache, configure
    installs the instance forward and points it at the arm's cache, forward_row resets it per row and saves counters"""
    import types
    from ops.lib import replay
    G0.install()
    alf, cfg, fr = replay.arm_layer_for, replay.configure, replay.forward_row
    _, fp = resident()

    def arm_layer_for(M, args, run, arm, L, observer=None):
        al = alf(M, args, run, arm, L, observer)
        lz = arm.get("lazy")
        al.c2a = None
        if lz:
            if lz["resident_sha256"] != fp:
                raise SystemExit(f"{arm['name']}: resident keep-set sha != KU312's")
            if len(al.keep_ids) != N_EXP:
                raise SystemExit(f"{arm['name']} L{L}: lazy arm needs all 384 experts in its table")
            al.c2a = make_cache(lz, resident_mask(L), L)
            al.c2a_spec = dict(lz)
        return al

    def configure(blk, al):
        cfg(blk, al)
        g = blk.ffn.gate
        if not getattr(g, "_c2a_installed", False):
            g.forward = types.MethodType(_lazy_forward, g)
            g._c2a_installed = True
        g._c2a = getattr(al, "c2a", None)
        g._c2a_spec = getattr(al, "c2a_spec", None)

    def forward_row(M, blk, run, arm, L, r, token_chunk, *a, **kw):
        g = blk.ffn.gate
        c = getattr(g, "_c2a", None)
        if c is not None:
            c.reset()
        out = fr(M, blk, run, arm, L, r, token_chunk, *a, **kw)
        if c is not None:
            n = run.loc[r].stop - run.loc[r].start
            if c.st["tokens"] != n:
                raise SystemExit(f"{arm} L{L} r{r}: gate saw {c.st['tokens']} tokens != row length {n}")
            p = stats_path(run.root, arm, L, r)
            p.parent.mkdir(parents=True, exist_ok=True)
            ft = np.asarray(c.ft, np.uint16)
            if ft.size != n:
                raise SystemExit(f"{arm} L{L} r{r}: per-token fetch record {ft.size} != {n}")
            tmp = p.with_suffix(".tmp.npy")
            np.save(tmp, ft)
            os.replace(tmp, fet_path(run.root, arm, L, r))
            env.atomic_json(p, {**c.st, **g._c2a_spec})
        return out

    replay.arm_layer_for, replay.configure, replay.forward_row = arm_layer_for, configure, forward_row


def open_run(root: Path, rows: list[int], names: list[str]):
    from ops.lib import replay
    tag = os.environ["V41_S1"]
    man = json.load(open(W / "s1" / f"corpus_{tag}" / "manifest.json"))
    return replay.prepare(root, rows, arms(names), man.get("spec_hash") or man["tokens_sha256"])


def cmd_unit(a):
    from ops.lib import replay
    import torch
    install()
    run = open_run(Path(a.root), [int(x) for x in a.rows.split(",")], a.arms.split(","))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if a.what == "embed":
        replay.unit_embed(run, G0.KERNELS)
    elif a.what == "layer":
        replay.unit_layer(run, a.layer, G0.KERNELS, G0.CHUNK, None, skip_routed=True)
    else:
        G0.head(run)
    rec = {"tag": os.environ["V41_S1"], "unit": a.what, "L": a.layer, "wall_in_s": time.time() - t0, **G0.TIMING,
           **G0.mem_rec(), "ts": env.now()}
    with open(Path(a.root) / "timing.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def sub(tag: str, root: Path, rows: list[int], names: list[str], *argv) -> float:
    e = dict(os.environ, V41_SRC=str(G0.SRC), V41_S1=tag)
    t0 = time.time()
    rc = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "unit", *argv, "--root", str(root),
                         "--rows", ",".join(map(str, rows)), "--arms", ",".join(names)], env=e).returncode
    if rc:
        raise SystemExit(f"unit {tag} {argv} failed rc={rc} (resumable: rerun)")
    return time.time() - t0


def drive(group: list[dict], root_of, names: list[str]) -> None:
    """gate0.drive with this lever's arms: embeds, then layer-major over the group, then heads, then drop the streams
    (metrics + lazy counters kept)"""
    for s in group:
        root = root_of(s)
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "_embed" / "DONE").exists():
            sub(s["tag"], root, s["rows"], names, "embed")
            (root / "_embed" / "DONE").write_text(env.now())
    for L in range(N_LAYERS):
        for s in group:
            root = root_of(s)
            if (root / "HEAD_DONE").exists() or all((root / "ledger.json").exists() and
                                                   json.load(open(root / "ledger.json")).get(f"{a}/L{L}", {}).get("done")
                                                   for a in names):
                continue
            dt = sub(s["tag"], root, s["rows"], names, "layer", "--layer", str(L))
            log(f"{s['tag']} L{L} unit wall {dt:.1f}s ({s['T']} tok x {len(names)} arms)")
            if L == 0:
                for f in ("h.npy", "pre_mix.npy"):
                    (root / "_embed" / f).unlink(missing_ok=True)
    for s in group:
        root = root_of(s)
        if not (root / "HEAD_DONE").exists():
            dt = sub(s["tag"], root, s["rows"], names, "head")
            log(f"{s['tag']} head {dt:.0f}s")
            (root / "HEAD_DONE").write_text(env.now())
        for arm in names:
            G0._drop(root, arm)


# ============================================================================ preconditions
def g0_metrics_missing() -> list[str]:
    miss = []
    for s in G0.streams():
        for arm in (G0.ARM312, G0.ARM384):
            for r in s["rows"]:
                p = G0.RUNS / s["tag"] / arm / "metrics" / f"r{r:05d}.npz"
                if not p.exists():
                    miss.append(str(p))
    return miss


def gatecheck() -> tuple[str, str]:
    """('go' | 'skip' | 'stop', reason) from Gate 0's own registered outputs"""
    p = G0.OUT / "report.json"
    if not (G0.OUT / "RUN_DONE").exists() or not p.exists():
        return "stop", f"Gate 0 outputs missing ({G0.OUT}/RUN_DONE or report.json): Gate 0 has not finished"
    rep = json.load(open(p))
    d = rep.get("decision")
    if not isinstance(d, dict) or "build_wave_c" not in d:
        return "stop", f"Gate 0 report has no registered decision (decision={d})"
    if not d["build_wave_c"]:
        return "skip", f"Gate 0 decision build_wave_c=false (scope {d.get('scope')}): no U384 headroom to close"
    miss = g0_metrics_missing()
    if miss:
        return "stop", f"Gate 0 per-row metrics missing: {len(miss)} files, e.g. {miss[0]}"
    return "go", f"Gate 0 build_wave_c=true (scope {d.get('scope')}, comparable {rep.get('comparable')})"


def preflight() -> list[dict]:
    v, why = gatecheck()
    if v != "go":
        raise SystemExit(f"STOP: gatecheck {v}: {why}")
    return G0.preflight()


def stream_gib(T: int, n_arms: int = len(ARMS)) -> float:
    """gate0.stream_gib is for 2 arms; scale to this lever's arm count"""
    return G0.stream_gib(T) * n_arms / 2


def groups(sts: list[dict], budget_gib: float) -> list[list[dict]]:
    """gate0.groups with this lever's per-stream size (3 arms)"""
    out, cur, g = [], [], 0.0
    for s in sts:
        need = stream_gib(s["T"])
        if need > budget_gib:
            raise SystemExit(f"stream {s['tag']} needs {need:.1f} GiB > disk budget {budget_gib:.1f} GiB")
        if cur and g + need > budget_gib:
            out.append(cur); cur, g = [], 0.0
        cur.append(s); g += need
    if cur:
        out.append(cur)
    return out


def budget() -> float:
    b = float(os.environ.get("C2A_STREAM_BUDGET_GIB", "40"))
    return min(b, G0.nvme_free_gib() - G0.NVME_FLOOR_GIB - 3.0)


# ============================================================================ GPU commands
def lazy_counts(root: Path, arm: str, rows: list[int]) -> dict:
    """sum of the per-(layer, row) counters; tokens counted once per row (layer 0); per-layer fetches"""
    tot = {k: 0 for k in KEYS}
    tok, per_layer, missing, per_tok = 0, np.zeros(N_LAYERS), 0, []
    for r in rows:
        acc = None
        for L in range(N_LAYERS):
            p = stats_path(root, arm, L, r)
            if not p.exists():
                missing += 1
                continue
            s = json.load(open(p))
            for k in KEYS:
                tot[k] += int(s.get(k, 0))
            per_layer[L] += s["fetches"]
            if L == 0:
                tok += int(s["tokens"])
            f = fet_path(root, arm, L, r)
            if f.exists():
                a = np.load(f).astype(np.int64)
                acc = a if acc is None else acc + a
        if acc is not None:
            per_tok.append(acc)
    return {"sum": tot, "row_tokens": tok, "fetches_per_layer": per_layer.tolist(), "missing_files": missing,
            "per_token": np.concatenate(per_tok) if per_tok else np.zeros(0, np.int64)}


def rec_bytes() -> tuple[int, str]:
    try:
        from ops.lib import st_io
        rd = st_io.Reader(G0.TAIL / "L00.safetensors")
        b = 0
        for p in ("w1", "w3", "w2"):
            e = rd.h[f"tail.{p}"]
            b += (e["data_offsets"][1] - e["data_offsets"][0]) // int(e["shape"][0])
        return int(b), "tail384 L00 header"
    except Exception as ex:  # Seagate absent at report time
        return REC_BYTES_FALLBACK, f"fallback constant ({type(ex).__name__})"


def lazy_summary(c: dict, rb: int) -> dict:
    s, T = c["sum"], max(c["row_tokens"], 1)
    return {"tokens": c["row_tokens"], "fetches_per_token": s["fetches"] / T,
            "fetched_MB_per_token": s["fetches"] * rb / T / 1e6, "req_tail_per_token": s["req_tail"] / T,
            "reads_to_pruned_frac": s["req_tail"] / (T * N_LAYERS * TOPK),
            "served_frac": s["served"] / max(s["req_tail"], 1), "hit_frac": s["hits"] / max(s["req_tail"], 1),
            "evictions_per_token": s["evictions"] / T, "missing_counter_files": c["missing_files"],
            "miss_kept_per_token": s.get("miss_kept", 0) / T,
            "nvme_ms_per_token_at_measured_1p9GBps": s["fetches"] * rb / T / (NVME_GBPS * 1e9) * 1e3,
            "fetch_per_token_total": ({q: float(np.percentile(c["per_token"], v)) for q, v in
                                       (("p50", 50), ("p90", 90), ("p99", 99))} | {"max": int(c["per_token"].max())}
                                      if c["per_token"].size else None),
            "fetches_per_layer_per_token": [x / T for x in c["fetches_per_layer"]]}


def cmd_pilot(a) -> dict:
    sts = preflight()
    names = list(CONTROL) + list(ARMS)
    s = {"tag": "cov_d", "rows": [0], "T": G0.stream_tokens("cov_d", [0])}
    if G0.nvme_free_gib() - stream_gib(s["T"], len(names)) < G0.NVME_FLOOR_GIB:
        raise SystemExit(f"STOP: NVMe {G0.nvme_free_gib():.0f} GiB free, pilot needs {stream_gib(s['T'], len(names)):.1f}")
    t0 = time.time()
    drive([s], lambda _: PILOT_ROOT / "cov_d", names)
    wall = time.time() - t0
    recs = [json.loads(l) for l in open(PILOT_ROOT / "cov_d" / "timing.jsonl")]
    lay = [r for r in recs if r["unit"] == "layer"]
    fixed = float(np.mean([r["wall_in_s"] - sum(r["fwd"].values()) for r in lay]))
    rate = {arm: float(np.sum([r["fwd"].get(arm, 0) for r in lay]) / max(np.sum([r["tok"].get(arm, 0) for r in lay]), 1))
            for arm in names}
    emb = next(r["wall_in_s"] for r in recs if r["unit"] == "embed")
    hd = next(r["wall_in_s"] for r in recs if r["unit"] == "head")
    per_unit_overhead = (wall - emb - hd - sum(r["wall_in_s"] for r in lay)) / max(len(lay) + 2, 1)
    est = 0.0
    for st in sts:     # full run: the 3 ARMS (the control's per-layer fixed cost stays in `fixed`: conservative)
        est += N_LAYERS * (fixed + per_unit_overhead + st["T"] * sum(rate[n] for n in ARMS))
        est += emb * st["T"] / s["T"] + hd * st["T"] / s["T"] + 2 * per_unit_overhead
    # P0: k0 must reproduce Gate 0's U312r on this row (same harness; Gate 0 full-run metrics, else its pilot)
    ref = G0.RUNS / "cov_d" / G0.ARM312 / "metrics" / "r00000.npz"
    if not ref.exists():
        ref = G0.PILOT_ROOT / "cov_d" / G0.ARM312 / "metrics" / "r00000.npz"
    if not ref.exists():
        raise SystemExit("STOP: no Gate 0 U312r metrics for cov_d r0 (full run or pilot)")
    t = np.load(PILOT_ROOT / "cov_d" / "U312L-k0" / "metrics" / "r00000.npz")["kl32"].astype(np.float64)
    b = np.load(ref)["kl32"].astype(np.float64)
    ok = np.isfinite(t) & np.isfinite(b)
    rb, rb_src = rec_bytes()
    row_kl = {n: float(np.nanmean(np.load(PILOT_ROOT / "cov_d" / n / "metrics" / "r00000.npz")["kl32"][:-1]))
              for n in names}
    res = {"pilot_wall_s": wall, "layer_fixed_s": fixed, "per_unit_process_s": per_unit_overhead,
           "fwd_s_per_tok_layer": rate, "embed_s": emb, "head_s": hd, "pilot_tokens": s["T"],
           "streams": [{k: st[k] for k in ("tag", "T", "rows")} for st in sts],
           "total_tokens": int(sum(st["T"] for st in sts)), "estimate_gpu_h": est / 3600, "cap_h": CAP_H,
           "P0": {"ref": str(ref), "bit_identical": bool(np.array_equal(t, b)), "diff": float(t[ok].mean() - b[ok].mean()),
                  "tol": PILOT_TOL, "pass": bool(abs(t[ok].mean() - b[ok].mean()) <= PILOT_TOL)},
           "pilot_row_kl32": {**row_kl, "U312r_gate0": float(np.nanmean(b[:-1]))},
           "pilot_lazy": {n: lazy_summary(lazy_counts(PILOT_ROOT / "cov_d", n, [0]), rb) for n in names},
           "rec_bytes": rb, "rec_bytes_src": rb_src,
           "peak_alloc_gib": max(r["max_alloc_gib"] for r in recs),
           "min_mem_available_end_gib": min(r["mem_available_end_gib"] for r in recs), "ts": env.now()}
    OUT.mkdir(parents=True, exist_ok=True)
    env.atomic_json(OUT / "pilot.json", res)
    log(f"pilot: {wall:.0f}s; layer fixed {fixed:.1f}s + process {per_unit_overhead:.1f}s; fwd/tok/layer "
        + ", ".join(f"{n} {rate[n] * 1e3:.3f} ms" for n in names)
        + f" -> estimate {est / 3600:.2f} GPU-h for {res['total_tokens']} tokens x {len(ARMS)} arms; "
        f"P0 diff {res['P0']['diff']:+.5f} bit_identical {res['P0']['bit_identical']}; row kl32 {json.dumps(row_kl)}")
    return res


def cmd_run(a) -> None:
    sts = preflight()
    b = budget()
    gs = groups(sts, b)
    names = list(ARMS)
    log(f"run: {len(sts)} streams, {sum(s['T'] for s in sts)} tokens, disk budget {b:.1f} GiB -> "
        f"{len(gs)} groups {[[s['tag'] for s in g] for g in gs]}")
    for g in gs:
        if all((RUNS / s["tag"] / "HEAD_DONE").exists() for s in g):
            continue
        if G0.nvme_free_gib() - sum(stream_gib(s["T"]) for s in g) < G0.NVME_FLOOR_GIB:
            raise SystemExit(f"STOP: NVMe {G0.nvme_free_gib():.0f} GiB free, group needs "
                             f"{sum(stream_gib(s['T']) for s in g):.1f} GiB, floor {G0.NVME_FLOOR_GIB}")
        drive(g, lambda s: RUNS / s["tag"], names)
    (OUT / "RUN_DONE").write_text(env.now())
    log("run done")


def cmd_all(a) -> None:
    v, why = gatecheck()
    if v == "skip":
        log(f"SKIP: {why}")
        return
    if v != "go":
        raise SystemExit(f"STOP: {why}")
    p = json.load(open(OUT / "pilot.json")) if (OUT / "pilot.json").exists() else cmd_pilot(a)
    if not p["P0"]["pass"]:
        raise SystemExit(f"STOP: pilot P0 failed (k0 vs Gate 0 U312r diff {p['P0']['diff']:+.5f} > {PILOT_TOL})")
    if p["estimate_gpu_h"] > CAP_H and os.environ.get("C2A_OVER_CAP_OK") != "1":
        raise SystemExit(f"STOP: estimate {p['estimate_gpu_h']:.1f} GPU-h > cap {CAP_H} (decision needed; "
                         f"C2A_OVER_CAP_OK=1 to run anyway)")
    cmd_run(a)


# ============================================================================ report (CPU)
def closure(k312: np.ndarray, k384: np.ndarray, kL: np.ndarray, clusters: np.ndarray) -> dict:
    """token-weighted ratio of sums (k312 - kL) / (k312 - k384); clusters resampled jointly (registered seed/draws)"""
    from ops.lib import stats
    k312, k384, kL = (np.asarray(v, np.float64) for v in (k312, k384, kL))
    ok = np.isfinite(k312) & np.isfinite(k384) & np.isfinite(kL)
    cl = np.asarray(clusters)[ok]
    sa, n = stats.cluster_sums((k312 - kL)[ok], cl)
    sb, n2 = stats.cluster_sums((k312 - k384)[ok], cl)
    assert np.array_equal(n, n2)
    rng = np.random.default_rng(SEED)
    C = sa.size
    dr = np.empty(DRAWS)
    for j in range(DRAWS):
        i = rng.integers(0, C, C)
        dr[j] = sa[i].sum() / sb[i].sum()
    return {"closure": float(sa.sum() / sb.sum()), "lo": float(np.percentile(dr, 2.5)), "hi": float(np.percentile(dr, 97.5)),
            "gap_U312r_minus_U384r": float(sb.sum() / n.sum()), "gain_U312r_minus_L": float(sa.sum() / n.sum()),
            "n_tokens": int(n.sum()), "n_rows": int(C)}


def decide(cl: dict) -> dict:
    """cl: {arm: closure dict} for GO_ARMS. GO iff some arm has closure >= GO_MIN and CI lo > 0; winner = the
    qualifying arm with the higher closure (amendment 12-08)."""
    q = [a for a in GO_ARMS if a in cl and cl[a]["closure"] >= GO_MIN and cl[a]["lo"] > 0]
    win = max(q, key=lambda a: cl[a]["closure"]) if q else None
    return {"rule": f"max(closure({', '.join(GO_ARMS)})) >= {GO_MIN} with that arm's 95% CI lo > 0",
            "per_arm": {a: {k: cl[a][k] for k in ("closure", "lo", "hi")} for a in GO_ARMS if a in cl},
            "qualifying": q, "winner": win, "go_wave_c2_engine": bool(q),
            "verdict": f"GO ({win})" if q else "NO-GO (record, do not build)"}


def cmd_report(a) -> dict:
    from ops.lib import metrics, stats
    v, why = gatecheck()
    if v == "skip":
        res = {"ts": env.now(), "skip": True, "reason": why}
        OUT.mkdir(parents=True, exist_ok=True)
        env.atomic_json(OUT / "report.json", res)
        write_md(res)
        log(f"report: SKIP ({why})")
        return res
    if v != "go":
        raise SystemExit(f"STOP: {why}")
    if not (OUT / "RUN_DONE").exists() and not a.partial:
        raise SystemExit("run not done")
    g0 = json.load(open(G0.OUT / "report.json"))
    sts = G0.streams()
    names = list(ARMS)
    cols = {k: [] for k in ["k312", "k384", "row", "set"] + names}
    per_row = []
    lazy = {n: {"sum": {k: 0 for k in KEYS}, "row_tokens": 0, "fetches_per_layer": np.zeros(N_LAYERS),
                "missing_files": 0, "per_token": []} for n in names}
    for s in sts:
        root, groot = RUNS / s["tag"], G0.RUNS / s["tag"]
        if not (root / "HEAD_DONE").exists():
            if a.partial:
                continue
            raise SystemExit(f"{s['tag']}: head not done")
        C, T = metrics.corpus(W / "s1" / f"corpus_{s['tag']}"), metrics.teacher(W / "s1" / f"s03_{s['tag']}")
        r3 = metrics.load_arm(groot, G0.ARM312, s["rows"], C, T)
        r4 = metrics.load_arm(groot, G0.ARM384, s["rows"], C, T)
        rl = {n: metrics.load_arm(root, n, s["rows"], C, T) for n in names}
        for n in names:
            assert np.array_equal(rl[n]["pos"], r3["pos"]) and np.array_equal(rl[n]["row"], r3["row"]), (s["tag"], n)
        assert np.array_equal(r4["pos"], r3["pos"]), s["tag"]
        cols["k312"].append(r3["kl32"]); cols["k384"].append(r4["kl32"])
        cols["row"].append(np.array([f"{s['tag']}:{x}" for x in r3["row"]]))
        cols["set"].append(np.full(r3["kl32"].size, s["set"]))
        for n in names:
            cols[n].append(rl[n]["kl32"])
            c = lazy_counts(root, n, s["rows"])
            for k in KEYS:
                lazy[n]["sum"][k] += c["sum"][k]
            lazy[n]["per_token"].append(c["per_token"])
            lazy[n]["row_tokens"] += c["row_tokens"]
            lazy[n]["fetches_per_layer"] += np.asarray(c["fetches_per_layer"])
            lazy[n]["missing_files"] += c["missing_files"]
        for r in s["rows"]:
            sel = r3["row"] == r
            per_row.append({"stream": s["tag"], "row": r, "n": int(sel.sum()), "U312r": float(r3["kl32"][sel].mean()),
                            "U384r": float(r4["kl32"][sel].mean()),
                            **{n: float(rl[n]["kl32"][sel].mean()) for n in names}})
    J = {k: np.concatenate(v) if v else np.zeros(0) for k, v in cols.items()}
    rb, rb_src = rec_bytes()
    res = {"ts": env.now(), "registered": "docs/SPRINT_LOG.md C2a registration (2026-12-08)", "skip": False,
           "gate0": {"report": str(G0.OUT / "report.json"), "decision": g0.get("decision"),
                     "comparable": g0.get("comparable")},
           "arms": {n: dict(ARMS[n]) for n in names}, "seed": SEED, "draws": DRAWS,
           "rec_bytes": rb, "rec_bytes_src": rb_src, "n_tokens": int(J["k312"].size),
           "kl32": {"U312r": float(J["k312"].mean()), "U384r": float(J["k384"].mean()),
                    **{n: float(J[n].mean()) for n in names}},
           "closure": {}, "d_vs_U312r": {}, "lazy": {}, "per_row": per_row}
    for n in names:
        res["closure"][n] = {"all": closure(J["k312"], J["k384"], J[n], J["row"])}
        for st in ("validate", "coverage"):
            m = J["set"] == st
            if m.any():
                res["closure"][n][st] = closure(J["k312"][m], J["k384"][m], J[n][m], J["row"][m])
        res["d_vs_U312r"][n] = stats.paired_diff(J[n], J["k312"], J["row"], n_draws=DRAWS, seed=SEED)
        lz = lazy[n]
        lz["fetches_per_layer"] = lz["fetches_per_layer"].tolist()
        lz["per_token"] = np.concatenate(lz["per_token"]) if lz["per_token"] else np.zeros(0, np.int64)
        res["lazy"][n] = lazy_summary(lz, rb)
    res["decision"] = decide({n: res["closure"][n]["all"] for n in GO_ARMS})
    res["decision"]["k8"] = {k: res["closure"]["U312L-k8"]["all"][k] for k in ("closure", "lo", "hi")}
    if not g0.get("comparable"):
        res["decision"]["note"] = "Gate 0 validity FAILED (replay not comparable to the engine): reported only"
    env.atomic_json(OUT / "report.json", res)
    write_md(res)
    log(f"report: {json.dumps(res['decision'])}")
    return res


def write_md(res: dict) -> None:
    L = ["# C2a lazy-fill KL screen (wave C2a)", "",
         f"Generated {res['ts']} by ops/levers/c2a_lazy.py report from $W/c2a/report.json. Registered in docs/SPRINT_LOG.md "
         "before any data. A reported lever screen, not a release gate.", ""]
    if res.get("skip"):
        L += [f"**SKIP:** {res['reason']}. No GPU work was done.", ""]
        (REPO / "docs" / "levers" / "C2A_RESULT.md").write_text("\n".join(L) + "\n")
        return
    L += ["Policy: U312 resident + a per-layer LRU of k pulled tail experts, fetch latency d tokens, cold at each row; "
          "missing tail experts are excluded from the token's top-6 (U312 masking) and fetched. References U312r/U384r "
          f"are Gate 0's own replay metrics on the same rows. {res['n_tokens']} scored tokens.", "",
          "| arm | k | d | kl32 | closure [95% CI] | d vs U312r [95% CI] | fetches/tok | MB/tok | served | hit |",
          "|---|---:|---:|---:|---|---|---:|---:|---:|---:|",
          f"| U312r (Gate 0) | 0 | - | {res['kl32']['U312r']:.4f} | 0 | 0 | | | | |",
          f"| U384r (Gate 0) | 72 | 0 | {res['kl32']['U384r']:.4f} | 1 | | | | | |"]
    for n, a in res["arms"].items():
        c, d, z = res["closure"][n]["all"], res["d_vs_U312r"][n], res["lazy"][n]
        kk = f"pool C{a['C']} q{a['q_total']}" if a.get("pool") else a["k"]
        L.append(f"| {n} | {kk} | {a['d']} | {res['kl32'][n]:.4f} | {c['closure']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] | "
                 f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] | {z['fetches_per_token']:.2f} | "
                 f"{z['fetched_MB_per_token']:.1f} | {z['served_frac']:.3f} | {z['hit_frac']:.3f} |")
    L += ["", "NVMe time at the MEASURED 1.9 GB/s (SN5000S sequential): "
          + ", ".join(f"{n} {res['lazy'][n]['nvme_ms_per_token_at_measured_1p9GBps']:.1f} ms/token" for n in res["arms"])
          + "; per-token fetch totals over 40 layers (p90/p99/max): "
          + ", ".join(f"{n} {z['p90']:.0f}/{z['p99']:.0f}/{z['max']}" for n in res["arms"]
                      for z in [res["lazy"][n]["fetch_per_token_total"] or {"p90": 0, "p99": 0, "max": 0}])
          + ". P384L uses a per-layer fill bucket (q/40 per layer, depth 10), not the sim's global queue (layer-major "
          "replay); its kept-expert misses/token: "
          + f"{res['lazy'].get('P384L', {}).get('miss_kept_per_token', float('nan')):.3f}; P384L-C154 (40% cache, "
          "hottest-154 seed, REPORTED ONLY, not a GO arm; the Ergo-on-Thor cache-aware-routing proxy) kept-expert "
          "misses/token: "
          + f"{res['lazy'].get('P384L-C154', {}).get('miss_kept_per_token', float('nan')):.3f}; P384L-C62 (16% cache, "
          "Kimi proxy, REPORTED ONLY): "
          + f"{res['lazy'].get('P384L-C62', {}).get('miss_kept_per_token', float('nan')):.3f}.",
          "", f"Expert record {res['rec_bytes']} B ({res['rec_bytes_src']}). Tail reads: "
          + ", ".join(f"{n} {res['lazy'][n]['reads_to_pruned_frac']:.4f}" for n in res["arms"])
          + " of all routed reads (unmasked request).", "", "## Closure by set", "",
          "| arm | set | closure [95% CI] | gap U312r-U384r | rows |", "|---|---|---|---:|---:|"]
    for n in res["arms"]:
        for st, c in res["closure"][n].items():
            L.append(f"| {n} | {st} | {c['closure']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] | "
                     f"{c['gap_U312r_minus_U384r']:+.4f} | {c['n_rows']} |")
    L += ["", f"**Decision (registered):** {json.dumps(res['decision'])}", "",
          f"Gate 0 decision: {json.dumps(res['gate0']['decision'])}; comparable {res['gate0']['comparable']}.", ""]
    (REPO / "docs" / "levers" / "C2A_RESULT.md").write_text("\n".join(L) + "\n")


# ============================================================================ plan + selftest
def cmd_plan(a) -> None:
    sts = G0.streams()
    for s in sts:
        try:
            s["T"] = G0.stream_tokens(s["tag"], s["rows"])
        except FileNotFoundError:
            s["T"] = None
    known = [s for s in sts if s["T"]]
    b = budget()
    v, why = gatecheck()
    print(json.dumps({"gatecheck": [v, why], "streams": [{k: s[k] for k in ("tag", "set", "T")} for s in sts],
                      "rows": sum(len(s["rows"]) for s in sts), "tokens": int(sum(s["T"] for s in known)),
                      "nvme_free_gib": G0.nvme_free_gib(), "budget_gib": b,
                      "gib_per_stream": {s["tag"]: round(stream_gib(s["T"]), 2) for s in known},
                      "groups": [[s["tag"] for s in g] for g in groups(known, max(b, 12.0))] if known else None},
                     indent=1))


def _sim312_misses(req: np.ndarray, resident: np.ndarray, k: int) -> int:
    """research_notes/sim312.py's LRU loop (sync fill), verbatim logic"""
    lru, m = OrderedDict(), 0
    for row in req.tolist():
        for e in row:
            if resident[e]:
                continue
            if e in lru:
                lru.move_to_end(e); continue
            m += 1
            if k:
                lru[e] = None
                if len(lru) > k:
                    lru.popitem(last=False)
    return m


def _sim_full_lru_lazy(req: np.ndarray, keep_ids, C: int, q: float):
    """retro_sim/full_lru_lazy.py run(C, 'lazy', q, reset=False) for ONE layer, verbatim logic -> (drop [T,6], fet [T])"""
    from collections import deque
    od = OrderedDict((int(e), None) for e in keep_ids)
    while len(od) > C:
        od.popitem(last=False)
    queue, inq, credit = deque(), set(), 0.0
    T = req.shape[0]
    drop, fet = np.zeros(req.shape, bool), np.zeros(T, np.int64)
    for t in range(T):
        credit = min(credit + q, max(q, 1.0) * 4)
        while queue and credit >= 1.0:
            e = queue.popleft(); inq.discard(e); od[e] = None; od.move_to_end(e)
            while len(od) > C:
                od.popitem(last=False)
            credit -= 1.0; fet[t] += 1
        for j in range(req.shape[1]):
            e = int(req[t, j])
            if e in od:
                od.move_to_end(e); continue
            drop[t, j] = True
            if e not in inq:
                queue.append(e); inq.add(e)
    return drop, fet


def selftest() -> bool:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""          # pure CPU: never open a CUDA context (Xid 109, 12-07)
    ok = True
    rng = np.random.default_rng(0)
    E = N_EXP
    res = np.zeros(E, bool); res[rng.permutation(E)[:312]] = True
    tail = np.nonzero(~res)[0]
    kept = np.nonzero(res)[0]
    a, b, c = (int(x) for x in tail[:3])
    r0 = [int(x) for x in kept[:5]]

    def tok(*tails):                                  # one token: the given tail ids + resident fill to 6
        return list(tails) + r0[:6 - len(tails)]
    # 1. latency d=1, cold start, LRU eviction (k=2), in-flight dedupe, reset
    lc = LazyCache(res, 2, 1)
    seq = np.array([tok(a), tok(a), tok(b), tok(c), tok(a), tok(b), tok(a, b)])
    al = lc.step(seq)
    exp_tail = [set(), {a}, {a}, {a, b}, {b, c}, {c, a}, {a, b}]
    got_tail = [set(np.nonzero(al[i] & ~res)[0].tolist()) for i in range(len(seq))]
    r = got_tail == exp_tail and np.array_equal(al[:, res], np.ones((len(seq), 312), bool))
    # fetches: t0 a, t2 b, t3 c, t4 a (evicted at t4 by c's arrival), t5 b (evicted at t5), t6 none; hits t1 a, t6 a+b
    r &= lc.st == {"tokens": 7, "req_tail": 8, "hits": 3, "served": 3, "fetches": 5, "evictions": 3, "enqueued": 5,
                   "miss_kept": 0} and lc.ft == [1, 0, 1, 1, 1, 1, 0]
    lc2 = LazyCache(res, 4, 3)                        # in flight: requested again before arrival -> one fetch only
    al2 = lc2.step(np.array([tok(a)] * 5))
    r &= lc2.st["fetches"] == 1 and [bool(al2[i, a]) for i in range(5)] == [False, False, False, True, True]
    lc.reset()
    r &= lc.st["tokens"] == 0 and not lc.lru and not lc.pending and not lc.step(np.array([tok(a)]))[0, a]
    print(f"[c2a] selftest cache latency/eviction/cold/dedupe {'PASS' if r else 'FAIL'} {lc2.st}")
    ok &= r
    # 2. chunked == whole (state carries across gate calls within a row)
    req = np.stack([rng.permutation(E)[:6] for _ in range(600)])
    w = LazyCache(res, 8, 1).step(req)
    cc = LazyCache(res, 8, 1)
    ch = np.concatenate([cc.step(req[:257]), cc.step(req[257:400]), cc.step(req[400:])])
    r = np.array_equal(w, ch)
    print(f"[c2a] selftest chunked == whole {'PASS' if r else 'FAIL'}")
    ok &= r
    # 3. k=0 -> the U312 mask exactly; k=72,d=0 -> every requested expert allowed; d=0 counts == sim312 misses
    r = all(np.array_equal(LazyCache(res, 0, d).step(req), np.broadcast_to(res, (600, E))) for d in (0, 1, 3))
    a72 = LazyCache(res, 72, 0).step(req)
    r &= bool(np.take_along_axis(a72, req, 1).all())
    for k in (0, 2, 8, 16):
        lk = LazyCache(res, k, 0); lk.step(req)
        r &= lk.st["fetches"] == _sim312_misses(req, res, k)
    l1, l0 = LazyCache(res, 8, 1), LazyCache(res, 8, 0)
    l1.step(req); l0.step(req)
    r &= l1.st["served"] <= l0.st["served"]
    print(f"[c2a] selftest k0==U312 mask, k72d0 covers request, d0 fetches==sim312 {'PASS' if r else 'FAIL'} "
          f"(d1 served {l1.st['served']}/{l1.st['req_tail']} vs d0 {l0.st['served']})")
    ok &= r
    # 3b. P384L pool: hand case (C=3 over a toy 6-expert space; resident {0,1,2}; d=1; unlimited credit)
    tres = np.array([1, 1, 1, 0, 0, 0], bool)
    pc = PoolCache(tres, 3, 1, None)
    ta = pc.step(np.array([[3, 0], [3, 1], [0, 1], [2, 4], [2, 4]]))
    # t0: 3 absent -> queued, 0 hit (LRU 1,2,0); t1: 3 arrives, evicts LRU 1; 1 (kept) now absent -> dropped + queued;
    # t2: 1 arrives, evicts 2; t3: 2 (kept, evicted) and 4 dropped + queued; t4: 2 then 4 arrive (FIFO), evict 3 then 0
    r = [sorted(np.nonzero(x)[0].tolist()) for x in ta] == [[0, 1, 2], [0, 2, 3], [0, 1, 3], [0, 1, 3], [1, 2, 4]]
    r &= pc.st == {"tokens": 5, "req_tail": 4, "hits": 2, "served": 2, "fetches": 4, "evictions": 4, "enqueued": 4,
                   "miss_kept": 2} and pc.ft == [0, 1, 1, 0, 2]
    pq = PoolCache(tres, 3, 1, 0.5, 1.0)              # credit 0.5/token, depth 1: one fill every 2 tokens
    pq.step(np.array([[3, 4], [5, 3], [0, 1], [0, 1], [0, 1], [0, 1]]))
    r &= pq.ft == [0, 1, 0, 1, 0, 1]
    pq.reset()
    r &= pq.t == 0 and pq.credit == 0 and list(pq.lru) == [0, 1, 2] and not pq.queue
    # cap 0 -> the U312 mask exactly; C=384, unlimited, d=0 -> every requested expert allowed; per-layer rate bound
    p = np.exp(-np.arange(E) / 40.0); p /= p.sum()
    perm = rng.permutation(E)
    zreq = np.stack([perm[rng.choice(E, 6, replace=False, p=p)] for _ in range(3000)])
    r &= all(np.array_equal(PoolCache(res, 312, d, 0.0, 10.0).step(zreq), np.broadcast_to(res, (3000, E)))
             for d in (0, 1))
    r &= bool(np.take_along_axis(PoolCache(res, 384, 0, None).step(zreq), zreq, 1).all())
    spec = ARMS["P384L"]
    pl = make_cache(spec, res); pl.step(zreq)
    r &= pl.st["fetches"] <= spec["q_layer"] * 3000 + spec["depth"] and pl.st["fetches"] > 0
    # one layer: the pool == retro_sim/full_lru_lazy.py's loop (drops and deliveries), for q in {2.5, 0.0625, 1e9}
    for q in (2.5, 0.0625, 1e9):
        dr, fe = _sim_full_lru_lazy(zreq, np.nonzero(res)[0], 312, q)
        pm = PoolCache(res, 312, 1, q)
        am = np.concatenate([pm.step(zreq[:1100]), pm.step(zreq[1100:])])
        r &= np.array_equal(~np.take_along_axis(am, zreq, 1), dr) and np.array_equal(np.asarray(pm.ft), fe)
    print(f"[c2a] selftest P384L pool (hand case, credit, cap0==U312 mask, C384d0 covers, == sim loop) "
          f"{'PASS' if r else 'FAIL'} (P384L spec fetches {pl.st['fetches']}/3000 tok, served "
          f"{pl.st['served']}/{pl.st['req_tail']}, kept misses {pl.st['miss_kept']})")
    ok &= r
    # 3c. P384L-C154: seed file (sha, 40 layers x 154 unique ids), cap 0 -> exactly the seed set, hottest is MRU,
    #     seeded pool with C312 + the U312 list == the unseeded P384L pool
    sp = ARMS["P384L-C154"]
    sd = load_seed(sp)
    r = sorted(sd) == sorted(str(L) for L in range(N_LAYERS)) and all(
        len(v) == 154 and len(set(v)) == 154 and min(v) >= 0 and max(v) < E for v in sd.values())
    s0 = np.zeros(E, bool); s0[sd["0"]] = True
    c0 = make_cache({**sp, "q_layer": 0.0}, res, 0)
    r &= next(reversed(c0.lru)) == sd["0"][0] and next(iter(c0.lru)) == sd["0"][-1]      # before any request
    r &= np.array_equal(c0.step(zreq), np.broadcast_to(s0, (3000, E)))
    c1 = make_cache(sp, res, 0); c1.step(zreq)
    r &= 0 < c1.st["fetches"] <= sp["q_layer"] * 3000 + sp["depth"] and c1.st["miss_kept"] > 0
    ua, ub = PoolCache(res, 312, 1, 2.5), PoolCache(res, 312, 1, 2.5, None, list(reversed(np.nonzero(res)[0].tolist())))
    r &= np.array_equal(ua.step(zreq), ub.step(zreq)) and ua.st == ub.st
    s62 = load_seed(ARMS["P384L-C62"])
    r &= sorted(s62) == sorted(str(L) for L in range(N_LAYERS)) and all(
        len(v) == 62 and len(set(v)) == 62 and set(v) <= set(sd[k]) for k, v in s62.items())   # nested in the C154 seed
    m62 = np.zeros(E, bool); m62[s62["0"]] = True
    r &= np.array_equal(make_cache({**ARMS["P384L-C62"], "q_layer": 0.0}, res, 0).step(zreq), np.broadcast_to(m62, (3000, E)))
    print(f"[c2a] selftest P384L-C154/C62 seed (sha, shape, cap0==seed set, MRU=hottest, == unseeded order) "
          f"{'PASS' if r else 'FAIL'} (fetches {c1.st['fetches']}/3000 tok, kept misses {c1.st['miss_kept']})")
    ok &= r
    # 4. routing through the REAL model.py Gate.forward on CPU (namespace self): k0 == U312r, k72 d0 == U384r
    import types
    import torch
    M = env.import_reference("torch")
    assert not torch.cuda.is_available()
    torch.set_default_dtype(torch.float32)
    args = env.model_args(M, max_batch_size=1, max_seq_len=128)
    g = torch.Generator().manual_seed(0)
    dim, n = 64, 700
    bias0 = torch.randn(E, generator=g) * 0.05
    bvl0 = torch.randn(E, generator=g) * 0.05
    ns = types.SimpleNamespace(weight=torch.randn(E, dim, generator=g).to(torch.bfloat16), bias=bias0.clone(),
                               bias_vl=bvl0.clone(), topk=args.n_activated_experts, score_func=args.score_func,
                               gate_temp=args.gate_temp, norm_topk_prob=args.norm_topk_prob, route_scale=args.route_scale)
    addv = torch.zeros(E); addv[torch.from_numpy(~res)] = float("-inf")
    ns312 = types.SimpleNamespace(**{**vars(ns), "bias": bias0 + addv, "bias_vl": bvl0 + addv})
    x = (torch.randn(n, dim, generator=g) * 2).to(torch.bfloat16)
    r = True
    for im in (None, torch.rand(n, generator=g) < 0.3):
        w312, i312 = M.Gate.forward(ns312, x, im)
        w384, i384 = M.Gate.forward(ns, x, im)
        wa, ia = lazy_route(ns, x, im, LazyCache(res, 0, 1), M.linear)
        wb, ib = lazy_route(ns, x, im, LazyCache(res, 72, 0), M.linear)
        cz = LazyCache(res, 72, 0)                     # chunked like the replay (two gate calls, one row)
        h = n // 3
        wc0, ic0 = lazy_route(ns, x[:h], None if im is None else im[:h], cz, M.linear)
        wc1, ic1 = lazy_route(ns, x[h:], None if im is None else im[h:], cz, M.linear)
        r &= torch.equal(i312, ia) and torch.equal(w312, wa) and torch.equal(i384, ib) and torch.equal(w384, wb)
        wp0, ip0 = lazy_route(ns, x, im, PoolCache(res, 312, 1, 0.0, 10.0), M.linear)     # P384L cap 0 == U312r
        wpu, ipu = lazy_route(ns, x, im, PoolCache(res, 384, 0, None), M.linear)          # unlimited, 384, d0 == U384r
        r &= torch.equal(i312, ip0) and torch.equal(w312, wp0) and torch.equal(i384, ipu) and torch.equal(w384, wpu)
        r &= torch.equal(torch.cat([ic0, ic1]), i384) and torch.equal(torch.cat([wc0, wc1]), w384)
        r &= bool((~torch.from_numpy(res)[i312]).sum() == 0) and bool((~torch.from_numpy(res)[i384]).sum() > 0)
        wl, il = lazy_route(ns, x, im, LazyCache(res, 8, 1), M.linear)   # lazy: between the two, weights renormalised
        r &= torch.allclose(wl.float().sum(-1), torch.full((n,), float(args.route_scale)), atol=1e-4)
        r &= 0 < int((il != i312).any(-1).sum()) and int((il != i384).any(-1).sum()) > 0
    # the GPU-side self-check path: the copied formula equals Gate.forward unmasked
    w1, i1 = gate_select(ns, gate_scores(ns, x, M.linear), gate_bias(ns, None))
    w0, i0 = M.Gate.forward(ns, x, None)
    r &= torch.equal(i0, i1) and torch.equal(w0, w1)
    print(f"[c2a] selftest routing vs model.py Gate.forward (k0==U312r, k72d0==U384r, P384L q0==U312r, "
          f"P384L C384 unlimited d0==U384r, chunked, image bias) "
          f"{'PASS' if r else 'FAIL'}")
    ok &= r
    # 5. closure statistic + decision on synthetic rows (true closure 0.6 and 0.3)
    nr, per = 60, 400
    rows = np.repeat(np.arange(nr), per)
    base = 0.5 + 0.2 * rng.random(nr)[rows] + 0.05 * rng.standard_normal(nr * per)
    gap = (0.08 + 0.04 * rng.random(nr))[rows]
    k384 = base - gap + 0.01 * rng.standard_normal(nr * per)
    kl6 = base - 0.6 * gap + 0.01 * rng.standard_normal(nr * per)
    kl3 = base - 0.3 * gap + 0.01 * rng.standard_normal(nr * per)
    c6, c3 = closure(base, k384, kl6, rows), closure(base, k384, kl3, rows)
    r = abs(c6["closure"] - 0.6) < 0.02 and c6["lo"] > 0.5 and abs(c3["closure"] - 0.3) < 0.02
    d1, d2 = decide({"U312L-k16": c6, "P384L": c3}), decide({"U312L-k16": c3, "P384L": c6})
    r &= d1["go_wave_c2_engine"] and d1["winner"] == "U312L-k16" and d2["winner"] == "P384L"
    r &= not decide({"U312L-k16": c3, "P384L": c3})["go_wave_c2_engine"]
    r &= not decide({"U312L-k16": {"closure": 0.7, "lo": -0.1, "hi": 1.5}, "P384L": c3})["go_wave_c2_engine"]
    c7 = dict(c6, closure=0.7)
    r &= decide({"U312L-k16": c6, "P384L": c7})["winner"] == "P384L"
    print(f"[c2a] selftest closure {'PASS' if r else 'FAIL'} 0.6 -> {c6['closure']:.3f} [{c6['lo']:.3f},{c6['hi']:.3f}], "
          f"0.3 -> {c3['closure']:.3f}")
    ok &= r
    # 6. counters -> per-token summary
    z = lazy_summary({"sum": {"tokens": 4000, "req_tail": 2232, "hits": 1500, "served": 1500, "fetches": 732,
                              "evictions": 700}, "row_tokens": 100, "fetches_per_layer": [18.3] * 40,
                      "missing_files": 0, "per_token": np.arange(100)}, REC_BYTES_FALLBACK)
    r = abs(z["fetches_per_token"] - 7.32) < 1e-9 and abs(z["fetched_MB_per_token"] - 7.32 * 7.74144) < 1e-6 \
        and abs(z["reads_to_pruned_frac"] - 0.093) < 1e-9 and SEED == 1207 and DRAWS == 10_000 and CAP_H == 14.0 \
        and abs(z["nvme_ms_per_token_at_measured_1p9GBps"] - 7.32 * 7.74144 / 1.9) < 1e-6 \
        and z["fetch_per_token_total"]["max"] == 99 and ARMS["P384L"]["q_layer"] == 2.5 / 40 \
        and ARMS["P384L"]["depth"] == 10.0 and GO_ARMS == ("U312L-k16", "P384L") and len(ARMS) == 5
    print(f"[c2a] selftest summary/constants {'PASS' if r else 'FAIL'}")
    ok &= r
    print(f"[c2a] selftest {'PASS' if ok else 'FAIL'}")
    return bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gatecheck", "pilot", "run", "all", "report", "unit", "plan", "selftest"])
    ap.add_argument("what", nargs="?", choices=["embed", "layer", "head"])
    ap.add_argument("--layer", type=int)
    ap.add_argument("--root")
    ap.add_argument("--rows")
    ap.add_argument("--arms")
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    if a.cmd == "gatecheck":
        v, why = gatecheck()
        log(f"gatecheck {v.upper()}: {why}")
        sys.exit({"go": 0, "skip": SKIP_RC}.get(v, 1))
    {"pilot": cmd_pilot, "run": cmd_run, "all": cmd_all, "report": cmd_report, "unit": cmd_unit,
     "plan": cmd_plan}[a.cmd](a)


if __name__ == "__main__":
    main()
