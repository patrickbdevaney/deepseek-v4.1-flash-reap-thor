#!/usr/bin/env python3
"""Iso-byte sweep: bit allocator over (layer, expert, level) with per-bucket guards and an optional speed weight.

Pruning an expert = level PRUNED (0 bytes). The allocator spreads a fixed byte budget (default: iso to the
shipped A192 experts + router rows, ops/isobyte/budget.py) over the 40 x 384 routed experts.

PROXY (additive, per bucket b). Units: fraction of bucket b's routed-expert output energy, from the s03 bank
(`sq` = sum over the bucket's tokens of (g * ||f_e||)^2, held-out rows excluded):
    prune e        removes  rho * sq[L,b,e]                     (its gated output; re-routing recovers 1-rho)
    level l on e   adds     eps_L(l) * sq[L,b,e]                (imatrix-weighted relative error, qerr_probe.py
                                                                 format ratios x the per-layer s07 Q2_K/Q3_K errors)
    pred_kl_b    = kappa_b * (P_b + gamma * Q_b)                 P_b, Q_b = summed fractions over the model
kappa_b is fit on the 14 measured s04 arms (prune only, screen split); gamma on the ONE measured quant pair
(thorA - mxfp4_A, confirm split). Both fits are reported by `validate`; the proxy is a ranking device to be
re-calibrated by direct teacher-KL probes (pipeline-plan/ISOBYTE_SWEEP.md, section 4), not a quality claim.

SOLVER. Multiple-choice knapsack, Lagrangian relaxation:
    min  sum_b w_b pred_kl_b  +  lambda_speed * decode_bytes
    s.t. resident bytes <= budget;  kept experts per layer >= floor (owner: 192);
         pred_kl_b <= cap_b for every guarded bucket (default cap = the A192 point's own prediction)
`lambda_mem` is bisected to the budget; bucket multipliers mu_b by projected subgradient. Granularities:
    layer     one level for every kept expert of a layer, kept count per layer (servable today: CUDA server
              per-layer formats; GGUF needs one count for all layers -> --uniform-count)
    two_pool  per layer a hi pool and a lo pool (CUDA: moderate kernel work; GGUF: split _exps tensors)
    free      any level per expert (upper bound on what per-expert allocation can buy)

    python3 ops/isobyte/solver.py validate
    python3 ops/isobyte/solver.py solve --runtime cuda --granularity layer --name cuda_layer
    python3 ops/isobyte/solver.py sweep            # the design points of ISOBYTE_SWEEP.md -> out/alloc_*.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.isobyte import budget as BU  # noqa: E402

OUT = REPO / "ops" / "isobyte" / "out"
GUARDED = ("general", "multilingual", "agentic", "code", "vision", "math", "science", "finance")   # V4.1 s03 buckets
STATS = ("sq", "sum", "gat", "cnt")


# ----------------------------------------------------------------------------- inputs
def load_bank(work: Path = BU.WORK, layers=None) -> dict:
    """[L, B, E] arrays of the s03 per-bucket expert statistics + bucket names (any model whose s03 bank has the
    same accumulators: sum/sq/gat/cnt per bucket, as ops/lib/hooks.py writes them)."""
    layers = range(BU.N_LAYERS) if layers is None else layers
    acc = {k: [] for k in STATS}
    buckets = None
    for L in layers:
        z = np.load(work / "s03" / "bank" / f"L{L}.npz")
        buckets = [str(b) for b in z["buckets"]]
        for k in STATS:
            acc[k].append(np.asarray(z[k], np.float64))
    out = {k: np.stack(v) for k, v in acc.items()}
    out["buckets"] = buckets
    out["slots_per_layer"] = out["cnt"].sum(axis=(1, 2))          # = tokens x 6
    return out


def bucket_index(bank: dict) -> dict:
    return {b: i for i, b in enumerate(bank["buckets"])}


def s07_errors(work: Path = BU.WORK) -> dict:
    """per-layer imatrix-weighted relative RTN error of Q2_K/Q3_K/Q4_K (w13, w2), measured by s07 plan."""
    a = json.loads((work / "s07" / "alloc.json").read_text())
    return {int(L): {p: v[p] for p in ("w13", "w2")} for L, v in a["errors"].items()}


def format_ratios(qerr_path: Path = OUT / "qerr.json") -> dict:
    """eps(format) / eps(Q2_K), per part, pooled median over the probed experts (qerr_probe.py)."""
    q = json.loads(Path(qerr_path).read_text())
    pm = q["summary"]["pooled_median"]
    return {p: {f: (v / pm[p]["Q2_K"]) for f, v in d.items()} for p, d in pm.items()}


# Fallback when qerr.json is absent: the smoke probe of L20 e-top (2026-11-18, 32 rows): EXTRAPOLATED.
SMOKE_RATIOS = {
    "w13": {"IQ1_S": 3.31, "IQ1_M": 2.85, "IQ2_XXS": 1.69, "IQ2_XS": 1.29, "IQ2_S": 0.94, "Q2_K": 1.0,
            "IQ3_XXS": 0.48, "Q3_K": 0.29, "IQ3_S": 0.29, "KT2": 1.01, "KT3": 0.27, "MXFP4": 0.0},
    "w2": {"IQ1_S": 3.33, "IQ1_M": 2.79, "IQ2_XXS": 1.65, "IQ2_XS": 1.27, "IQ2_S": 0.94, "Q2_K": 1.0,
           "IQ3_XXS": 0.46, "Q3_K": 0.30, "IQ3_S": 0.30, "KT2": 1.08, "KT3": 0.29, "MXFP4": 0.0},
}


def eps_table(levels: list[str], errs: dict, ratios: dict) -> np.ndarray:
    """eps[L, level] of one EXPERT = eps_w13(gate|up format) + eps_w2(down format) (small, additive)."""
    E = np.zeros((BU.N_LAYERS, len(levels)))
    for j, lv in enumerate(levels):
        pair = BU.LEVELS[lv]
        if pair is None:
            continue
        for L in range(BU.N_LAYERS):
            tot = 0.0
            for part, f in (("w13", pair[0]), ("w2", pair[1])):
                if f == "MXFP4":
                    continue
                if f in ("Q3_K",) and f in errs[L][part]:
                    tot += errs[L][part][f]                       # measured per layer
                else:
                    tot += errs[L][part]["Q2_K"] * ratios[part][f]  # per-layer Q2_K x pooled format ratio
            E[L, j] = tot
    return E


# ----------------------------------------------------------------------------- proxy
NORMS = ("layer", "model")


def energy(bank: dict, stat: str = "sum", norm: str = "layer") -> np.ndarray:
    """[L, B, E] share of each bucket's routed-expert statistic, summing to 1 per bucket.
    norm 'model': share of the whole model's total (dominated by super-expert layers: L20 e180 etc.);
    norm 'layer': share within the layer, each layer weighted 1/N_LAYERS (every layer's MoE output counts)."""
    s = bank[stat]
    if norm == "model":
        return s / np.maximum(s.sum(axis=(0, 2), keepdims=True), 1e-300)
    return s / np.maximum(s.sum(axis=2, keepdims=True), 1e-300) / s.shape[0]


def keep_mask(keep: dict, n_layers: int = BU.N_LAYERS) -> np.ndarray:
    m = np.zeros((n_layers, BU.N_EXPERTS), bool)
    for L in range(n_layers):
        m[L, keep[str(L)]] = True
    return m


def prune_fraction(frac: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """P_b = energy fraction of bucket b in pruned experts. frac [L,B,E], kept [L,E] -> [B]."""
    return (frac * (~kept)[:, None, :]).sum(axis=(0, 2))


def quant_fraction(frac: np.ndarray, level_idx: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Q_b = sum over kept experts of eps(level) x energy fraction. level_idx [L,E] (-1 = pruned)."""
    e = np.where(level_idx >= 0, np.take_along_axis(eps, np.maximum(level_idx, 0), axis=1), 0.0)  # [L,E]
    return (frac * e[:, None, :]).sum(axis=(0, 2))


# ----------------------------------------------------------------------------- validation on measured arms
def _rank(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


def measured_arms(work: Path = BU.WORK) -> tuple[dict, dict]:
    a = json.loads((work / "s04" / "arbitration.json").read_text())["summaries"]
    keeps = {}
    for arm in a:
        p = work / "s04" / "masks" / f"{arm}.keep.json"
        if p.exists():
            keeps[arm] = json.loads(p.read_text())
    return a, keeps


def a192_level_idx(levels: list[str], keep: dict, work: Path = BU.WORK) -> np.ndarray:
    alloc = json.loads((work / "thor" / "A192" / "thor.json").read_text())["alloc"]
    idx = np.full((BU.N_LAYERS, BU.N_EXPERTS), -1)
    for L in range(BU.N_LAYERS):
        a = alloc[str(L)]
        lv = a["w13"] if a["w13"] == a["w2"] else f"{a['w13']}/{a['w2']}"
        idx[L, keep[str(L)]] = levels.index(lv)
    return idx


def cmd_validate(a) -> dict:
    bank = load_bank()
    bi = bucket_index(bank)
    summ, keeps = measured_arms()
    arms = [k for k in keeps if k in summ]
    res = {"arms": arms, "split": "screen (s04 arbitration, 18 rows)", "by_stat": {}}
    for stat, norm in [(st, nm) for st in STATS for nm in NORMS]:
        frac = energy(bank, stat, norm)
        P = {arm: prune_fraction(frac, keep_mask(keeps[arm])) for arm in arms}
        per_b = {}
        for b in GUARDED:
            x = [P[arm][bi[b]] for arm in arms]
            y = [summ[arm]["by_bucket"][b]["kl32"]["mean"] for arm in arms]
            k = float(np.dot(x, y) / np.dot(x, x))
            pred = np.array(x) * k
            per_b[b] = {"spearman": spearman(x, y), "kappa": k,
                        "r2_origin": float(1 - ((np.array(y) - pred) ** 2).sum() / ((np.array(y) - np.mean(y)) ** 2).sum())}
        xs = [P[arm][bi[b]] for arm in arms for b in GUARDED]
        ys = [summ[arm]["by_bucket"][b]["kl32"]["mean"] for arm in arms for b in GUARDED]
        ov = [summ[arm]["overall"]["kl32"]["mean"] for arm in arms]
        po = [np.mean([P[arm][bi[b]] for b in GUARDED]) for arm in arms]
        # the question that matters for the solver: WITHIN a bucket, does the proxy rank the arms?
        res["by_stat"][f"{stat}/{norm}"] = {"per_bucket": per_b, "pooled_spearman": spearman(xs, ys),
                                "overall_spearman": spearman(po, ov),
                                "median_within_bucket_spearman": float(np.median([v["spearman"] for v in per_b.values()]))}
    # quant exchange rate from the one measured pair (confirm split): thorA (Q2_K/Q3_K A192) - mxfp4_A
    fin = json.loads((BU.WORK / "s10" / "final" / "results.json").read_text())["summaries"]
    levels = BU.ladder("cuda")
    eps = eps_table(levels, s07_errors(), _ratios(a))
    keep = json.loads((BU.WORK / "s04" / "keepset.json").read_text())
    keep = keep.get("keep", keep)
    stat = f"{a.stat}/{a.norm}"
    frac = energy(bank, a.stat, a.norm)
    Q = quant_fraction(frac, a192_level_idx(levels, keep), eps)
    P = prune_fraction(frac, keep_mask(keep))
    kap = res["by_stat"][stat]["per_bucket"]
    gam = {}
    for b in GUARDED:
        d = fin["thorA"]["by_bucket"][b]["kl32"]["mean"] - fin["mxfp4_A"]["by_bucket"][b]["kl32"]["mean"]
        gam[b] = {"d_kl_measured": d, "Q": float(Q[bi[b]]), "P": float(P[bi[b]]),
                  "gamma": float(d / (kap[b]["kappa"] * Q[bi[b]])) if Q[bi[b]] > 0 else None,
                  "kl_mxfp4A_confirm": fin["mxfp4_A"]["by_bucket"][b]["kl32"]["mean"],
                  "pred_prune_kl": float(kap[b]["kappa"] * P[bi[b]])}
    g = [v["gamma"] for v in gam.values() if v["gamma"] is not None]
    res["quant"] = {"stat": stat, "per_bucket": gam, "gamma_median": float(np.median(g)),
                    "note": "ONE measured quant pair (thorA vs mxfp4_A); gamma is an exchange rate, not a law"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validate.json").write_text(json.dumps(res, indent=1))
    for st, v in res["by_stat"].items():
        print(f"{st:10s}  pooled rho {v['pooled_spearman']:+.3f}  overall rho {v['overall_spearman']:+.3f}  "
              f"within-bucket median rho {v['median_within_bucket_spearman']:+.3f}  "
              + " ".join(f"{b[:5]}:{x['spearman']:+.2f}" for b, x in v["per_bucket"].items()))
    print(f"gamma ({stat}) per bucket: " + " ".join(f"{b[:5]}:{v['gamma']:.2f}" for b, v in gam.items())
          + f"  median {res['quant']['gamma_median']:.2f}")
    return res


def _ratios(a) -> dict:
    p = Path(getattr(a, "qerr", OUT / "qerr.json"))
    return format_ratios(p) if p.exists() else SMOKE_RATIOS


def guards(work: Path = BU.WORK) -> tuple[np.ndarray, np.ndarray]:
    """REUSED s04 guards: super-expert candidates (s04/candidates.json guards, from the banked per-expert max
    down_proj output fmax; 77 experts) and position-protect entries (s04/position_protect.json, 1,618 entries).
    Returns (never_prune [L,E], pin_source [L,E]): super-experts are pinned at the source level (MXFP4)."""
    never = np.zeros((BU.N_LAYERS, BU.N_EXPERTS), bool)
    pin = np.zeros_like(never)
    c = json.loads((work / "s04" / "candidates.json").read_text())["guards"]
    for L, es in c["super_expert_candidates"].items():
        pin[int(L), es] = True
    pp = json.loads((work / "s04" / "position_protect.json").read_text())["protect"]
    for L, es in pp.items():
        never[int(L), es] = True
    return never | pin, pin


def anchor_keep(work: Path = BU.WORK, name: str = "a192") -> dict | None:
    """REUSED keep-set used as the anchor of the 0-bit side: experts of the anchor are kept first (in proxy
    order) before any other expert, so every count >= 192 is a SUPERSET of a measured mask."""
    if name == "none":
        return None
    if name == "a192":
        k = json.loads((work / "s04" / "keepset.json").read_text())
        return k.get("keep", k)
    return json.loads(Path(name).read_text()).get("keep")


# ----------------------------------------------------------------------------- allocation model
class Model:
    """everything the allocator needs, in [L, ...] arrays."""

    def __init__(self, bank: dict, levels: list[str], eps: np.ndarray, kappa: dict, gamma: float,
                 stat: str = "sum", norm: str = "layer", weights: dict | None = None, rho: float = 1.0,
                 eps_power: float = 1.0, anchor: dict | None = None, never: np.ndarray | None = None,
                 pin: np.ndarray | None = None, runtime: str = "cuda"):
        self.levels = levels
        self.runtime = runtime
        self.tread = np.array([BU.level_read_seconds(lv, runtime) for lv in levels])   # s per expert read
        self.anchor = None
        if anchor is not None:
            self.anchor = np.zeros((BU.N_LAYERS, BU.N_EXPERTS), bool)
            for L in range(BU.N_LAYERS):
                self.anchor[L, anchor[str(L)]] = True
        self.never = never if never is not None else np.zeros((BU.N_LAYERS, BU.N_EXPERTS), bool)
        self.pin = pin if pin is not None else np.zeros((BU.N_LAYERS, BU.N_EXPERTS), bool)
        eps = eps ** eps_power
        self.bytes = np.array([BU.level_bytes(lv) for lv in levels], np.float64)
        self.router = BU.router_bytes_per_expert()
        bi = bucket_index(bank)
        self.bucket_names = list(GUARDED)
        self.bidx = [bi[b] for b in GUARDED]
        frac = energy(bank, stat, norm)[:, self.bidx, :]                         # [L, B, E]
        k = np.array([kappa[b] for b in GUARDED])
        self.kappa = k
        self.w = np.array([(weights or {}).get(b, 1.0) for b in GUARDED])
        self.qw = 1.0            # quality weight in the objective; the speed-first variant sets it ~0
        # per (L, E, level) predicted kl contribution per bucket: [L, E, nlev, B]
        pr = rho * frac.transpose(0, 2, 1)                                # pruned: lose the energy
        qu = gamma * frac.transpose(0, 2, 1)[:, :, None, :] * eps[:, None, :, None]
        self.cost = qu.copy()
        self.cost[:, :, 0, :] = pr                                        # level 0 = PRUNED
        self.cost *= k[None, None, None, :]
        # decode: routed share of each expert (teacher routing); pruned experts' share re-routes pro rata
        cnt = bank["cnt"].sum(axis=1)                                     # [L, E]
        self.usage = cnt / np.maximum(cnt.sum(axis=1, keepdims=True), 1)  # sums to 1 per layer
        self.mem = self.bytes[None, None, :] + np.where(np.arange(len(levels)) == 0, 0, self.router)[None, None, :]
        assert levels[0] == "PRUNED"
        # guards as infinite cost: never-prune experts cannot take level 0; pinned experts only the source level
        big = 1e6
        self.pen = np.zeros(self.cost.shape[:3])                         # [L, E, nlev], objective only
        self.pen[:, :, 0] += np.where(self.never, big, 0.0)
        if BU.SOURCE in levels:
            other = np.ones(len(levels), bool)
            other[levels.index(BU.SOURCE)] = False
            self.pen += (self.pin[:, :, None] & other[None, None, :]) * big

    def evaluate(self, idx: np.ndarray) -> dict:
        """idx [L, E] level indices (0 = pruned)."""
        L = np.arange(idx.shape[0])[:, None]
        E = np.arange(idx.shape[1])[None, :]
        c = self.cost[L, E, idx, :].sum(axis=(0, 1))                      # [B] predicted kl
        viol = int((self.pen[L, E, idx] > 0).sum())
        mem = float(self.mem[0, 0, :][idx].sum())
        kept = idx > 0
        u = self.usage * kept
        u = u / np.maximum(u.sum(axis=1, keepdims=True), 1e-30)           # re-routed shares
        dec = float((u * self.bytes[idx]).sum() * BU.TOPK)
        t = float((u * self.tread[idx]).sum() * BU.TOPK)
        return {"pred_kl": dict(zip(self.bucket_names, map(float, c))), "pred_kl_weighted": float((self.w * c).sum() / self.w.sum()),
                "resident_bytes": mem, "decode_expert_bytes_per_token": dec, "decode_expert_ms_per_token": 1e3 * t,
                "guard_violations": viol, "kept_per_layer": kept.sum(axis=1).tolist(), "avg_bpw_kept": float(
                    8 * self.bytes[idx].sum() / max(kept.sum(), 1) / BU.PARAMS_PER_EXPERT)}


def _choice_free(M: Model, lam_mem, mu, lam_speed, allowed, floor):
    """per expert argmin of the Lagrangian, then enforce the per-layer kept floor by un-pruning the cheapest."""
    wb = (M.qw * M.w + mu)[None, None, None, :]
    obj = (M.cost * wb).sum(-1) + M.pen + lam_mem * M.mem + lam_speed * M.usage[:, :, None] * 1e3 * M.tread[None, None, :] * BU.TOPK
    obj = np.where(allowed[None, None, :], obj, np.inf)
    idx = obj.argmin(axis=2)
    for L in range(idx.shape[0]):
        k = int((idx[L] > 0).sum())
        if k < floor:
            o = obj[L].copy()
            o[:, 0] = np.inf
            best = o.argmin(axis=1)
            regret = o[np.arange(o.shape[0]), best] - obj[L, np.arange(o.shape[0]), 0]
            cand = np.where(idx[L] == 0)[0]
            pick = cand[np.argsort(regret[cand])[: floor - k]]
            idx[L, pick] = best[pick]
    return idx


def _layer_options(M: Model, L: int, counts, allowed, wb, lam_speed, pool_levels=None):
    """layer granularity: options (count n, level l [, hi level, n_hi]) for layer L. Experts kept by the
    per-layer pruning regret (cheapest to prune first), hi pool = most sensitive kept experts."""
    pc = (M.cost[L, :, 0, :] * wb).sum(-1)                              # cost of pruning each expert
    key = pc + np.where(M.never[L], 1e12, 0.0)                           # guards first, always kept
    if M.anchor is not None:
        key = key + np.where(M.anchor[L], 1e9, 0.0)                       # then the anchor mask
    order = np.argsort(-key)                                              # keep the most costly to prune
    opts = []
    lv_ok = [j for j in range(1, len(M.levels)) if allowed[j]]
    qcost = (M.cost[L, :, :, :] * wb).sum(-1)                           # [E, nlev]
    for n in counts:
        keep = order[:n]
        pruned = order[n:]
        base = pc[pruned].sum()
        uk = M.usage[L, keep] / max(M.usage[L, keep].sum(), 1e-30)
        if pool_levels is None:
            pinned = keep[M.pin[L, keep]]
            rest = keep[~M.pin[L, keep]]
            js = M.levels.index(BU.SOURCE) if BU.SOURCE in M.levels else None
            for j in lv_ok:
                if js is None or not len(pinned):
                    c = base + qcost[keep, j].sum()
                    mem = n * (M.bytes[j] + M.router)
                    dec = BU.TOPK * 1e3 * M.tread[j]
                    opts.append((c + lam_speed * dec, mem, dec, n, j, j, 0, keep[:0], keep))
                else:     # super-experts pinned at the source level: a two-level layer (source pool of size k)
                    c = base + qcost[rest, j].sum() + qcost[pinned, js].sum()
                    mem = n * M.router + len(rest) * M.bytes[j] + len(pinned) * M.bytes[js]
                    dec = BU.TOPK * 1e3 * float((uk * np.where(M.pin[L, keep], M.tread[js], M.tread[j])).sum())
                    opts.append((c + lam_speed * dec, mem, dec, n, j, js, len(pinned), pinned, keep))
        else:
            for jl in lv_ok:
                for jh in lv_ok:
                    if M.bytes[jh] <= M.bytes[jl]:
                        continue
                    # hi pool: kept experts with the largest quant-cost reduction per byte
                    gain = qcost[keep, jl] - qcost[keep, jh]
                    o = np.argsort(-gain)
                    for nh in pool_levels:
                        if nh >= n:
                            continue
                        hi = np.zeros(n, bool)
                        hi[o[:nh]] = True
                        c = base + qcost[keep, jl][~hi].sum() + qcost[keep, jh][hi].sum()
                        mem = n * M.router + nh * M.bytes[jh] + (n - nh) * M.bytes[jl]
                        dec = BU.TOPK * 1e3 * float((uk * np.where(hi, M.tread[jh], M.tread[jl])).sum())
                        opts.append((c + lam_speed * dec, mem, dec, n, jl, jh, nh, keep[o[:nh]] if nh else keep[:0], keep))
    return opts


def solve(M: Model, budget: float, *, granularity: str, runtime: str, floor: int = 192, lam_speed: float = 0.0,
          caps: dict | None = None, counts=None, uniform_count: int | None = None, iters: int = 60) -> dict:
    allowed = np.array([lv in BU.ladder(runtime) for lv in M.levels])
    allowed[0] = True
    mu = np.zeros(len(M.bucket_names))
    cap = np.array([(caps or {}).get(b, np.inf) for b in M.bucket_names])
    if counts is None:
        counts = [uniform_count] if uniform_count else list(range(floor, BU.N_EXPERTS + 1, 32))
    best = None
    for it in range(iters if np.isfinite(cap).any() else 1):
        wb = (M.qw * M.w + mu)[None, :]
        if granularity == "free":
            lo, hi = 0.0, 1e-6
            while M.evaluate(_choice_free(M, hi, mu, lam_speed, allowed, floor))["resident_bytes"] > budget:
                hi *= 4
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if M.evaluate(_choice_free(M, mid, mu, lam_speed, allowed, floor))["resident_bytes"] > budget:
                    lo = mid
                else:
                    hi = mid
            idx = _choice_free(M, hi, mu, lam_speed, allowed, floor)
            detail = None
        else:
            pools = [0, 16, 32, 48, 64, 96, 128] if granularity == "two_pool" else None
            opts = [_layer_options(M, L, counts, allowed, wb, lam_speed, pools) for L in range(BU.N_LAYERS)]
            idx, detail = _mck_layers(M, opts, budget, granularity)
        ev = M.evaluate(idx)
        c = np.array([ev["pred_kl"][b] for b in M.bucket_names])
        feas = ev["resident_bytes"] <= budget and bool((c <= cap * (1 + 1e-9)).all())
        score = ev["pred_kl_weighted"]
        if feas and (best is None or score < best[0]):
            best = (score, idx.copy(), ev, detail)
        if not np.isfinite(cap).any():
            break
        step = 2.0 / (1 + it)
        mu = np.maximum(0.0, mu + step * np.where(np.isfinite(cap), (c - cap) / np.where(np.isfinite(cap), cap, 1), 0.0))
    if best is None:
        return {"feasible": False, "last": ev, "mu": mu.tolist()}
    return {"feasible": True, "idx": best[1], "eval": best[2], "detail": best[3], "mu": mu.tolist()}


def _mck_layers(M: Model, opts: list, budget: float, granularity: str):
    """multiple-choice knapsack over layers (one option per layer) by Lagrangian bisection on bytes, then a
    greedy repair to use any leftover budget (convex hull walk)."""
    def pick(lam):
        return [min(range(len(o)), key=lambda i: o[i][0] + lam * o[i][1]) for o in opts]

    def mem(ch):
        return sum(opts[L][i][1] for L, i in enumerate(ch))
    lo, hi = 0.0, 1e-9
    while mem(pick(hi)) > budget:
        hi *= 4
        if hi > 1e6:
            raise SystemExit("no option set fits the budget")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mem(pick(mid)) > budget:
            lo = mid
        else:
            hi = mid
    ch = pick(hi)
    # greedy repair: best cost decrease per extra byte, while it fits
    improved = True
    while improved:
        improved = False
        left = budget - mem(ch)
        best = None
        for L, o in enumerate(opts):
            c0, m0 = o[ch[L]][0], o[ch[L]][1]
            for i, x in enumerate(o):
                dm = x[1] - m0
                if x[0] < c0 and dm <= left:
                    r = (c0 - x[0]) / max(dm, 1.0)
                    if best is None or r > best[0]:
                        best = (r, L, i)
        if best:
            ch[best[1]] = best[2]
            improved = True
    idx = np.zeros((BU.N_LAYERS, BU.N_EXPERTS), int)
    detail = []
    for L, i in enumerate(ch):
        x = opts[L][i]
        if granularity == "layer":
            _, _, _, n, j, js, npin, pinned, keep = x
            idx[L, keep] = j
            idx[L, pinned] = js
            detail.append({"layer": L, "n_keep": int(n), "level": M.levels[j], "n_pinned_source": int(npin)})
        else:
            _, _, _, n, jl, jh, nh, hiset, keep = x
            idx[L, keep] = jl
            idx[L, hiset] = jh
            detail.append({"layer": L, "n_keep": int(n), "lo": M.levels[jl], "hi": M.levels[jh], "n_hi": int(nh)})
    return idx, detail


# ----------------------------------------------------------------------------- CLI
def build_model(a) -> tuple[Model, dict]:
    bank = load_bank()
    val = json.loads((OUT / "validate.json").read_text()) if (OUT / "validate.json").exists() else cmd_validate(a)
    if val["quant"]["stat"] != f"{a.stat}/{a.norm}":
        val = cmd_validate(a)
    kappa = {b: v["kappa"] for b, v in val["by_stat"][f"{a.stat}/{a.norm}"]["per_bucket"].items()}
    gamma = a.gamma if a.gamma is not None else val["quant"]["gamma_median"]
    levels = BU.ladder(a.runtime) if a.runtime != "any" else sorted(BU.LEVELS, key=BU.level_bytes)
    eps = eps_table(levels, s07_errors(), _ratios(a))
    w = json.loads(a.weights) if a.weights else None
    never, pin = guards() if a.guards else (None, None)
    if not a.pin_super:
        pin = None
    M = Model(bank, levels, eps, kappa, gamma, stat=a.stat, norm=a.norm, weights=w, rho=a.rho,
              eps_power=a.eps_power, anchor=anchor_keep(name=a.anchor), never=never, pin=pin, runtime=a.runtime)
    return M, {"kappa": kappa, "gamma": gamma, "eps_power": a.eps_power, "anchor": a.anchor, "guards": a.guards,
               "pin_super": a.pin_super, "stat": f"{a.stat}/{a.norm}"}


def reference_points(M: Model, runtime: str) -> dict:
    """predictions for the shipped A192 and the uniform iso-byte points (budget.py), on the same proxy."""
    keep = json.loads((BU.WORK / "s04" / "keepset.json").read_text())
    keep = keep.get("keep", keep)
    out = {}
    if all(lv in M.levels for lv in ("Q2_K", "Q3_K", "Q2_K/Q3_K")):
        i = a192_level_idx(M.levels, keep)
        out["A192_shipped"] = M.evaluate(np.where(i < 0, 0, i))        # -1 (pruned) -> level 0 = PRUNED
    B = BU.iso_budget_a192()
    wb = M.w[None, :]
    for n in (384, 320, 288, 256, 224, 192):
        u = BU.uniform_point(n, B, runtime)
        if not u["fits"]:
            out[f"uniform_{n}"] = {"fits": False, "max_bpw": u["max_bpw_continuous"]}
            continue
        idx = np.zeros((BU.N_LAYERS, BU.N_EXPERTS), int)
        lo, hi = M.levels.index(u["lo"]), (M.levels.index(u["hi"]) if u["hi"] else None)
        # which layers get the higher level: the ones with the largest quant-cost reduction
        gains = []
        for L in range(BU.N_LAYERS):
            pc = (M.cost[L, :, 0, :] * wb).sum(-1) + np.where(M.never[L], 1e12, 0.0)
            if M.anchor is not None:
                pc = pc + np.where(M.anchor[L], 1e9, 0.0)
            keep_L = np.argsort(-pc)[:n]
            idx[L, keep_L] = lo
            if hi is not None:
                q = (M.cost[L, keep_L, :, :] * wb).sum(-1)
                gains.append((q[:, lo].sum() - q[:, hi].sum(), L, keep_L))
        for g, L, keep_L in sorted(gains, key=lambda t: -t[0])[: u["layers_hi"]]:
            idx[L, keep_L] = hi
        ev = M.evaluate(idx)
        ev["spec"] = {k: u[k] for k in ("lo", "hi", "layers_hi", "avg_bpw")}
        out[f"uniform_{n}"] = ev
    return out


def save_alloc(name: str, M: Model, res: dict, meta: dict) -> Path:
    idx = res["idx"]
    alloc = {str(L): {"keep": np.where(idx[L] > 0)[0].tolist(),
                      "level": {str(e): M.levels[idx[L, e]] for e in np.where(idx[L] > 0)[0]}}
             for L in range(BU.N_LAYERS)}
    body = {"name": name, "meta": meta, "eval": res["eval"], "layers": res.get("detail"), "alloc": alloc}
    s = json.dumps(body, sort_keys=True)
    body["sha256"] = hashlib.sha256(s.encode()).hexdigest()
    p = OUT / f"alloc_{name}.json"
    p.write_text(json.dumps(body, indent=1))
    return p


def _fmt(ev: dict) -> str:
    k = ev["pred_kl"]
    return (f"pred kl(w) {ev['pred_kl_weighted']:.3f} | " + " ".join(f"{b[:4]} {k[b]:.2f}" for b in GUARDED) +
            f" | {ev['resident_bytes']/BU.GiB:.2f} GiB, decode-exp {ev['decode_expert_bytes_per_token']/1e9:.2f} GB/tok"
            f" {ev['decode_expert_ms_per_token']:.1f} ms,"
            f" kept {min(ev['kept_per_layer'])}-{max(ev['kept_per_layer'])}, {ev['avg_bpw_kept']:.2f} bpw")


def cmd_solve(a, M=None, cal=None) -> dict:
    if M is None:
        M, cal = build_model(a)
    B = a.budget_bytes or BU.iso_budget_a192()
    refs = reference_points(M, a.runtime)
    caps = None
    if a.caps == "a192" and "A192_shipped" in refs:
        caps = refs["A192_shipped"]["pred_kl"]
    elif a.caps == "a192_ml" and "A192_shipped" in refs:   # A192 everywhere, multilingual at the random-arm level
        caps = dict(refs["A192_shipped"]["pred_kl"])
        caps["multilingual"] = a.ml_cap
    res = solve(M, B, granularity=a.granularity, runtime=a.runtime, floor=a.floor, lam_speed=a.lam_speed,
                caps=caps, uniform_count=a.uniform_count)
    if not res["feasible"]:
        print(f"{a.name}: infeasible under caps ({a.caps}); last: {_fmt(res['last'])}")
        return res
    meta = {"runtime": a.runtime, "granularity": a.granularity, "budget_bytes": B, "floor": a.floor,
            "lam_speed": a.lam_speed, "caps": caps, "stat": a.stat, "calibration": cal,
            "proxy": "EXTRAPOLATED ranking proxy; see ISOBYTE_SWEEP.md section 4"}
    p = save_alloc(a.name, M, res, meta)
    print(f"{a.name:24s} {_fmt(res['eval'])}  -> {p.relative_to(REPO)}")
    return res


def cmd_sweep(a) -> None:
    """the candidate allocations of ISOBYTE_SWEEP.md section 3 (CPU, ~minutes)."""
    out = {}
    for rt in ("cuda", "gguf"):
        a.runtime = rt
        M, cal = build_model(a)
        refs = reference_points(M, rt)
        out[rt] = {"refs": refs, "calibration": cal}
        for k, ev in refs.items():
            print(f"[{rt}] {k:24s} " + (_fmt(ev) if "pred_kl" in ev else f"does not fit (max {ev['max_bpw']:.3f} bpw)"))
        runs = [("layer", None, 0.0, "a192"), ("two_pool", None, 0.0, "a192"), ("free", None, 0.0, "a192")]
        if rt == "gguf":
            runs = [("layer", n, 0.0, "a192") for n in (192, 224, 256)] + [("two_pool", 224, 0.0, "a192")]
        for gran, uc, ls, caps in runs:
            a.granularity, a.uniform_count, a.lam_speed, a.caps = gran, uc, ls, caps
            a.name = f"{rt}_{gran}" + (f"_{uc}" if uc else "")
            r = cmd_solve(a, M, cal)
            out[rt][a.name] = r.get("eval") if r.get("feasible") else {"infeasible": True}
        # speed-weighted: minimise decode bytes subject to the quality of the best quality-only point
        a.granularity, a.uniform_count, a.caps = ("layer", None, "a192") if rt == "cuda" else ("layer", 224, "a192")
        # (1) a soft speed weight on the quality objective; (2) SPEED-FIRST: minimise expert decode ms/token
        #     subject to every guarded bucket predicted no worse than A192 (caps), quality weight ~0
        for ls, qw, tag in ((0.02, 1.0, "speedw"), (1.0, 1e-3, "speedfirst")):
            M.qw = qw
            a.lam_speed = ls                 # pred-kl units per ms of expert decode per token
            a.name = f"{rt}_{tag}"
            r = cmd_solve(a, M, cal)
            out[rt][a.name] = r.get("eval") if r.get("feasible") else {"infeasible": True}
        M.qw = 1.0
    (OUT / "sweep.json").write_text(json.dumps(out, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("validate", "solve", "sweep"):
        p = sp.add_parser(name)
        p.add_argument("--stat", choices=STATS, default="sum")
        p.add_argument("--norm", choices=NORMS, default="layer")
        p.add_argument("--qerr", default=str(OUT / "qerr.json"))
        p.add_argument("--runtime", choices=("cuda", "gguf", "any"), default="cuda")
        p.add_argument("--granularity", choices=("layer", "two_pool", "free"), default="layer")
        p.add_argument("--uniform-count", type=int, default=None)
        p.add_argument("--floor", type=int, default=192)
        p.add_argument("--lam-speed", type=float, default=0.0)
        p.add_argument("--caps", choices=("none", "a192", "a192_ml"), default="a192")
        p.add_argument("--ml-cap", type=float, default=0.89)
        p.add_argument("--gamma", type=float, default=None)
        p.add_argument("--rho", type=float, default=1.0)
        p.add_argument("--weights", default=None, help='JSON {bucket: weight}, default 1 each')
        p.add_argument("--budget-bytes", type=float, default=None)
        p.add_argument("--name", default="solve")
        p.add_argument("--eps-power", type=float, default=1.0,
                       help="kl ~ eps^p: 1 = error energy (default), 0.5 = error amplitude; the GPU probe decides")
        p.add_argument("--anchor", default="a192", help="a192 | none | path to a keep json (e.g. an E2 mask)")
        p.add_argument("--guards", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--pin-super", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args(argv)
    {"validate": cmd_validate, "solve": cmd_solve, "sweep": cmd_sweep}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
