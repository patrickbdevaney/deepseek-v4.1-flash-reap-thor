#!/usr/bin/env python3
"""S5 solver: (expert, level) allocation at <= the K288 ledger cap with per-bucket predicted-kl caps. Gates:
docs/S5_GATES.md, ops/s5/gates.s5.json (registered first). CPU, numpy only.

  min  sum_b w_b kl_b      s.t.  sum bytes <= cap ;  kl_b <= cap_b ;  K_L in [klo_L, khi_L] ;  forced experts resident
  kl_b = kappa_b * sum over experts of share[L,b,e] * (1 if pruned else gamma * eps[L, level])
Lagrangian: lambda on bytes (bisection), mu_b on the bucket caps (projected subgradient); for fixed (lambda, mu) the
problem separates per expert and, with the per-layer count range, is solved exactly by taking the experts with the
largest (prune cost - best kept cost). Leftover bytes go to the best d(objective)/d(byte) upgrades. The dual bound
from the same multipliers gives the optimality gap (SG5). The proxy is a seed; S2-lite decides K.

  selftest                                    SG6: brute force on random small instances
  solve --k 288 --out A.json [--cap B] [--mix-check]
  sweep --out-dir DIR [--ks 256 288 312]      one alloc per K + the tie rule + gate table
"""
from __future__ import annotations

import argparse, hashlib, itertools, json, os, sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "cuda" / "tools" / "d2"))
from ops.lib import drift, keepset  # noqa: E402

WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
GATES = json.load(open(REPO / "ops" / "s5" / "gates.s5.json"))
CAP = int(GATES["expert_bytes_cap"])
LEVELS = ["PRUNED", "IQ1_M", "IQ2_XXS", "IQ2_XS", "Q2_K", "Q3_K", "MXFP4"]
LMX = LEVELS.index("MXFP4")
KAPPA_MAP = {"s1:toolcall": "agentic", "s1:multilingual": "multilingual", "s1:longsession": "general",
             "s1:knowledge": "general", "s1:general": "general", "old:longctx": "general"}
N_L, N_E = 40, 384


def level_bytes() -> np.ndarray:
    from ops.s5 import quant as Q
    return np.array([0] + [Q.expert_bytes(lv) for lv in LEVELS[1:]], np.int64)


# ------------------------------------------------------------------------------------------------ generic core
def choose(cost, w, lam, byt, forced, klo, khi, pin):
    """exact minimiser of the separable Lagrangian. cost [L,E,nl,B]; w [B] (objective weight + mu); forced [L,E];
    pin [L,E] = must be MXFP4. -> idx [L,E], lagrangian value (without the -lam*cap, -mu*capb constants)"""
    ob = cost @ w + lam * byt[None, None, :]
    ob = np.where(pin[:, :, None] & (np.arange(ob.shape[2])[None, None, :] != ob.shape[2] - 1), np.inf, ob)
    kept_l = ob[:, :, 1:].argmin(2) + 1
    kv = np.take_along_axis(ob, kept_l[:, :, None], 2)[:, :, 0]
    pv = ob[:, :, 0]
    idx = np.zeros(kept_l.shape, int)
    val = 0.0
    for L in range(idx.shape[0]):
        gain = pv[L] - kv[L]                                        # > 0: keeping is cheaper
        gain = np.where(forced[L] | pin[L], np.inf, gain)
        o = np.argsort(-gain, kind="stable")
        k = int(np.clip((gain > 0).sum(), klo[L], khi[L]))
        kk = o[:k]
        idx[L, kk] = kept_l[L, kk]
        pr = np.ones(idx.shape[1], bool); pr[kk] = False
        val += kv[L, kk].sum() + pv[L, pr].sum()
    return idx, val


def evaluate(cost, idx):
    L, E = np.indices(idx.shape)
    return cost[L, E, idx].sum((0, 1))


def polish(cost, w, byt, cap, capb, idx, forced, pin, klo, khi, short=48, rounds=400):
    """deterministic local search on the integer allocation: best single move, else best pair of moves (distinct cells),
    by (cap violation, objective) lexicographically. Byte cap, per-layer count range, forced and pinned cells always hold.
    Pairs come from the `short` best single moves of each byte sign, all of them when the instance is small."""
    idx = idx.copy()
    nL, nE, nJ, _ = cost.shape
    fin = np.isfinite(capb)
    kl = evaluate(cost, idx)
    Lg, Eg = np.indices((nL, nE))

    def score(K):                                                     # K [..., B] -> (violation, objective)
        v = np.where(fin, np.maximum(0.0, (K - np.where(fin, capb, 0)) / np.maximum(np.where(fin, capb, 1), 1e-12)), 0.0).sum(-1)
        return np.where(v < 1e-9, 0.0, v), K @ w
    for _ in range(rounds):
        cur = score(kl)
        left = cap - byt[idx].sum()
        cnt = (idx > 0).sum(1)
        c0 = cost[Lg, Eg, idx]                                        # [L,E,B]
        d = cost - c0[:, :, None, :]                                  # [L,E,J,B]
        db = byt[None, None, :] - byt[idx][:, :, None]                # [L,E,J]
        dk = (np.arange(nJ)[None, None, :] > 0).astype(int) - (idx > 0)[:, :, None].astype(int)
        ok = np.ones((nL, nE, nJ), bool)
        ok[Lg, Eg, idx] = False
        ok[:, :, 0] &= ~forced
        ok &= ~pin[:, :, None]
        V, O = score(kl + d)
        cntok = (cnt[:, None, None] + dk >= klo[:, None, None]) & (cnt[:, None, None] + dk <= khi[:, None, None])
        one = ok & cntok & (db <= left + 1e-9)
        best = None
        if one.any():
            key = np.where(one, V * 1e6 + O, np.inf)
            i = int(key.argmin()); m = np.unravel_index(i, key.shape)
            best = (float(V[m]), float(O[m]), [m])
        if best is None or not _better(best[:2], cur):
            best = None
            cells = []
            for sgn in (db < 0, db >= 0):
                cand = np.argwhere(ok & sgn)
                sc = (V * 1e6 + O)[tuple(cand.T)]
                cells.append([tuple(x) for x in cand[np.argsort(sc, kind="stable")[:short if len(cand) > 400 else None]]])
            dn, up = cells
            if dn and up:
                A = np.array(dn); Bq = np.array(up)
                dA, dB = d[tuple(A.T)], d[tuple(Bq.T)]
                bA, bB = db[tuple(A.T)], db[tuple(Bq.T)]
                tot = bA[:, None] + bB[None, :]
                same = (A[:, None, 0] == Bq[None, :, 0]) & (A[:, None, 1] == Bq[None, :, 1])
                kA_, kB_ = dk[tuple(A.T)], dk[tuple(Bq.T)]
                lA, lB = A[:, 0], Bq[:, 0]
                feas = (~same) & (tot <= left + 1e-9)
                sl = lA[:, None] == lB[None, :]
                na, nb_ = cnt[lA][:, None] + kA_[:, None], cnt[lB][None, :] + kB_[None, :]
                inter = cnt[lA][:, None] + kA_[:, None] + kB_[None, :]
                feas &= np.where(sl, (inter >= klo[lA][:, None]) & (inter <= khi[lA][:, None]),
                                 (na >= klo[lA][:, None]) & (na <= khi[lA][:, None]) & (nb_ >= klo[lB][None, :]) & (nb_ <= khi[lB][None, :]))
                if feas.any():
                    V2, O2 = score(kl[None, None] + dA[:, None, :] + dB[None, :, :])
                    key = np.where(feas, V2 * 1e6 + O2, np.inf)
                    i, j = np.unravel_index(int(key.argmin()), key.shape)
                    if _better((float(V2[i, j]), float(O2[i, j])), cur):
                        best = (float(V2[i, j]), float(O2[i, j]), [dn[i], up[j]])
        if best is None or not _better(best[:2], cur):
            break
        for (l, e, j) in best[2]:
            idx[l, e] = j
        kl = evaluate(cost, idx)
    return idx


def _better(a, b):
    return a[0] < b[0] - 1e-9 or (a[0] <= b[0] + 1e-9 and a[1] < b[1] - 1e-12 * max(1.0, abs(b[1])))


def solve(cost, w, byt, cap, capb, forced, pin, klo, khi, iters=40):
    """-> dict(idx, kl [B], bytes, obj, dual, gap, feasible)"""
    byt = np.asarray(byt, np.float64)
    nb = cost.shape[3]
    forced = forced | pin
    mu = np.zeros(nb)
    best, dual, info, seen = None, -np.inf, {}, {}
    for it in range(iters):
        ww = w + mu
        lo, hi = 0.0, 1e-15
        B = lambda ix: int(byt[ix].sum())
        while B(choose(cost, ww, hi, byt, forced, klo, khi, pin)[0]) > cap:
            hi *= 4
            if hi > 1e3:
                return {"feasible": False, "why": "no allocation fits the byte cap"}
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if B(choose(cost, ww, mid, byt, forced, klo, khi, pin)[0]) > cap else (lo, mid)
        for lam in (lo, hi):
            ix, v = choose(cost, ww, lam, byt, forced, klo, khi, pin)
            dual = max(dual, v - lam * cap - float((mu * np.where(np.isfinite(capb), capb, 0)).sum()))
        idx = choose(cost, ww, hi, byt, forced, klo, khi, pin)[0]
        idx = repair(cost, ww, byt, cap, idx, pin)
        kl = evaluate(cost, idx)
        ok = bool((kl <= capb * (1 + 1e-9)).all())
        obj = float(w @ kl)
        if ok and (best is None or obj < best[0] - 1e-15):
            best = (obj, idx.copy(), kl)
        v_ = float(np.where(np.isfinite(capb), np.maximum(0.0, kl - np.where(np.isfinite(capb), capb, 0)), 0.0).sum())
        if len(seen) < 3 or v_ < max(seen):
            seen[v_] = idx.copy()
        info = {"last_kl": kl.tolist()}
        viol = np.where(np.isfinite(capb), (kl - np.where(np.isfinite(capb), capb, 0)) / np.maximum(np.where(np.isfinite(capb), capb, 1), 1e-12), -1.0)
        if not np.isfinite(capb).any() or ((mu == 0).all() and ok):
            break
        mu = np.maximum(0.0, mu + (4.0 / (1 + it)) * viol * max(w.max(), 1e-9))
    cands = ([best[1]] if best is not None else []) + [seen[k] for k in sorted(seen)[:3]]
    for c in cands:
        ix = polish(cost, w, byt, cap, capb, c, forced, pin, klo, khi)
        kl = evaluate(cost, ix)
        obj = float(w @ kl)
        if (kl <= capb * (1 + 1e-9)).all() and (best is None or obj < best[0] - 1e-15):
            best = (obj, ix, kl)
    if best is None:
        return {"feasible": False, "why": "bucket caps not met within the subgradient iterations", **info}
    obj, idx, kl = best
    return {"feasible": True, "idx": idx, "kl": kl, "obj": obj, "bytes": int(byt[idx].sum()), "dual": dual,
            "gap": (obj - dual) / max(abs(obj), 1e-30), "mu": mu.tolist()}


def repair(cost, ww, byt, cap, idx, pin):
    """spend leftover bytes: best objective decrease per byte over level upgrades of resident experts (K fixed)"""
    import heapq
    idx = idx.copy()
    left = cap - byt[idx].sum()
    ob = cost @ ww
    h = []

    def push(L, e):
        c = idx[L, e]
        if c == 0 or pin[L, e]:
            return
        for j in range(c + 1, ob.shape[2]):
            db, dc = byt[j] - byt[c], ob[L, e, c] - ob[L, e, j]
            if dc > 0 and db > 0:
                heapq.heappush(h, (-dc / db, L, e, c, j))
    for L in range(idx.shape[0]):
        for e in np.flatnonzero(idx[L] > 0):
            push(L, int(e))
    while h:
        r, L, e, c, j = heapq.heappop(h)
        if idx[L, e] != c or byt[j] - byt[c] > left:
            continue
        left -= byt[j] - byt[c]
        idx[L, e] = j
        push(L, e)
    return idx


def selftest(n=20, seed=0):
    """SG6: tiny instances against brute force (byte cap + one bucket cap + count range + forced + pinned)"""
    rng = np.random.default_rng(seed)
    worst, bad = 0.0, 0
    for t in range(n):
        nl, ne, nlev, nb = 2, 4, 3, 2
        cost = np.empty((nl, ne, nlev + 1, nb))
        share = rng.random((nl, ne, 1, nb)) ** 2
        eps = np.array([1.0] + sorted(rng.random(nlev) * 0.5, reverse=True))[None, None, :, None]
        eps[..., -1, :] = 0.0
        cost = share * eps
        byt = np.array([0, 3, 5, 9], np.float64)
        w = np.ones(nb)
        pin = np.zeros((nl, ne), bool); pin[0, 0] = t % 3 == 0
        forced = np.zeros((nl, ne), bool); forced[1, 1] = True
        klo, khi = np.full(nl, 2), np.full(nl, 4)
        cap = float(rng.integers(24, 50))
        # a bucket cap that binds in part of the instances: 1.2 x the unconstrained optimum's value
        u = solve(cost, w, byt, cap, np.full(nb, np.inf), forced, pin, klo, khi)
        capb = np.full(nb, np.inf)
        if t % 2 == 0 and u["feasible"]:
            capb[0] = u["kl"][0] * 0.98
        r = solve(cost, w, byt, cap, capb, forced, pin, klo, khi, iters=200)
        brute = None
        for flat in itertools.product(range(nlev + 1), repeat=nl * ne):
            ix = np.array(flat).reshape(nl, ne)
            k = (ix > 0).sum(1)
            if (k < klo).any() or (k > khi).any() or byt[ix].sum() > cap or (forced & (ix == 0)).any() or (pin & (ix != nlev)).any():
                continue
            kl = evaluate(cost, ix)
            if (kl > capb * (1 + 1e-9)).any():
                continue
            o = float(w @ kl)
            brute = o if brute is None else min(brute, o)
        if not r["feasible"]:
            if brute is not None:
                bad += 1; print(f"t{t}: solver infeasible, brute force {brute:.4f}")
            continue
        ix = r["idx"]
        viol = (byt[ix].sum() > cap or (r["kl"] > capb * (1 + 1e-9)).any() or (pin & (ix != nlev)).any()
                or (forced & (ix == 0)).any() or brute is None)
        g = (r["obj"] - brute) / brute if brute else 0.0
        within = r["obj"] - brute <= (r["obj"] - r["dual"]) + 1e-12      # never claims more than the duality gap
        worst = max(worst, g)
        if viol or not within or r["dual"] > brute + 1e-9:
            bad += 1; print(f"t{t}: FAIL viol {viol} obj {r['obj']:.4f} brute {brute:.4f} dual {r['dual']:.4f}")
    print(f"SG6 selftest: {n} instances, {bad} failures, worst excess over brute force {100 * worst:.2f}% "
          f"-> {'PASS' if not bad else 'FAIL'}")
    return bad == 0


# ------------------------------------------------------------------------------------------------ V4.1 instance
class Inst:
    def __init__(self):
        val = json.load(open(REPO / "ops/isobyte/out/validate.json"))
        self.stat = val["quant"]["stat"]
        assert self.stat == "sum/layer"
        kap = {b: v["kappa"] for b, v in val["by_stat"][self.stat]["per_bucket"].items()}
        self.gamma = val["quant"]["gamma_median"]
        S, names, fm = [], None, []
        self.s1_passes = json.load(open(WORK / "s1" / "bank" / "merged.json"))["passes"]
        self.s1sum = []
        for L in range(N_L):
            a = np.load(WORK / "s03" / "bank" / f"L{L}.npz"); b = np.load(WORK / "s1" / "bank" / f"L{L}.npz")
            nm = [f"old:{x}" for x in a["buckets"]] + [f"s1:{x}" for x in b["buckets"]]
            names = names or nm
            assert nm == names
            S.append(np.vstack([a["sum"], b["sum"]]))
            fm.append(np.maximum(a["fmax"], b["fmax"]))
            self.s1sum.append({str(x): b["sum"][i] for i, x in enumerate(b["buckets"])})
        S = np.stack(S)                                              # [L, B, E]
        self.buckets = names
        share = S / np.maximum(S.sum(2, keepdims=True), 1e-300) / N_L
        self.kappa = np.array([kap.get(n.split(":")[1]) if n.startswith("old:") and n.split(":")[1] in kap
                               else kap[KAPPA_MAP[n]] for n in names])
        self.byt = level_bytes()
        # 1214 SHIP: the per-layer quant-error proxy constants are the 1017 measurement (S5_ERR_JSON overrides)
        err = json.load(open(os.environ.get("S5_ERR_JSON", WORK / "s07" / "alloc.json")))["errors"]
        pm = json.load(open(REPO / "ops/isobyte/out/qerr.json"))["summary"]["pooled_median"]
        eps = np.zeros((N_L, len(LEVELS)))
        for L in range(N_L):
            for j, lv in enumerate(LEVELS):
                for part in ("w13", "w2"):
                    if lv in ("PRUNED", "MXFP4"):
                        continue
                    q = err[str(L)][part]
                    eps[L, j] += q[lv] if lv in q else q["Q2_K"] * pm[part][lv] / pm[part]["Q2_K"]
        self.eps = eps
        e = self.gamma * eps
        e[:, 0] = 1.0
        # [L, E, nlev, B]
        self.cost = share.transpose(0, 2, 1)[:, :, None, :] * e[:, None, :, None] * self.kappa[None, None, None, :]
        self.w = np.full(len(names), 1.0 / len(names))
        self.share = share
        # guards (SG2)
        sup = drift.super_expert_candidates(np.stack(fm))
        # 1214 SHIP (S5_NO_A192=1): no 1017 A192/s04 artefacts exist for a new checkpoint. Super-experts are pinned from
        # this checkpoint's own banks (same drift.super_expert_candidates rule; on 1017 it matches s04's 76/77), the
        # A192 keep-set is not forced and the A192-derived bucket caps are off (both shown non-binding at K=312 on 1017:
        # caps change nothing, dropping kA moves 0.4% of level assignments, obj 0.3155 -> 0.3146).
        self.no_a192 = os.environ.get("S5_NO_A192") == "1"
        self.pin = np.zeros((N_L, N_E), bool)
        if self.no_a192:
            self.pin = sup.copy()
        else:
            cand = json.load(open(WORK / "s04" / "candidates.json"))["guards"]["super_expert_candidates"]
            for L, es in cand.items():
                self.pin[int(L), es] = True
        self.sup_new = int((sup & ~self.pin).sum())                  # reported; S1 fmax may add candidates
        self.forced = sup.copy()
        pp = json.load(open(WORK / "s04" / "position_protect.json"))["protect"]   # 1214: from ops/drift_guard.py on its own pass
        kA = None if self.no_a192 else keepset.load(WORK / "s04" / "keepset.json")[0]
        self.kA = kA
        for L in range(N_L):
            self.forced[L, [int(x) for x in pp.get(str(L), [])]] = True
            if kA is not None:
                self.forced[L, kA[str(L)]] = True
            for b in ("toolcall", "multilingual"):
                self.forced[L, np.argsort(-self.s1sum[L][b], kind="stable")[:32]] = True
        self.klo_all = np.where(np.arange(N_L) >= 30, 256, 192)
        if self.no_a192:
            self.capb = np.full(len(names), np.inf)
            self.obj_a192 = float("nan")
            return
        # A192's own prediction: its per-layer types on its keep-set
        al = json.load(open(WORK / "thor" / "A192" / "thor.json"))["alloc"]
        c = np.zeros(len(names))
        for L in range(N_L):
            k = np.zeros(N_E, bool); k[kA[str(L)]] = True
            a = al[str(L)]
            ep = err[str(L)]["w13"][a["w13"]] + err[str(L)]["w2"][a["w2"]]
            c += (share[L] * np.where(k, self.gamma * ep, 1.0)[None, :]).sum(1) * self.kappa
        self.capb = c
        self.obj_a192 = float(self.w @ c)

    def hand_mix(self):
        """SG4: 2 MXFP4 / 4 Q2_K / 8 IQ2_XS / 110 IQ2_XXS / 164 IQ1_M per layer on the proxy's own ranking"""
        idx = np.zeros((N_L, N_E), int)
        pc = (self.cost[:, :, 0, :] @ self.w)
        for L in range(N_L):
            g = np.where(self.forced[L] | self.pin[L], 1e12, pc[L])
            o = np.argsort(-g, kind="stable")[:288]
            o = o[np.argsort(-np.where(self.pin[L, o], 1e12, pc[L, o]), kind="stable")]
            lv = [LMX] * 2 + [4] * 4 + [3] * 8 + [2] * 110 + [1] * 164
            idx[L, o] = lv
        return idx

    def solve(self, k, cap=CAP, adaptive=False):
        klo = self.klo_all if adaptive else np.full(N_L, k)
        khi = np.full(N_L, N_E) if adaptive else np.full(N_L, k)
        need = (self.forced | self.pin).sum(1)
        if (need > khi).any():
            return {"feasible": False, "why": f"forced experts {need.max()} > K={k}"}
        return solve(self.cost, self.w, self.byt, cap, self.capb, self.forced, self.pin, klo, khi)


def alloc_doc(I: Inst, r: dict, name: str, cap: int) -> dict:
    idx = r["idx"]
    al = {str(L): {"keep": np.flatnonzero(idx[L]).tolist(),
                   "level": {str(e): LEVELS[idx[L, e]] for e in np.flatnonzero(idx[L])}} for L in range(N_L)}
    d = {"name": name, "cap": cap, "bytes": r["bytes"], "obj": r["obj"], "dual": r["dual"], "gap": r["gap"],
         "kl_pred": dict(zip(I.buckets, map(float, r["kl"]))), "cap_per_bucket": dict(zip(I.buckets, map(float, I.capb))),
         "k_per_layer": (idx > 0).sum(1).tolist(), "gates_sha256": hashlib.sha256(open(REPO / "ops/s5/gates.s5.json", "rb").read()).hexdigest(),
         "level_counts": {lv: int((idx == j).sum()) for j, lv in enumerate(LEVELS) if j}, "alloc": al}
    d["sha256"] = hashlib.sha256(json.dumps(al, sort_keys=True).encode()).hexdigest()
    return d


def gates(I: Inst, r: dict, cap: int, klo) -> dict:
    idx, res = r["idx"], idx_res(I, r["idx"])
    k = (idx > 0).sum(1)
    sup_ok = bool((idx[I.pin] == LMX).all())
    return {"SG1_bytes": bool(r["bytes"] <= cap and r["bytes"] == int(I.byt[idx].sum())),
            "SG2_guards": bool(sup_ok and not (I.forced & (idx == 0)).any() and (k >= klo).all()
                               and max(len(np.unique(idx[L][idx[L] > 0])) for L in range(N_L)) <= 8),
            "SG3_caps": bool((r["kl"] <= I.capb * (1 + 1e-9)).all()), "SG5_gap": bool(r["gap"] <= 0.005),
            "gap": r["gap"], "obj": r["obj"], **res}


def idx_res(I, idx):
    return {"level_counts": {lv: int((idx == j).sum()) for j, lv in enumerate(LEVELS) if j}}


def cmd_sweep(a):
    I = Inst()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    print(f"buckets {I.buckets}\nA192 objective {I.obj_a192:.4f}; forced+pinned per layer max {int((I.forced | I.pin).sum(1).max())}; "
          f"super candidates added by S1 fmax (forced, not pinned): {I.sup_new}")
    hm = I.hand_mix(); hb = int(I.byt[hm].sum()); hk = evaluate(I.cost, hm); ho = float(I.w @ hk)
    print(f"ledger hand mix: obj {ho:.4f}, {hb:,} B, pins at MXFP4 {bool((hm[I.pin] == LMX).all())}")
    R, tab = {}, {}
    for k in a.ks:
        r = I.solve(k)
        if not r["feasible"]:
            print(f"K{k}: INFEASIBLE ({r['why']})"); tab[k] = {"feasible": False, "why": r["why"]}; continue
        g = gates(I, r, CAP, np.maximum(np.full(N_L, k), I.klo_all) if k >= 256 else I.klo_all)
        if k == 288:
            g["SG4_dominance"] = bool(r["obj"] <= ho + 1e-12 and r["bytes"] <= CAP)
        d = alloc_doc(I, r, f"U{k}", CAP); d["gates"] = g
        (out / f"alloc_U{k}.json").write_text(json.dumps(d))
        r2 = I.solve(k); g["SG6_rerun_same"] = bool(np.array_equal(r["idx"], r2["idx"]))
        tab[k] = {**g, "bytes": r["bytes"], "sha": d["sha256"][:16]}; R[k] = r
        print(f"K{k}: obj {r['obj']:.4f} gap {r['gap']:+.4f} bytes {r['bytes']:,} (slack {CAP - r['bytes']:,}) "
              f"{g['level_counts']}\n   gates { {x: v for x, v in g.items() if x.startswith('SG')} } sha {d['sha256'][:16]}")
        print("   pred kl " + " ".join(f"{b.split(':')[0][0]}:{b.split(':')[1][:6]} {v:.2f}/{c:.2f}" for b, v, c in zip(I.buckets, r["kl"], I.capb)))
    if R:
        m = min(R.values(), key=lambda x: x["obj"])["obj"]
        tie = [k for k in R if R[k]["obj"] <= m * 1.01]
        tab["seed_K"] = max(tie)
        print(f"lowest obj {m:.4f}; within 1%: {tie} -> seed K {max(tie)} (S2-lite decides)")
    (out / "sweep.json").write_text(json.dumps({"tab": tab, "hand_mix": {"obj": ho, "bytes": hb}, "a192_obj": I.obj_a192}, indent=1, default=float))


def cmd_solve(a):
    I = Inst(); r = I.solve(a.k, a.cap)
    if not r["feasible"]:
        raise SystemExit(f"infeasible: {r['why']}")
    Path(a.out).write_text(json.dumps(alloc_doc(I, r, a.name, a.cap)))
    print(f"{a.out}: obj {r['obj']:.4f} gap {r['gap']:+.4f} bytes {r['bytes']:,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    p = sp.add_parser("sweep"); p.add_argument("--out-dir", required=True); p.add_argument("--ks", type=int, nargs="+", default=[256, 288, 312])
    p = sp.add_parser("solve"); p.add_argument("--k", type=int, required=True); p.add_argument("--out", required=True)
    p.add_argument("--cap", type=int, default=CAP); p.add_argument("--name", default="solve")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    (cmd_sweep if a.cmd == "sweep" else cmd_solve)(a)


if __name__ == "__main__":
    main()
