#!/usr/bin/env python3
"""Lever 2 ranking data pass (CPU only): upgrade gain per kept routed expert of U312.

For every kept expert of the U312 plan (~/models/v41-work/s5/plan_U312.json) that is a candidate (see prefilter), read
its MXFP4 source from the teacher shards (READ only), and measure the imatrix-weighted relative error
(ops/isobyte/qerr_probe.py: rel_err, ggml quantizers + the expert's own s03 x^2 imatrix) for IQ1_M, IQ2_XXS, IQ2_XS,
Q3_K on a row subset of w1|w3 and w2. Score of moving e from IQ1_M to format f:

    gain[e, f]  = mass[e] * (eps[e, IQ1_M] - eps[e, f])        mass = s03 bank `sq` summed over buckets (held-out rows
    per byte    = gain / extra_bytes(f)                         excluded by the bank), also kept per bucket

MXFP4 super-experts are protected and skipped. Prefilter: per layer, the top --top-frac of kept experts by mass, plus
every expert the plan already upgrades. A self-check in `report` bounds what the prefilter could miss: the largest
mass among non-candidates x the largest observed eps(IQ1_M) - eps(f), vs the K-th best measured gain.

    python3 ops/levers/l2_rank.py run [--layers 0 1 ..] [--top-frac 0.15] [--rows 64] [--workers 8]
    python3 ops/levers/l2_rank.py report --slots 44
Output: $W/lever2/rank/L{L}.json (one per layer, resumable), report -> $W/lever2/rank/report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.isobyte import budget as BU  # noqa: E402
from ops.isobyte import qerr_probe as QP  # noqa: E402

PLAN = BU.WORK / "s5" / "plan_U312.json"
OUT = BU.WORK / "lever2" / "rank"
FORMATS = ["IQ1_M", "IQ2_XXS", "IQ2_XS", "Q3_K"]
BPW = {"IQ1_M": 1.75, "IQ2_XXS": 2.0625, "IQ2_XS": 2.3125, "Q3_K": 3.4375}


def plan_layer(L: int) -> dict[int, str]:
    return {int(e): f for e, f in json.loads(PLAN.read_text())["layers"][str(L)].items()}


def candidates(L: int, top_frac: float) -> tuple[list[int], np.ndarray, dict]:
    lv = plan_layer(L)
    z = np.load(BU.WORK / "s03" / "bank" / f"L{L}.npz")
    mass = z["sq"].sum(0)
    kept = [e for e, f in lv.items() if f != "MXFP4"]
    n = max(1, int(round(top_frac * len(kept))))
    top = sorted(kept, key=lambda e: -mass[e])[:n]
    up = [e for e in kept if lv[e] != "IQ1_M"]
    return sorted(set(top) | set(up)), mass, lv


def do_layer(args) -> str:
    L, top_frac, rows, seed = args
    out = OUT / f"L{L}.json"
    if out.exists():
        return f"L{L} exists"
    t0 = time.time()
    gg = QP.Ggml()
    cand, mass, lv = candidates(L, top_frac)
    z = np.load(BU.WORK / "s03" / "bank" / f"L{L}.npz")
    n_tok = np.maximum(z["n_tok"], 1)
    rng = np.random.default_rng(seed * 1000 + L)
    res = {}
    for e in cand:
        W = QP.expert_weights(L, e)
        a_in = (z["x2_in"][e] / n_tok[e] + 1e-12).astype(np.float32)
        a_mid = (z["x2_mid"][e] / n_tok[e] + 1e-12).astype(np.float32)
        r13 = np.sort(rng.choice(BU.INTER, rows, replace=False))
        r2 = np.sort(rng.choice(BU.DIM, rows, replace=False))
        n13, n2 = 2 * BU.INTER * BU.DIM, BU.DIM * BU.INTER   # element counts: w2 weighs 1/3 of the expert
        eps = {}
        for f in FORMATS:
            e13 = np.mean([QP.rel_err(M, gg.roundtrip(f, M, a), a) for M in (W["w1"][r13], W["w3"][r13])
                           for a in (a_in,)])
            e2 = QP.rel_err(W["w2"][r2], gg.roundtrip(f, W["w2"][r2], a_mid), a_mid)
            eps[f] = {"w13": float(e13), "w2": float(e2), "all": float((n13 * e13 + n2 * e2) / (n13 + n2))}
        res[str(e)] = {"level": lv[e], "mass": float(mass[e]),
                       "mass_b": [float(x) for x in z["sq"][:, e]], "eps": eps}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"layer": L, "rows": rows, "top_frac": top_frac, "seed": seed,
                               "buckets": [str(b) for b in z["buckets"]], "n_cand": len(cand),
                               "mass_noncand_max": float(max([mass[e] for e, f in lv.items()
                                                              if f != "MXFP4" and e not in cand] or [0.0])),
                               "experts": res, "s": round(time.time() - t0, 1)}))
    tmp.rename(out)
    return f"L{L} {len(cand)} experts {time.time() - t0:.0f} s"


def report(slots: int) -> dict:
    rows, bound = [], []
    per_expert_bytes = 3 * BU.INTER * BU.DIM / 8   # bytes per bpw per expert
    for p in sorted(OUT.glob("L*.json")):
        d = json.loads(p.read_text())
        L = d["layer"]
        dmax = 0.0
        for e, r in d["experts"].items():
            for f in FORMATS[1:]:
                de = r["eps"]["IQ1_M"]["all"] - r["eps"][f]["all"]
                dmax = max(dmax, de)
                extra = (BPW[f] - BPW["IQ1_M"]) * per_expert_bytes
                rows.append({"L": L, "e": int(e), "f": f, "cur": r["level"], "gain": r["mass"] * de,
                             "gain_per_mb": r["mass"] * de / (extra / 1e6), "extra_bytes": extra})
        bound.append(d["mass_noncand_max"] * dmax)
    rows.sort(key=lambda x: -x["gain_per_mb"])
    cur = sorted({(r["L"], r["e"], r["cur"]) for r in rows if r["cur"] != "IQ1_M"})
    best = []
    seen = set()
    for r in rows:
        if (r["L"], r["e"]) in seen:
            continue
        seen.add((r["L"], r["e"]))
        best.append(r)
        if len(best) >= slots:
            break
    kth = best[-1]["gain"] if best else 0.0
    rep = {"n_layers": len(bound), "n_rows": len(rows), "current_upgrades": cur, "top": best,
           "prefilter_bound_max": max(bound or [0.0]), "kth_gain": kth,
           "prefilter_ok": bool(max(bound or [0.0]) < kth)}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--layers", type=int, nargs="+", default=list(range(BU.N_LAYERS)))
    r.add_argument("--top-frac", type=float, default=0.15)
    r.add_argument("--rows", type=int, default=64)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--workers", type=int, default=8)
    q = sp.add_parser("report")
    q.add_argument("--slots", type=int, default=44)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "report":
        rep = report(a.slots)
        print(json.dumps({k: v for k, v in rep.items() if k != "top"}, indent=1)[:4000])
        return 0
    jobs = [(L, a.top_frac, a.rows, a.seed) for L in a.layers]
    with ProcessPoolExecutor(a.workers) as ex:
        for msg in ex.map(do_layer, jobs):
            print(time.strftime("%H:%M:%S"), msg, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
