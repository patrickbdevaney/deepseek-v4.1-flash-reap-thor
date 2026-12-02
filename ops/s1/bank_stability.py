#!/usr/bin/env python3
"""Bank-stability test (docs/AUTONOMOUS_RUNBOOK.md, S1 depth): does full_b change the K=288 kept set chosen from full_a?

DEVIATION, fixed before any result was computed: retire_pass.py merges banks in place, so no a-only bank exists. The
a-only REAP sum is rebuilt per (bucket, expert) as gate mass of pass a's train tokens (from the retained routing ids and
weights) x the merged bank's sum/gat for that cell; only the mean activation norm is shared between the two arms, which
biases the test TOWARD "stable". The reconstruction is verified: gat_a + gat_b must equal the merged bank's gat.
Rule: PASS (c..e become idle-lane work) iff max over layers of top-288 membership change < 2% AND >= 90% of the kept
(a+b) experts have >= 5120 effective tokens. "Effective tokens" = token count (cnt) in the merged S1 bank (a+b train).
Membership is measured with the production selector (FA.solve_layer on old-bank + S1 bucket shares, K=288), which is
what decides a keep-set; the S1-only share ranking is reported beside it. Change = |A \\ AB| / 288.
"""
import json, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path.home() / "deepseek-v4.1-flash-reap-thor"))
import ops.fa.fa as FA
from ops.lib import drift, keepset
W = FA.W; K = 288; NL = FA.N_LAYERS; S1 = W / "s1"
kA, _ = keepset.load(W / "s04" / "keepset.json")
protect = json.load(open(W / "s04" / "position_protect.json"))["protect"]
fm = [np.maximum(np.load(W/"s03"/"bank"/f"L{L}.npz")["fmax"], np.load(S1/"bank"/f"L{L}.npz")["fmax"]) for L in range(NL)]
superc = drift.super_expert_candidates(np.stack(fm))


def gate_mass(tag, L, nb):
    rows = [json.loads(l) for l in open(S1 / f"corpus_{tag}" / "rows.jsonl")]
    idx = np.load(S1 / f"s03_{tag}" / "routing" / f"L{L}_idx.npy", mmap_mode="r")
    w = np.load(S1 / f"s03_{tag}" / "routing" / f"L{L}_w.npy", mmap_mode="r")
    g = np.zeros((nb, 384)); c = np.zeros((nb, 384))
    for r in rows:
        if r["heldout"]:
            continue
        s = slice(r["offset"], r["offset"] + r["length"]); i = np.asarray(idx[s]).ravel().astype(np.int64)
        g[r["bucket_id"]] += np.bincount(i, np.asarray(w[s], np.float64).ravel(), 384)
        c[r["bucket_id"]] += np.bincount(i, None, 384)
    return g, c


out = []
for L in range(NL):
    z = np.load(W/"s03"/"bank"/f"L{L}.npz"); y = np.load(S1/"bank"/f"L{L}.npz")
    nb = len(y["buckets"]); ga, ca = gate_mass("full_a", L, nb); gb, cb = gate_mass("full_b", L, nb)
    err = float(np.abs(ga + gb - y["gat"]).max() / y["gat"].sum()); cerr = float(np.abs(ca + cb - y["cnt"]).max())
    m = np.divide(y["sum"], y["gat"], out=np.zeros_like(y["sum"]), where=y["gat"] > 0)
    g = np.union1d(np.asarray(protect.get(str(L), []), int), np.flatnonzero(superc[L])).astype(int)

    def shares(s1):
        P = np.vstack([z["sum"], s1]).astype(float); P[:, g] = 0; t = P.sum(1); P = P[t > 0] / t[t > 0, None]; return P
    kept = {}
    rank = {}
    for nm, s1 in (("a", ga * m), ("ab", y["sum"])):
        S = shares(s1); kept[nm] = set(np.flatnonzero(FA.solve_layer(S, g, K, np.asarray(kA[str(L)]))[0]).tolist())
        q = s1.copy(); t = q.sum(1); r = (q[t > 0] / t[t > 0, None]).sum(0); rank[nm] = set(np.argsort(-r)[:K].tolist())
    n = y["cnt"].sum(0)[sorted(kept["ab"])]
    out.append({"L": L, "gat_rel_err": err, "cnt_err": cerr, "chg_solver": len(kept["a"] - kept["ab"]) / K,
                "chg_s1rank": len(rank["a"] - rank["ab"]) / K, "frac_ge_5120": float((n >= 5120).mean()),
                "median_tok": float(np.median(n)), "min_tok": float(n.min())})
mx = max(o["chg_solver"] for o in out); fr = float(np.mean([o["frac_ge_5120"] for o in out]))
res = {"max_change_solver": mx, "layers_over_2pct": sum(o["chg_solver"] >= .02 for o in out), "max_change_s1rank": max(o["chg_s1rank"] for o in out),
       "mean_change_solver": float(np.mean([o["chg_solver"] for o in out])), "frac_kept_ge_5120": fr,
       "max_gat_rel_err": max(o["gat_rel_err"] for o in out), "max_cnt_err": max(o["cnt_err"] for o in out),
       "verdict": "PASS: c..e -> idle lane" if mx < .02 and fr >= .9 else "FAIL: run c..e before S2", "layers": out}
json.dump(res, open(S1 / "bank_stability.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "layers"}, indent=1))
for o in out[::6]: print(o)
