#!/usr/bin/env python3
"""Lever 3b standard SCREEN report (owner amendment 12-07; registered in docs/SPRINT_LOG.md before 3b data).

Arms: L3B = KU312 + lever 3b candidate dir ($W/lever3b/cand: BF16 gains + router override, GPTQ NVFP4 overlay) vs the
cached control U312g ($W/lever2/ab/<panel>/U312g/metrics), on the 12 fixed gguf_validate rows (ops/gguf/validate.py
row_set), engine kl32 vs the cached teacher top-32 (ops/s5/s5_g3.py kl, the lever 2 A/B scorer) -> $W/lever3b/ab.
Statistic: paired per-token d = kl32(L3B) - kl32(U312g) on the identical scored positions (metrics.load_arm), 95%
row-cluster bootstrap (stats.cluster_bootstrap_mean, 10,000 draws, seed 1207).
PASS = CI upper bound of d < 0 AND teacher top-1 agreement(L3B) >= agreement(U312g) - 0.005.
Reported only: per-panel d, McNemar top-1, and (if lever 3's screen metrics exist at $W/lever3/screen/ab/<panel>/L3)
d vs the lever 3 candidate (the router's own attribution).

  report [--out JSON]      selftest
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "ops" / "gguf"))
from ops.lib import env, metrics, stats  # noqa: E402

W = env.WORK
AB = W / "lever2" / "ab"
OUT = W / "lever3b" / "ab"
L3 = W / "lever3" / "screen" / "ab"
SEED, DRAWS, TOP1_MAX = 1207, 10_000, 0.005


def verdict(dk, rows, ac, ag):
    ci = stats.cluster_bootstrap_mean(dk, rows, n_draws=DRAWS, seed=SEED)
    t1 = {"cand": float(ag.mean()), "ctrl": float(ac.mean()), "max_drop": TOP1_MAX,
          "pass": bool(ag.mean() >= ac.mean() - TOP1_MAX)}
    return {"d_kl32": ci, "kl_pass": bool(ci["hi"] < 0), "top1": t1, "pass": bool(ci["hi"] < 0 and t1["pass"]),
            "mcnemar": stats.mcnemar(ag.astype(bool), ac.astype(bool))}


def report(outp):
    import validate as V
    G, Cc, R3, rid, per = [], [], [], [], {}
    for panel in V.PANELS:
        rs = [r for p, r in V.row_set() if p == panel]
        corp, s03 = V.paths(panel)
        C, T = metrics.corpus(corp), metrics.teacher(s03)
        a = metrics.load_arm(OUT / panel, "L3B", rs, C, T)
        b = metrics.load_arm(AB / panel, "U312g", rs, C, T)
        assert np.array_equal(a["row"], b["row"]) and np.array_equal(a["pos"], b["pos"])
        G.append(a); Cc.append(b)
        rid.append(np.array([f"{panel}:{x}" for x in a["row"]]))
        per[panel] = float((a["kl32"] - b["kl32"]).mean())
        if (L3 / panel / "L3" / "metrics").exists():
            R3.append(metrics.load_arm(L3 / panel, "L3", rs, C, T))
    cat = lambda L, k: np.concatenate([x[k] for x in L])  # noqa: E731
    rows = np.concatenate(rid)
    res = {"ts": env.now(), "rule": "CI hi of d(L3B-U312g) < 0 and top-1 >= ctrl - 0.005; seed 1207, 10,000 draws",
           "n_tokens": int(rows.size), "kl32_cand": float(cat(G, "kl32").mean()), "kl32_ctrl": float(cat(Cc, "kl32").mean()),
           **verdict(cat(G, "kl32") - cat(Cc, "kl32"), rows, cat(Cc, "agree").astype(float), cat(G, "agree").astype(float)),
           "per_panel_d": per}
    if len(R3) == len(G):
        res["reported_vs_lever3"] = stats.cluster_bootstrap_mean(cat(G, "kl32") - cat(R3, "kl32"), rows, n_draws=DRAWS, seed=SEED)
    res["verdict"] = "PASS" if res["pass"] else "FAIL"
    env.atomic_json(Path(outp), res)
    print(json.dumps(res, default=float))


def selftest():
    rng = np.random.default_rng(0)
    rows = np.repeat(np.arange(12), 500)
    base = rng.gamma(2, 0.2, rows.size)
    better = verdict(base - 0.02 + 0.01 * rng.standard_normal(rows.size) - base, rows, np.ones(rows.size), np.ones(rows.size))
    worse = verdict(np.full(rows.size, 0.01), rows, np.ones(rows.size), np.ones(rows.size))
    drop = verdict(np.full(rows.size, -0.02), rows, np.ones(rows.size), np.r_[np.zeros(100), np.ones(rows.size - 100)])
    ok = better["pass"] and not worse["pass"] and drop["kl_pass"] and not drop["pass"]
    print(f"[l3b-screen] selftest {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "report":
        report(sys.argv[2] if len(sys.argv) > 2 else str(W / "lever3b" / "screen.json"))
    elif c == "selftest":
        sys.exit(0 if selftest() else 1)
    else:
        raise SystemExit(__doc__)
