#!/usr/bin/env python3
"""S5 H2H report (registered in docs/SPRINT_LOG.md 2026-11-26 19:2x, before any H2H data).

Production U312 (KU312 + full NVFP4 dense overlay) vs production A192 (+ the same overlay), both scored by the same
s5-build engine binary (ops/s5/s5_g3.py kl), on all 25 S2-lite rows (dsml50k from G3, full_a / full_b / old_confirm
from ops/s5_h2h.sh). d = kl32(U312) - kl32(A192), 95% row-cluster bootstrap CI (stats.paired_diff, as S2-lite).

PROMOTE U312 to the spine iff ALL hold:
  P1 overall d: CI upper bound < 0                          (U312 better, not by chance)
  P2 no bucket with >= 4 rows has CI lower bound > 0       (no well-sampled bucket clearly worse)
  P3 G3 speed part passed (ops/logs/fa/bench/KU312_*.json; recorded in $W/s5/g3/results.json)
Single- and few-row buckets (code, vision, ...) are reported, not gated: they have no usable noise estimate.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "ops" / "s5"))
import s2lite as S  # noqa: E402
import s2_vs_a192 as VS  # noqa: E402
from ops.fa import fa as FA  # noqa: E402
from ops.lib import env  # noqa: E402

H = env.WORK / "s5" / "h2h"
import os as _os
ARM_B, ARM_A = _os.environ.get("H2H_ARMS", "U312,A192").split(",")   # d = kl32(ARM_B) - kl32(ARM_A)
TAG = _os.environ.get("H2H_TAG", "")                                   # "" = the S5 H2H; "s7" = the S7 gate


def main():
    import importlib, os
    c = S.cfg()
    c["arms"] = [{"name": ARM_B}, {"name": ARM_A}]
    for p in c["panels"]:                                   # text-only rows: the engine scorer cannot feed images
        os.environ["V41_G3_PANEL"] = p
        import s5_g3 as G
        importlib.reload(G)
        c["panels"][p]["rows"] = G.rows()
    S.cfg = lambda: c
    S.root = lambda panel: H / panel
    P = [S.load_panel(p, i) for i, p in enumerate(c["panels"])]
    full = {n: FA.cat([q[n] for q in P]) for n in (ARM_B, ARM_A)}
    a, u = full[ARM_A], full[ARM_B]
    if not (np.array_equal(a["row"], u["row"]) and np.array_equal(a["pos"], u["pos"])):
        raise SystemExit("U312 and A192 are not on the same tokens")
    t = VS.table({"U312": u}, ["U312"], a)          # key "U312" = ARM_B
    ov = next(r for r in t if r["bucket"] == "overall")["arms"]["U312"]["d_vs_a192"]
    worse = [r["bucket"] for r in t if r["rows"] >= 4 and r["bucket"] != "overall" and r["arms"]["U312"]["worse_ci_excludes_0"]]
    g3 = json.load(open(env.WORK / "s5" / "g3" / "results.json"))
    speed = bool(g3["speed"]["gate"] and all(g3["speed"]["gate"].values()))
    res = {"ts": env.now(), "P1_overall_ci_hi_lt_0": bool(ov["hi"] < 0), "P2_no_well_sampled_bucket_worse": not worse,
           "worse_buckets_ge4rows": worse, "P3_speed": speed, "overall": ov, "table": t}
    res["promote"] = bool(res["P1_overall_ci_hi_lt_0"] and res["P2_no_well_sampled_bucket_worse"] and speed)
    res["arms"] = {"b": ARM_B, "a": ARM_A}
    env.atomic_json(H / f"results{('_' + TAG) if TAG else ''}.json", res)
    L = [f"# H2H: {ARM_B} vs {ARM_A} (engine); d = {ARM_B} - {ARM_A}", "",
         f"Registered rule (SPRINT_LOG 2026-11-26 19:2x): promote iff overall CI upper < 0, no bucket with >= 4 rows worse (CI lower > 0), G3 speed passed. **Verdict: {'PROMOTE U312' if res['promote'] else 'A192 STAYS'}**", "",
         "| slice | tokens | rows | A192 kl32 / top1 | U312 kl32 / top1 | d [95% CI] |", "|---|---:|---:|---|---|---|"]
    for r in t:
        v = r["arms"]["U312"]; d = v["d_vs_a192"]
        L.append(f"| {r['bucket']} | {r['tokens']} | {r['rows']} | {r['a192_kl32']:.4f} / {r['a192_top1']:.4f} | {v['kl32']:.4f} / {v['top1']:.4f} | "
                 f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]" + (" !" if v["worse_ci_excludes_0"] else "") + " |")
    (REPO / "docs" / (f"{TAG.upper()}_H2H.md" if TAG else "S5_H2H.md")).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
