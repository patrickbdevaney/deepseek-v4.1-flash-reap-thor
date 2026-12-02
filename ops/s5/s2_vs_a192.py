#!/usr/bin/env python3
"""REPORTING ONLY (added 2026-11-25 before any S2-lite data): paired comparison of the S2-lite arms with A192, the spine.

The registered S2-lite caps compare each arm with FA206 (gates.s5.json, unchanged) and the pick is made by s2lite.py
report. FA206 is measured worse than A192 on some buckets, so this adds the A192 columns from the cached F-A L1 A192
arm (same rows, same teacher). No gate reads this file.

  --fa-check    no S2 data needed: FA206 vs A192 on ALL F-A L1 rows; must reproduce docs/FA_RESULTS.md overall numbers
  (default)     S2 arms + fa vs A192 on the S2 rows -> docs/S2LITE_VS_A192.md, $S2/vs_a192.json
"""
import sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "ops" / "s5"))
import s2lite as S  # noqa: E402
from ops.fa import fa as FA  # noqa: E402
from ops.lib import env, metrics, stats  # noqa: E402


def table(full: dict, names: list[str], a192: dict) -> list[dict]:
    masks = {"overall": np.ones(a192["row"].size, bool), "dsml_block_tokens": a192["dsml"],
             "multilingual_pooled": np.isin(a192["bucket"], ["multilingual", "s1_multilingual"]),
             **{b: a192["bucket"] == b for b in sorted(set(a192["bucket"].tolist()))}}
    out = []
    for b, m in masks.items():
        if not m.any():
            continue
        row = {"bucket": b, "tokens": int(m.sum()), "rows": int(np.unique(a192["row"][m]).size), "a192_kl32": float(a192["kl32"][m].mean()),
               "a192_top1": float(a192["agree"][m].mean()), "arms": {}}
        for n in names:
            x = full[n]
            d = stats.paired_diff(x["kl32"][m], a192["kl32"][m], a192["row"][m], n_draws=2000)
            row["arms"][n] = {"kl32": float(x["kl32"][m].mean()), "top1": float(x["agree"][m].mean()), "d_vs_a192": d,
                              "worse_ci_excludes_0": bool(d["lo"] > 0)}
        out.append(row)
    return out


def fa_check():
    c, p = FA.cfg(), FA.P(FA.cfg())
    P = [FA.load_panel(pl, c, p, i) for i, pl in enumerate(S.PANELS)]
    fa, a1 = FA.cat([q["fa"] for q in P]), FA.cat([q["a192"] for q in P])
    t = table({"fa": fa}, ["fa"], a1)
    for r in t:
        v = r["arms"]["fa"]; d = v["d_vs_a192"]
        print(f"{r['bucket']:24s} {r['tokens']:7d} {r['rows']:3d} {r['a192_kl32']:.4f} {v['kl32']:.4f} {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] top1 {v['top1']:.4f}")


def main():
    if "--fa-check" in sys.argv:
        return fa_check()
    c = S.cfg(); fc = FA.cfg(); fp = FA.P(fc)
    P = [S.load_panel(p, i) for i, p in enumerate(c["panels"])]
    names = [x["name"] for x in c["arms"] if x.get("panels") is None]
    full = {n: FA.cat([q[n] for q in P]) for n in ["fa"] + names}
    a1s = []
    for i, pl in enumerate(c["panels"]):
        ref = FA.load_panel(pl, fc, fp, i)["a192"]
        want = set(full["fa"]["row"][full["fa"]["row"] // 1_000_000 == i].tolist())
        a1s.append(FA.sub(ref, np.isin(ref["row"], sorted(want))))
    a1 = FA.cat([{k: q[k] for k in ("kl32", "agree", "row", "bucket", "pos", "dsml")} for q in a1s])
    # put the A192 tokens in the S2 order (rows can be ordered differently), then require the same tokens
    o1, o2 = np.lexsort((a1["pos"], a1["row"])), np.lexsort((full["fa"]["pos"], full["fa"]["row"]))
    a1 = {k: v[o1] for k, v in a1.items()}
    full = {n: {k: v[o2] for k, v in x.items()} for n, x in full.items()}
    for n, x in full.items():
        if not (np.array_equal(x["row"], a1["row"]) and np.array_equal(x["pos"], a1["pos"])):
            raise SystemExit(f"{n}: not the A192 tokens")
    t = table(full, ["fa"] + names, a1)
    env.atomic_json(S.S2 / "vs_a192.json", {"ts": env.now(), "note": "reporting only; no gate reads this", "table": t})
    L = ["# S2-lite arms vs A192 (reporting only)", "", "Not a gate: the registered pick is in S2LITE_RESULTS.md (caps vs FA206). d = kl32 arm - A192, 95% row-cluster CI; `!` = CI lower bound > 0 (arm worse).", "",
         "| slice | tokens | rows | A192 kl32 / top1 | " + " | ".join(f"{n} kl32 / top1 / d [CI]" for n in ["fa"] + names) + " |", "|---|---:|---:|---|" + "---|" * (len(names) + 1)]
    for r in t:
        cells = []
        for n in ["fa"] + names:
            v = r["arms"][n]; d = v["d_vs_a192"]
            cells.append(f"{v['kl32']:.4f} / {v['top1']:.4f} / {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]" + (" !" if v["worse_ci_excludes_0"] else ""))
        L.append(f"| {r['bucket']} | {r['tokens']} | {r['rows']} | {r['a192_kl32']:.4f} / {r['a192_top1']:.4f} | " + " | ".join(cells) + " |")
    (REPO / "docs" / "S2LITE_VS_A192.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
