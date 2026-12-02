#!/usr/bin/env python3
"""S10 L1 (registered in docs/SPRINT_LOG.md 2026-11-27 before any S10 data): engine teacher-forced comparison of the
production spine U312 against A192 and F-A (FA206), on EVERY held-out text row the teacher caches cover.

  rows PANEL   comma list of the panel's held-out rows that are text-only and fit the scorer (length <= 16384)
  report       per-bucket kl32 / top-1 / dnll per arm, and paired d (U312 - other) with 95% row-cluster CIs
               -> $W/s5/h2h/results_s10_l1.json and docs/S10_L1.md

Panels: old_confirm (held-out rows of the original corpus), full_a..full_e (S1), dsml50k (all held out).
Held-out rows never entered any bank, imatrix or selection (rowsets.py, retire_pass.py). Rows longer than the
scorer's 16384 seqmax and rows with image tokens are excluded and counted in the report.
This is a write-up measurement, not a gate: the spine was decided by the S5 H2H.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import env, metrics, stats  # noqa: E402

W = env.WORK
H = W / "s5" / "h2h"
PANELS = ("old_confirm", "full_a", "full_b", "full_c", "full_d", "full_e", "dsml50k")
ARMS = ("U312", "A192", "FA206")
SEQMAX = 16384


def corp(p):
    return W / "corpus" if p == "old_confirm" else W / "s1" / f"corpus_{p}"


def teach(p):
    return W / "s03" if p == "old_confirm" else W / "s1" / f"s03_{p}"


def rowset(p):
    C = metrics.corpus(corp(p))
    keep, drop = [], {"long": 0, "image": 0}
    for i, R in enumerate(C["rows"]):
        if not (R.get("heldout") or p == "dsml50k"):
            continue
        if (np.asarray(C["types"][R["offset"]:R["offset"] + R["length"]]) >= 0).any():
            drop["image"] += 1
        elif R["length"] > SEQMAX:
            drop["long"] += 1
        else:
            keep.append(i)
    return keep, drop


def report():
    data = {a: [] for a in ARMS}
    excl = {}
    for i, p in enumerate(PANELS):
        rows, drop = rowset(p)
        excl[p] = {"rows": len(rows), **drop}
        C, T = metrics.corpus(corp(p)), metrics.teacher(teach(p))
        for a in ARMS:
            x = dict(metrics.load_arm(H / p, a, rows, C, T))
            pre = "" if p == "old_confirm" else "s1_"
            x["bucket"] = np.array(["dsml50k" if p == "dsml50k" else pre + str(b) for b in x["bucket"]], dtype=object)
            x["row"] = x["row"] + i * 1_000_000
            data[a].append(x)
    cat = {a: {k: np.concatenate([q[k] for q in v]) for k in v[0]} for a, v in data.items()}
    u = cat["U312"]
    for a in ARMS[1:]:
        if not (np.array_equal(u["row"], cat[a]["row"]) and np.array_equal(u["pos"], cat[a]["pos"])):
            raise SystemExit(f"U312 and {a} are not on the same tokens")
    buckets = ["overall"] + sorted(set(u["bucket"]))
    table = []
    for b in buckets:
        sel = np.ones(u["row"].size, bool) if b == "overall" else (u["bucket"] == b)
        rec = {"bucket": b, "tokens": int(sel.sum()), "rows": int(np.unique(u["row"][sel]).size), "arms": {}}
        for a in ARMS:
            x = cat[a]
            rec["arms"][a] = {"kl32": float(x["kl32"][sel].mean()), "top1": float(x["agree"][sel].mean()),
                              "dnll": float(x["dnll"][sel].mean())}
        for a in ARMS[1:]:
            d = stats.paired_diff(u["kl32"][sel], cat[a]["kl32"][sel], u["row"][sel])
            rec["arms"][a]["d_u312_minus"] = {k: d[k] for k in ("mean", "lo", "hi", "excludes_zero")}
        table.append(rec)
    res = {"ts": env.now(), "panels": excl, "table": table}
    env.atomic_json(H / "results_s10_l1.json", res)
    L = ["# S10 L1: U312 vs A192 vs F-A (engine, teacher-forced, every held-out text row)", "",
         "Write-up measurement (SPRINT_LOG 2026-11-27), not a gate. d = kl32(U312) - kl32(other); 95% row-cluster CI. "
         "Lower kl32 = closer to the unpruned teacher. Buckets with < 4 rows have no usable noise estimate.", "",
         "Rows per panel (excluded: longer than the 16384 scorer window, or containing images): " +
         ", ".join(f"{p} {v['rows']} (-{v['long']} long, -{v['image']} image)" for p, v in excl.items()), "",
         "| bucket | rows | tokens | U312 kl32 / top-1 | A192 kl32 / top-1 | F-A kl32 / top-1 | d vs A192 | d vs F-A |",
         "|---|---:|---:|---|---|---|---|---|"]
    f = lambda v: f"{v['kl32']:.4f} / {v['top1']:.4f}"
    g = lambda d: f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
    for r in table:
        A = r["arms"]
        L.append(f"| {r['bucket']} | {r['rows']} | {r['tokens']} | {f(A['U312'])} | {f(A['A192'])} | {f(A['FA206'])} | "
                 f"{g(A['A192']['d_u312_minus'])} | {g(A['FA206']['d_u312_minus'])} |")
    (REPO / "docs" / "S10_L1.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "rows":
        r, d = rowset(sys.argv[2])
        print(",".join(map(str, r)))
        print(f"{sys.argv[2]}: {len(r)} rows, excluded {d}", file=sys.stderr)
    elif sys.argv[1] == "report":
        report()
    else:
        raise SystemExit(__doc__)
