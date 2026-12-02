#!/usr/bin/env python3
"""S10 L1b (S10_EVAL_PLAN.md "L1b", registered 2026-11-27; panel/chunking amendments in SPRINT_LOG 2026-11-30):
engine teacher-forced comparison of U312 vs A192 and F-A (FA206) at tool-call DECISION tokens of the held-out L1b
panel (corpus_l1b_a, _b, ... whose teacher pass finished).

  chunks       the finished L1b chunks (s1/STATUS has "l1b_<x> s03_rc=0 validation_rc=0" and teacher/ exists)
  rows CHUNK   comma list of the chunk's rows (every row is held out; rows > 16384 tokens or with images excluded)
  report       kl32 / top-1 / dnll per arm at decision tokens, overall and per decision kind, paired
               d = kl32(U312) - kl32(other) with 95% row-cluster CIs -> $W/s5/h2h/results_s10_l1b.json, docs/S10_L1B.md

Decision tokens (build_corpus.py flags): the logit at row position t predicts token t+1, so position t is scored as a
decision token when flags[t+1] has bit 4 (tool name value), 8 (parameter key), 16 (parameter value) or 64 (EOS that
ends an assistant turn). Every scored position is also reported as an informational "all tokens" line.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import env, metrics, stats  # noqa: E402

W = env.WORK
H = W / "s5" / "h2h"
# Arms to report (U312 first). SPRINT_LOG 2026-12-01 08:51: scored arms are U312 and A192; FA206 deferred.
ARMS = tuple(os.environ.get("V41_L1B_ARMS", "U312 A192 FA206").split())
NAME = {"U312": "U312", "A192": "A192", "FA206": "F-A"}
SEQMAX = 16384
KINDS = {"name": 4, "key": 8, "value": 16, "eos": 64}
DECISION = 4 | 8 | 16 | 64


def corp(p):
    return W / "s1" / f"corpus_{p}"


def teach(p):
    return W / "s1" / f"s03_{p}"


def chunks():
    st = (W / "s1" / "STATUS").read_text() if (W / "s1" / "STATUS").exists() else ""
    tags = [c["tag"] for c in json.load(open(REPO / "docs" / "S10_L1B_PANEL.json"))["chunks"]]
    return [t for t in tags if f" {t} s03_rc=0 validation_rc=0" in st and (teach(t) / "teacher").is_dir()]


def rowset(p):
    C = metrics.corpus(corp(p))
    keep, drop = [], {"long": 0, "image": 0, "not_heldout": 0}
    for i, R in enumerate(C["rows"]):
        if not R.get("heldout"):
            drop["not_heldout"] += 1
        elif (np.asarray(C["types"][R["offset"]:R["offset"] + R["length"]]) >= 0).any():
            drop["image"] += 1
        elif R["length"] > SEQMAX:
            drop["long"] += 1
        else:
            keep.append(i)
    return keep, drop


def next_flags(p, rows, x):
    """flags of the token each scored position predicts (flags[offset + pos + 1])."""
    C = metrics.corpus(corp(p))
    fl = np.load(corp(p) / "flags.npy", mmap_mode="r")
    off = np.array([C["rows"][r]["offset"] for r in rows])
    idx = {r: i for i, r in enumerate(rows)}
    o = off[np.array([idx[r] for r in x["row"]])] if x["row"].size else np.zeros(0, int)
    return np.asarray(fl[o + x["pos"] + 1])


def report():
    tags = chunks()
    if not tags:
        raise SystemExit("no finished L1b chunk")
    data = {a: [] for a in ARMS}
    excl, calls = {}, 0
    for i, p in enumerate(tags):
        rows, drop = rowset(p)
        excl[p] = {"rows": len(rows), **drop}
        C, T = metrics.corpus(corp(p)), metrics.teacher(teach(p))
        calls += sum(d["n_calls"] for r in rows for d in C["rows"][r]["docs"])
        for a in ARMS:
            x = dict(metrics.load_arm(H / p, a, rows, C, T))
            x["flag"] = next_flags(p, rows, x)
            x["row"] = x["row"] + i * 1_000_000
            data[a].append(x)
    cat = {a: {k: np.concatenate([q[k] for q in v]) for k in v[0]} for a, v in data.items()}
    u = cat["U312"]
    for a in ARMS[1:]:
        if not (np.array_equal(u["row"], cat[a]["row"]) and np.array_equal(u["pos"], cat[a]["pos"])):
            raise SystemExit(f"U312 and {a} are not on the same tokens")
    fl = u["flag"]
    sels = [("decision (4|8|16|64)", (fl & DECISION) > 0)] + \
           [(f"  {k} ({b})", (fl & b) > 0) for k, b in KINDS.items()] + \
           [("all scored tokens (informational)", np.ones(fl.size, bool))]
    table = []
    for name, sel in sels:
        rec = {"tokens": name, "n": int(sel.sum()), "rows": int(np.unique(u["row"][sel]).size), "arms": {}}
        for a in ARMS:
            x = cat[a]
            rec["arms"][a] = {"kl32": float(x["kl32"][sel].mean()), "top1": float(x["agree"][sel].mean()),
                              "dnll": float(x["dnll"][sel].mean())}
        for a in ARMS[1:]:
            d = stats.paired_diff(u["kl32"][sel], cat[a]["kl32"][sel], u["row"][sel])
            rec["arms"][a]["d_u312_minus"] = {k: d[k] for k in ("mean", "lo", "hi", "excludes_zero")}
        table.append(rec)
    res = {"ts": env.now(), "chunks": tags, "rows": excl, "tool_calls": calls, "table": table}
    env.atomic_json(H / "results_s10_l1b.json", res)
    L = ["# S10 L1b: " + " vs ".join(NAME[a] for a in ARMS) + " at tool-call decision tokens (engine, teacher-forced, held-out)", "",
         "Write-up measurement (S10_EVAL_PLAN 2026-11-27; panel amendments SPRINT_LOG 2026-11-30), not a gate. "
         "d = kl32(U312) - kl32(other); 95% row-cluster CI. Lower kl32 = closer to the unpruned teacher.", "",
         f"Panel: {len(tags)} finished chunks ({', '.join(tags)}), {sum(v['rows'] for v in excl.values())} rows, "
         f"**{calls:,} held-out tool calls**. Sources are densest-first prefixes of S1 tool documents absent from every "
         "S1 panel (73% nemo2_tool in the full panel): short tool episodes, not long agentic/SWE traces.", "",
         "| tokens | n | rows | " + " | ".join(f"{NAME[a]} kl32 / top-1" for a in ARMS) + " | "
         + " | ".join(f"d vs {NAME[a]}" for a in ARMS[1:]) + " |",
         "|---|---:|---:|" + "---|" * (2 * len(ARMS) - 1)]
    f = lambda v: f"{v['kl32']:.4f} / {v['top1']:.4f}"
    g = lambda d: f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
    for r in table:
        A = r["arms"]
        L.append(f"| {r['tokens']} | {r['n']} | {r['rows']} | " + " | ".join(f(A[a]) for a in ARMS) + " | "
                 + " | ".join(g(A[a]["d_u312_minus"]) for a in ARMS[1:]) + " |")
    (REPO / "docs" / "S10_L1B.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "chunks":
        print(" ".join(chunks()))
    elif sys.argv[1] == "rows":
        r, d = rowset(sys.argv[2])
        print(",".join(map(str, r)))
        print(f"{sys.argv[2]}: {len(r)} rows, excluded {d}", file=sys.stderr)
    elif sys.argv[1] == "report":
        report()
    else:
        raise SystemExit(__doc__)
