#!/usr/bin/env python3
"""S10 L1b step 1: CPU density probe over the S1 tool sources (S10_EVAL_PLAN.md, "L1b", cost cap registered 11-27).

Goal: log, BEFORE any teacher run, how many held-out tool calls fit in the registered 24 h teacher cap.

- Candidates: every document of the S1 tool sources (nemo2_tool/agent/search, nemo1_tool/agent, swe_rebench) that is
  absent from EVERY existing S1 panel (union of docs in $V41_WORK/s1/**/rows.jsonl).
- Each candidate is rendered by the S1 Renderer (checkpoint encoding.py + tokenizer, strict DSML round trip) at the
  S1 per-source doc cap, exactly as build_corpus.py would. Rejections are counted, not hidden.
- Per document the densest prefix that ends on an assistant EOS is found from the flags (calls = runs of the
  tool-name bit 4 inside assistant turns; ends = bit 64). This is an ESTIMATE of what the real build renders: in
  thinking mode earlier reasoning can be dropped from a shorter render, so a prefix's token count can differ a little.
- Greedy pack: densest prefixes first until the token budget. Budget = 24 h x teacher rate; the plan's rate is
  "~4 h per 300k tokens" (an estimate, registered in the plan) -> 1.8M tokens. --rate overrides it.

Run (never beside a model process):
  systemd-run --user --scope -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/s10_l1b_density.py \
      --out docs/S10_L1B_DENSITY.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "ops" / "s1"))
import build_corpus as B  # noqa: E402

SOURCES = ["nemo2_tool", "nemo2_agent", "nemo2_search", "nemo1_tool", "nemo1_agent", "swe_rebench"]
DOC_CAP = {"swe_rebench": B.ROW}   # the S1 slice caps: 4096 for nemo sources, a full row for swe


def used_docs() -> set:
    used = set()
    for f in B.S1.rglob("rows.jsonl"):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            for d in r.get("docs", []):
                used.add((d["source"], str(d["id"])))
    return used


def best_prefix(fl: np.ndarray):
    """(tokens, calls) of the prefix with the most calls per token, ending on an assistant EOS after >= 1 call."""
    name = (fl & B.F_NAME) > 0
    starts = np.flatnonzero(name & ~np.concatenate([[False], name[:-1]]))
    ends = np.flatnonzero((fl & B.F_EOS) > 0)
    best = None
    for e in ends:
        c = int((starts < e).sum())
        if c == 0:
            continue
        t = int(e) + 1
        if best is None or c / t > best[1] / best[0]:
            best = (t, c)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-docs", type=int, default=4000, help="candidate docs rendered per source (probe bound)")
    ap.add_argument("--target", type=int, default=2000)
    ap.add_argument("--floor", type=int, default=1000)
    ap.add_argument("--cap-hours", type=float, default=24.0)
    ap.add_argument("--rate", type=float, default=300_000 / (4 * 3600), help="teacher tok/s (plan estimate)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    t0 = time.time()
    R = B.Renderer()
    used = used_docs()
    rej, seen, cands = Counter(), Counter(), []
    per = {}
    for s in SOURCES:
        it = B.read_swe(rej) if s == "swe_rebench" else B.read_nemo(s, rej)
        n_total = n_used = n_rendered = 0
        for d in it:
            n_total += 1
            if (s, str(d["id"])) in used:
                n_used += 1
                continue
            if n_rendered >= a.max_docs:
                continue          # keep counting the source's size, stop rendering
            n_rendered += 1
            rd, why = B.render_doc(R, d, DOC_CAP.get(s, 4096))
            if rd is None:
                rej[f"{s}: {why.split(':')[0]}"] += 1
                continue
            bp = best_prefix(np.asarray(rd["flags"], np.uint8))
            if bp is None:
                rej[f"{s}: no call before an assistant EOS"] += 1
                continue
            cands.append((s, str(d["id"]), bp[0], bp[1], len(rd["ids"]), rd["n_calls"]))
            seen[s] += 1
        per[s] = {"docs_total": n_total, "docs_in_s1_panels": n_used, "rendered": n_rendered, "ok": seen[s]}
        print(f"[l1b] {s}: {per[s]} ({time.time() - t0:.0f}s)", flush=True)
    budget = int(a.cap_hours * 3600 * a.rate)
    cands.sort(key=lambda c: -c[3] / c[2])
    tok = calls = 0
    picked = Counter()
    tok_for_target = None
    for s, _, t, c, _, _ in cands:
        if tok + t > budget:
            break
        tok += t; calls += c; picked[s] += c
        if tok_for_target is None and calls >= a.target:
            tok_for_target = tok
    # sample-bounded: extrapolate unrendered docs at each source's sampled yield (marked as an estimate)
    lines = [f"# S10 L1b density probe", "",
             f"Written {time.strftime('%Y-%m-%d %H:%M %Z')} by ops/s10_l1b_density.py ({time.time() - t0:.0f} s, CPU only).",
             "", f"- Teacher budget: {a.cap_hours:g} h x {a.rate:.2f} tok/s (plan estimate, ~4 h per 300k tokens) = "
             f"**{budget:,} tokens**.",
             f"- Candidates rendered: {len(cands):,} documents absent from every S1 panel "
             f"(up to {a.max_docs} rendered per source).",
             f"- **Achievable held-out tool calls inside the cap (densest prefixes first): {calls:,}** in {tok:,} tokens"
             + (f"; the {a.target:,}-call target is reached at {tok_for_target:,} tokens." if tok_for_target else
                f"; the {a.target:,}-call target is NOT reached inside the cap."),
             f"- Registered rule: target {a.target:,}, floor {a.floor:,}. Verdict: "
             + ("**target reachable**" if calls >= a.target else
                ("**below target, above floor: L1b reports at the achieved count**" if calls >= a.floor else
                 "**below the 1,000 floor: L1b cannot run as registered**")),
             "- Prefix token counts are an estimate (rendered once; a shorter render can differ slightly in thinking "
             "mode). The panel build re-renders every prefix exactly.", "",
             "| source | docs | in S1 panels | rendered | ok | calls picked | mean calls/1k tok (ok docs) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for s in SOURCES:
        cs = [c for c in cands if c[0] == s]
        dens = 1000 * sum(c[3] for c in cs) / max(1, sum(c[2] for c in cs))
        p = per[s]
        lines.append(f"| {s} | {p['docs_total']:,} | {p['docs_in_s1_panels']:,} | {p['rendered']:,} | {p['ok']:,} | "
                     f"{picked[s]:,} | {dens:.2f} |")
    lines += ["", "Rejections: " + ", ".join(f"{k} {v}" for k, v in sorted(rej.items())), ""]
    Path(a.out).write_text("\n".join(lines))
    if a.json:
        Path(a.json).write_text(json.dumps({"budget": budget, "calls": calls, "tokens": tok,
                                            "tokens_for_target": tok_for_target, "per_source": per,
                                            "picked": dict(picked), "rejections": dict(rej),
                                            "candidates": cands}, indent=0))
    print("\n".join(lines[:9]), flush=True)


if __name__ == "__main__":
    main()
