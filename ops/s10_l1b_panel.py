#!/usr/bin/env python3
"""S10 L1b step 2: build the held-out tool-call panel as consecutive teacher-pass corpora (CPU only).

Registered in docs/SPRINT_LOG.md (2026-11-30 10:14, amended 10:30 and 11:17) before any teacher data:
- Panel = the density probe's candidates (ops/logs/s10_l1b_density.json, already sorted densest-first), in that
  order, up to the probe's token budget. Every row is held out (never calibrates anything).
- Each document is re-rendered by the S1 Renderer (build_corpus.render_doc, strict DSML round trip, the S1 doc cap)
  and cut at the densest prefix that ends on an assistant EOS, recomputed on this exact render (best_prefix). The
  cut is a token prefix of the full render, so its text is a prefix of the rendered conversation.
- Prefixes are packed into 8,192-token rows by the S1 Packer, and rows are split, in order, into corpora of at most
  --chunk-tokens tokens: $V41_WORK/s1/corpus_l1b_a, _b, ... (write_corpus, heldout_all=True; refuses to overwrite).

Run (never beside a model process):
  systemd-run --user --scope -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/s10_l1b_panel.py
"""
from __future__ import annotations

import argparse
import json
import string
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "ops" / "s1"))
sys.path.insert(0, str(REPO / "ops"))
import build_corpus as B  # noqa: E402
from s10_l1b_density import DOC_CAP, best_prefix  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--density", default=str(REPO / "ops" / "logs" / "s10_l1b_density.json"))
    ap.add_argument("--chunk-tokens", type=int, default=90_000)
    ap.add_argument("--out", default=str(REPO / "ops" / "logs" / "s10_l1b_panel.json"))
    a = ap.parse_args()
    t0 = time.time()
    dj = json.load(open(a.density))
    budget = dj["budget"]
    want, tok = [], 0
    for s, did, t, c, _, _ in dj["candidates"]:          # densest-first, as the probe packed them
        if tok + t > budget:
            break
        want.append((s, str(did))); tok += t
    order = {k: i for i, k in enumerate(want)}
    print(f"[l1b-panel] {len(want)} candidate docs, {tok:,} est. tokens (budget {budget:,})", flush=True)

    rej = Counter()
    docs = {}
    for s in sorted({s for s, _ in want}):
        it = B.read_swe(rej) if s == "swe_rebench" else B.read_nemo(s, rej)
        for d in it:
            k = (s, str(d["id"]))
            if k in order:
                docs[k] = d
    missing = [k for k in want if k not in docs]
    if missing:
        raise SystemExit(f"[l1b-panel] STOP: {len(missing)} picked docs not found in the sources, e.g. {missing[:3]}")

    R = B.Renderer()
    P = B.Packer("toolcall", R, B.ROW)
    bad = Counter()
    calls = 0
    for k in want:
        d = docs[k]
        rd, why = B.render_doc(R, d, DOC_CAP.get(k[0], 4096))
        if rd is None:
            bad[f"{k[0]}: {why.split(':')[0]}"] += 1
            continue
        fl = np.asarray(rd["flags"], np.uint8)
        bp = best_prefix(fl)
        if bp is None:
            bad[f"{k[0]}: no call before an assistant EOS"] += 1
            continue
        n, c = bp
        ids = list(rd["ids"][:n])
        cut = {"ids": ids, "flags": fl[:n], "n_calls": c, "truncated": rd["truncated"] or n < len(rd["ids"]),
               "n_dsml": sum(1 for x in ids if x == R.dsml_id)}
        P.add(d, cut)
        if P.reject:
            raise SystemExit(f"[l1b-panel] STOP: packer rejected {dict(P.reject)} at {k}")
        calls += c
    rows = [r for r in P.rows if r["ids"]]
    T = sum(len(r["ids"]) for r in rows)
    print(f"[l1b-panel] rendered: {len(want) - sum(bad.values())} docs, {calls:,} calls, {len(rows)} rows, "
          f"{T:,} tokens; render failures {dict(bad)} ({time.time() - t0:.0f}s)", flush=True)

    chunks, cur, ct = [], [], 0
    for r in rows:
        if cur and ct + len(r["ids"]) > a.chunk_tokens:
            chunks.append(cur); cur, ct = [], 0
        cur.append(r); ct += len(r["ids"])
    if cur:
        chunks.append(cur)
    if len(chunks) > 26:
        raise SystemExit(f"[l1b-panel] STOP: {len(chunks)} chunks > 26 tags")
    summary = {"density": a.density, "chunk_tokens": a.chunk_tokens, "docs": len(want) - sum(bad.values()),
               "render_failures": dict(bad), "calls": calls, "rows": len(rows), "tokens": T, "chunks": []}
    cum_calls = 0
    for i, ch in enumerate(chunks):
        tag = f"l1b_{string.ascii_lowercase[i]}"
        c = sum(x["n_calls"] for r in ch for x in r["docs"])
        cum_calls += c
        man = B.write_corpus(B.S1 / f"corpus_{tag}", [("toolcall", r) for r in ch], True,
                             {"role": "S10 L1b held-out tool-call panel chunk (all rows held out; densest-first "
                                      "prefixes of docs absent from every S1 panel)",
                              "chunk": i, "density_probe": "ops/logs/s10_l1b_density.json"})
        rec = {"tag": tag, "rows": man["rows"], "tokens": man["tokens_total"], "calls": c, "cum_calls": cum_calls,
               "decision_tokens": man["totals"].get("decision_tokens", 0), "tokens_sha256": man["tokens_sha256"]}
        summary["chunks"].append(rec)
        print(f"[l1b-panel] {rec}", flush=True)
    Path(a.out).write_text(json.dumps(summary, indent=1))
    print(f"[l1b-panel] done {len(chunks)} chunks ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
