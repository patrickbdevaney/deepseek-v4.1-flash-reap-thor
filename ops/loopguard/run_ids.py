#!/usr/bin/env python3
"""Run a named ITEM SUBSET of a suite with ops/eval/run.py's own run_suite (same prompts, scorer, identity checks,
result format). Used by the A1 gate: only the items where the frozen detector fires are re-run.

  run_ids.py SUITE --ids-json FILE --url URL --expect-model ID --tag TAG --n N --gen-override JSON

FILE = {"<suite>": ["id", ...], ...}. --n / --gen-override must be the baseline header's argv values (memory note:
replay the baseline argv): the subset is taken from the SAME select(n) list, and every requested id must be in it.
The header's argv names the ids file; item_ids_sha256 is the subset's own hash (pairing is by item id).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ops.eval import common as C  # noqa: E402
from ops.eval import run as R  # noqa: E402
from ops.eval.suites import load_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("--ids-json", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--expect-model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--gen-override", default=None)
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()
    ids = json.loads(Path(a.ids_json).read_text())
    ids = ids.get("fired", ids).get(a.suite, [])
    if not ids:
        print(f"[run_ids] {a.suite}: no ids, nothing to run")
        return
    s = load_all()[a.suite]
    full = s.select(a.n)
    have = {it["id"] for it in full}
    missing = [i for i in ids if i not in have]
    if missing:
        raise SystemExit(f"{a.suite}: ids not in select({a.n}): {missing[:5]} (+{len(missing) - 5 if len(missing) > 5 else 0})")
    want = set(ids)
    sub = [it for it in full if it["id"] in want]
    s.select = lambda n=None, include_broken=False: sub          # instance override: run_suite sees the subset
    out = C.RESULTS / a.tag / f"{s.name}.jsonl"
    a.out = None
    print(f"[run_ids] {a.suite}: {len(sub)} of {len(full)} items -> {out}", flush=True)
    summ = R.run_suite(s, C.Server(a.url, timeout=a.timeout), a, out)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
