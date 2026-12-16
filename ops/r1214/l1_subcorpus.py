#!/usr/bin/env python3
"""Lever-1 calibration corpus for 1214 (CPU): one held-in, image-free row per bucket copied out of an S1 corpus into its
own S1-layout corpus dir, so the lever-1 replay gets its OWN s03 hash + Engram gathers (s03 unit hash / engram with
V41_S1=<dst tag>, rows read from $V41_WORK/engram_rows) instead of the S1 pass's, which retire_pass.py hole-punches
for every non-held-out row. Selection = l1_gptq_overlay.cmd_prep's (default_rng(seed), one integers() draw per bucket in
bucket order over that bucket's held-in text rows), so the rows are those prep would have picked from the source corpus.

  python -I ops/r1214/l1_subcorpus.py --src $W/1214/s1/corpus_x1214 --dst $W/1214/s1/corpus_l1x1214 \
      [--buckets general,agentic,code,multilingual,math,science] [--seed 0]
  python -I ops/r1214/l1_subcorpus.py --check-engram $W/1214/s1/s03_l1x1214     # gathers present and not all-zero
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def build(a) -> None:
    src, dst = Path(a.src), Path(a.dst)
    rows = [json.loads(l) for l in open(src / "rows.jsonl")]
    rng = np.random.default_rng(a.seed)
    pick = []
    for b in a.buckets.split(","):
        cand = [R for R in rows if R["bucket"] == b and not R.get("heldout") and not R.get("images")]
        if not cand:
            raise SystemExit(f"no held-in text row in bucket {b}")
        pick.append(cand[int(rng.integers(len(cand)))])
    arr = {k: np.load(src / f"{k}.npy", mmap_mode="r") for k in ("tokens", "types", "valid")}
    out = {k: np.concatenate([np.asarray(v[R["offset"]:R["offset"] + R["length"]]) for R in pick]) for k, v in arr.items()}
    if dst.exists() and (dst / "manifest.json").exists():
        old = np.load(dst / "tokens.npy")
        if old.tobytes() != out["tokens"].tobytes():
            raise SystemExit(f"{dst} exists with different rows")
        print(f"{dst}: already built"); return
    dst.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        np.save(dst / f"{k}.npy", v)
    off = 0
    buckets = [R["bucket"] for R in pick]
    with open(dst / "rows.jsonl", "w") as fh:
        for i, R in enumerate(pick):
            fh.write(json.dumps({**{k: v for k, v in R.items() if k not in ("row", "offset", "bucket_id")}, "row": i,
                                 "bucket_id": i, "offset": off, "heldout": False, "src_row": R["row"]}) + "\n")
            off += R["length"]
    sha = hashlib.sha256(out["tokens"].tobytes()).hexdigest()
    man = {"buckets": buckets, "rows": len(pick), "tokens_total": off, "tokens_valid": int(out["valid"].sum()),
           "max_row_len": max(R["length"] for R in pick), "spec_hash": "l1-" + sha[:12], "tokens_sha256": sha,
           "from": str(src), "src_rows": [R["row"] for R in pick], "seed": a.seed}
    json.dump(man, open(dst / "manifest.json", "w"), indent=1)
    print(f"{dst}: rows {man['src_rows']} of {src.name} ({off} tok)")


def check_engram(d: Path) -> None:
    bad = []
    for L in (1, 14):
        for k in ("vals", "scales"):
            p = d / "engram" / f"L{L}_{k}.npy"
            if not p.exists():
                bad.append(f"{p} missing"); continue
            a = np.load(p, mmap_mode="r")
            per_row = a.reshape(a.shape[0], -1)
            zero = int((~per_row.any(axis=1)).sum())
            if zero:
                bad.append(f"{p}: {zero}/{a.shape[0]} all-zero rows")
    for b in bad:
        print("FAIL", b)
    print("engram gathers", "OK" if not bad else "FAIL")
    sys.exit(1 if bad else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src"); ap.add_argument("--dst")
    ap.add_argument("--buckets", default="general,agentic,code,multilingual,math,science")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-engram")
    a = ap.parse_args()
    if a.check_engram:
        return check_engram(Path(a.check_engram))
    if not (a.src and a.dst):
        ap.error("--src and --dst")
    build(a)


if __name__ == "__main__":
    main()
