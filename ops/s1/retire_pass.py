#!/usr/bin/env python3
"""S1 data, step 5: retire one finished, validated S1 pass so the next one fits on the NVMe (60 GiB floor).

Keeps:   teacher/ (top-32, lse, nll, special log-probs, entropy), routing/ (top-6 ids + weights, all layers), the
         ledger and validation files, and the Engram rows of HELD-OUT rows (ops/lib/replay.py reads them for held-out
         replay; the other rows' ranges are hole-punched, so offsets stay global and the files stay valid memmaps).
Merges:  bank/L*.npz into the running total $V41_WORK/s1/bank/L*.npz (sum; max for the amax/fmax keys, as
         ops/dom/passes.py merge), recorded in bank/merged.json, then deletes the pass's own bank npz.
         A pass whose rows are all held out (the DSML slice) is never merged: its accumulators are zero by design.
Deletes: h.npy, pre_mix.npy (the residual stream, ~41 KB/token), journal/, state/.

    .venv/bin/python ops/s1/retire_pass.py <tag>
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
MAX_KEYS = {"fmax", "gfmax", "amax_in", "amax_mid", "amax_in_sh", "amax_mid_sh"}
N_COLS = 24


def punch(path: Path, keep: list[tuple[int, int]], row_bytes: int) -> int:
    """Hole-punch every byte range of the .npy data that is not in `keep` (token ranges). Returns bytes punched."""
    a = np.load(path, mmap_mode="r")
    data_off = a.offset
    del a
    size = path.stat().st_size
    keep = sorted(keep)
    gaps, cur = [], 0
    for a, b in keep:
        if a > cur:
            gaps.append((cur, a))
        cur = max(cur, b)
    end_tok = (size - data_off) // row_bytes
    if cur < end_tok:
        gaps.append((cur, end_tok))
    done = 0
    for a, b in gaps:
        off, ln = data_off + a * row_bytes, (b - a) * row_bytes
        subprocess.run(["fallocate", "--punch-hole", "--keep-size", "-o", str(off), "-l", str(ln), str(path)], check=True)
        done += ln
    return done


def main():
    tag = sys.argv[1]
    C, D = WORK / "s1" / f"corpus_{tag}", WORK / "s1" / f"s03_{tag}"
    led = json.load(open(D / "s03_ledger.json"))
    if not led.get("head", {}).get("done"):
        raise SystemExit(f"{D}: head unit not done; refusing to retire")
    val = json.load(open(D / "validation.json"))
    if val.get("hard_failures"):
        raise SystemExit(f"{D}: validation has hard failures {val['hard_failures']}; refusing to retire")
    rows = [json.loads(l) for l in open(C / "rows.jsonl")]
    held = [(r["offset"], r["offset"] + r["length"]) for r in rows if r["heldout"]]
    all_held = len(held) == len(rows)
    log = {"tag": tag, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    # 1. bank -> running total
    bank = D / "bank"
    if not all_held and any(bank.glob("L*.npz")):
        out = WORK / "s1" / "bank"
        # 1214 SHIP: a mixed-family corpus (manifest `families`, ops/r1214/corpus_x1214.py) merges into its own
        # bank_<tag>; ops/r1214/split_bank.py then writes the s03 + s1 banks the solver reads. 1017 corpora: unchanged.
        if "families" in json.load(open(C / "manifest.json")):
            out = WORK / "s1" / f"bank_{tag}"
        out.mkdir(exist_ok=True)
        mj = out / "merged.json"
        merged = json.load(open(mj)) if mj.exists() else {"passes": []}
        if tag not in merged["passes"]:
            for L in range(40):
                with np.load(bank / f"L{L}.npz") as z:
                    cur = {k: z[k] for k in z.files}
                tot = out / f"L{L}.npz"
                if tot.exists():
                    with np.load(tot) as z:
                        acc = {k: z[k] for k in z.files}
                    assert list(acc["buckets"]) == list(cur["buckets"]), "bucket order differs between passes"
                    for k, v in cur.items():
                        if k in ("buckets",):
                            continue
                        acc[k] = np.maximum(acc[k], v) if k in MAX_KEYS else acc[k] + v
                else:
                    acc = cur
                np.savez(out / f"L{L}.tmp.npz", **acc)
                os.replace(out / f"L{L}.tmp.npz", tot)
            merged["passes"].append(tag)
            mj.write_text(json.dumps(merged, indent=1))
        for p in bank.glob("L*.npz"):
            p.unlink()
        log["bank"] = f"merged into {out}"
    # 2. stream and transient state
    freed = 0
    for x in ("h.npy", "pre_mix.npy", "journal", "state"):
        p = D / x
        if p.is_dir():
            freed += sum(f.stat().st_size for f in p.rglob("*") if f.is_file()); shutil.rmtree(p)
        elif p.exists():
            freed += p.stat().st_blocks * 512; p.unlink()
    # 3. Engram rows: keep held-out rows only
    eg = D / "engram"
    punched = 0
    if eg.is_dir() and not all_held:
        for f in sorted(eg.glob("L*_*.npy")):
            a = np.load(f, mmap_mode="r")
            rb = a.shape[1] * a.itemsize * N_COLS          # bytes per token: 24 columns per token
            del a
            punched += punch(f, held, rb)
    log.update(freed_bytes=freed, engram_punched_bytes=punched)
    (D / "retired.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log))


if __name__ == "__main__":
    main()
