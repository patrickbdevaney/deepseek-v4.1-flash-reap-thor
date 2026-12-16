#!/usr/bin/env python3
"""1214 SHIP: split the merged 14-bucket bank of the ONE S1 pass over corpus_x1214 into the two banks the 1017 tools read.

  in   $V41_WORK/s1/bank_x1214/L{L}.npz   (ops/s1/retire_pass.py x1214 merges there for a corpus whose manifest has
                                          `families`; buckets = the corpus manifest's 14 names)
  out  $V41_WORK/s03/bank/L{L}.npz        the 9 old buckets  (general ... longctx), keys as $W/s03/bank (+ x2g_in/x2g_mid)
       $V41_WORK/s1/bank/L{L}.npz         the 5 S1 buckets, names without the s1_ prefix, keys as $W/s1/bank
       $V41_WORK/s1/bank/merged.json      {"passes": [...]} as retire_pass writes it, plus the split record
       $V41_WORK/s03/bank/split.json      the same record

Bucket-axis keys (BUCKET_KEYS, axis 0 = bucket) are split EXACTLY by family. The other keys are accumulated by s03 over
every calibration token regardless of bucket (hist, osum, x2_in/x2_mid, n_tok, the shared-expert *_sh keys, F_sum/F_cnt,
rows) or are maxima (fmax, gfmax, amax_*): they cannot be split after the fact, so BOTH banks carry the whole-pass value.
For the max keys that is exact for every consumer (solver: max(old.fmax, s1.fmax)). For the additive ones each bank is
self-consistent (osum / n_tok and x2_in / n_tok are whole-pass means), but a consumer that ADDS the two banks' n_tok
(ops/s5/quant.py importance: shrinkage n / (n + 5120)) counts the pass twice; at >= 5,120 tokens per expert this moves the
shrink weight by < 0.1 for ~all experts. Recorded in split.json as `shared_keys`.

    V41_WORK=~/models/v41-work/1214 .venv/bin/python -I ops/r1214/split_bank.py [--merged DIR] [--corpus DIR] [--force]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
N_LAYERS = 40
BUCKET_KEYS = {"sum", "sq", "cnt", "nrm", "nsq", "gat", "gsq", "x2g_in", "x2g_mid"}
MAX_KEYS = {"fmax", "gfmax", "amax_in", "amax_mid", "amax_in_sh", "amax_mid_sh"}


def split_layer(z: dict, old: list[str], s1: list[str], s1_names: dict) -> tuple[dict, dict, list]:
    buckets = [str(x) for x in z["buckets"]]
    assert sorted(buckets) == sorted(old + s1) and len(buckets) == len(old) + len(s1), buckets
    io = [buckets.index(b) for b in old]
    i1 = [buckets.index(b) for b in s1]
    a, b, shared = {}, {}, []
    for k, v in z.items():
        if k == "buckets":
            continue
        if k in BUCKET_KEYS:
            assert v.shape[0] == len(buckets), (k, v.shape)
            a[k], b[k] = v[io], v[i1]
        else:
            if v.ndim and v.shape[0] == len(buckets) and len(buckets) not in (1,):
                raise SystemExit(f"key {k} {v.shape} has a bucket-sized axis 0 but is not a known bucket key")
            a[k], b[k] = v, v
            shared.append(k)
    a["buckets"] = np.array(old)
    b["buckets"] = np.array([s1_names[x] for x in s1])
    return a, b, sorted(shared)


def save(path: Path, d: dict):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **d)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=str(WORK / "s1" / "bank_x1214"))
    ap.add_argument("--corpus", default=str(WORK / "s1" / "corpus_x1214"))
    ap.add_argument("--out-s03", default=str(WORK / "s03" / "bank"))
    ap.add_argument("--out-s1", default=str(WORK / "s1" / "bank"))
    ap.add_argument("--layers", type=int, default=N_LAYERS)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    M, o3, o1 = Path(a.merged), Path(a.out_s03), Path(a.out_s1)
    man = json.load(open(Path(a.corpus) / "manifest.json"))
    old, s1 = man["families"]["old"], man["families"]["s1"]
    s1_names = man["s1_bucket_names"]
    mj = M / "merged.json"
    passes = json.load(open(mj))["passes"] if mj.exists() else []
    if not passes:
        raise SystemExit(f"{mj}: no merged pass recorded; run ops/s1/retire_pass.py first")
    for d in (o3, o1):
        if any(d.glob("L*.npz")) and not a.force:
            raise SystemExit(f"{d} already holds a bank; --force to replace")
        d.mkdir(parents=True, exist_ok=True)
    shared = None
    for L in range(a.layers):
        with np.load(M / f"L{L}.npz") as zz:
            z = {k: zz[k] for k in zz.files}
        A, B, sh = split_layer(z, old, s1, s1_names)
        shared = shared or sh
        assert sh == shared
        save(o3 / f"L{L}.npz", A)
        save(o1 / f"L{L}.npz", B)
    rec = {"passes": passes, "split_from": str(M), "corpus": str(a.corpus), "old_buckets": old,
           "s1_buckets": [s1_names[x] for x in s1], "bucket_keys_split": sorted(BUCKET_KEYS),
           "shared_keys": shared, "shared_note": "whole-pass value in BOTH banks (not separable by family); max keys exact, "
                                                 "additive keys self-consistent per bank, n_tok double-counted if summed"}
    (o1 / "merged.json").write_text(json.dumps(rec, indent=1))
    (o3 / "split.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({"layers": a.layers, "old": old, "s1": rec["s1_buckets"], "shared_keys": shared}))


if __name__ == "__main__":
    main()
