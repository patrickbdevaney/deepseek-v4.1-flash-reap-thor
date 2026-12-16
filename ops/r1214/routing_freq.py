#!/usr/bin/env python3
"""1214 SHIP (coordinator amendment 2): per-expert routing frequencies from the S1 pass over corpus_x1214, for the
resident-set / cache solver. Reads $V41_WORK/s1/s03_x1214/routing/L{L}_idx.npy (top-k ids per token; kept by retire)
-> $V41_WORK/s1/routing_freq_x1214.npz: counts[L, bucket, E] (calibration rows), counts_heldout[L, E], per-layer token
totals, bucket names; slots counted (each token contributes top-k). CPU, mmap, chunked."""
import json, os, sys
from pathlib import Path
import numpy as np
W = Path(os.environ["V41_WORK"]); D = W / "s1" / "s03_x1214"; C = W / "s1" / "corpus_x1214"
rows = [json.loads(l) for l in open(C / "rows.jsonl")]
buckets = sorted({r["bucket"] for r in rows}); bi = {b: i for i, b in enumerate(buckets)}
cfg = json.load(open(Path(os.environ["V41_SRC"]) / "inference" / "config.json"))
E, NL = cfg["n_routed_experts"], cfg["n_layers"]
cnt = np.zeros((NL, len(buckets), E), np.int64); cho = np.zeros((NL, E), np.int64); ntok = np.zeros((NL, len(buckets)), np.int64)
for L in range(NL):
    idx = np.load(D / "routing" / f"L{L}_idx.npy", mmap_mode="r")
    for r in rows:
        a = np.asarray(idx[r["offset"]:r["offset"] + r["length"]]).astype(np.int64).ravel()
        a = a[(a >= 0) & (a < E)]
        c = np.bincount(a, minlength=E)
        if r.get("heldout"):
            cho[L] += c
        else:
            cnt[L, bi[r["bucket"]]] += c; ntok[L, bi[r["bucket"]]] += r["length"]
    print(f"L{L} done", flush=True)
np.savez(W / "s1" / "routing_freq_x1214.npz", counts=cnt, counts_heldout=cho, tokens=ntok, buckets=np.array(buckets),
         topk=idx.shape[1] if idx.ndim == 2 else 1)
print("routing_freq_x1214.npz written", cnt.sum())
