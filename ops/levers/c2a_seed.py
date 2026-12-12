#!/usr/bin/env python3
"""C2a P384L-C154 seed (amendment 12-08b): per layer, the C hottest experts by routing frequency over the s03
calibration traces ($W/s03/routing/L{L}_idx.npy; the traces U312 was built from, disjoint from Gate 0's scored rows).
Order hottest -> coldest, ties by ascending id. Output ops/levers/c2a_seed_c154.json with a sha256 of the canonical lists.
CPU only. Usage: python -I ops/levers/c2a_seed.py [C]"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

C = int(sys.argv[1]) if len(sys.argv) > 1 else 154
R = Path.home() / "models/v41-work/s03/routing"
E, NL, CH = 384, 40, 1 << 22
seed, cover = {}, []
for L in range(NL):
    a = np.load(R / f"L{L}_idx.npy", mmap_mode="r").reshape(-1)
    cnt = np.zeros(E, np.int64)
    for i in range(0, a.size, CH):
        cnt += np.bincount(np.asarray(a[i:i + CH]), minlength=E)
    order = sorted(range(E), key=lambda e: (-int(cnt[e]), e))[:C]
    seed[str(L)] = order
    cover.append(float(cnt[order].sum() / cnt.sum()))
canon = json.dumps(seed, sort_keys=True, separators=(",", ":")).encode()
out = {"C": C, "order": "hottest_first", "source": "s03 routing traces, all tokens, per-layer bincount of top-6 ids",
       "static_mass_covered_mean": float(np.mean(cover)), "static_mass_covered_min": float(np.min(cover)),
       "sha256": hashlib.sha256(canon).hexdigest(), "seed": seed}
p = Path(__file__).with_name(f"c2a_seed_c{C}.json")
p.write_text(json.dumps(out) + "\n")
print(p, out["sha256"], round(out["static_mass_covered_mean"], 4), round(out["static_mass_covered_min"], 4))
