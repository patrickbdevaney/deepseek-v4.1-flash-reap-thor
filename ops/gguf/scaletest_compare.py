"""FP-9 scaletest verdict (rule registered SPRINT_LOG 2026-12-07 tick 177, before data).
For each backend b in {cpu, cuda} and tensor X in {q-0, attn_wo_a-0, attn_out-0, ffn_shexp-0}: N_b vs F_b
  rel = ||N - F||_F / ||F||_F <= 0.05,  cos(N, F) >= 0.998,  norm ratio ||N||/||F|| in [0.95, 1.05], all finite.
PASS = every (b, X) passes. Reported only: final-logit top-1 agreement N vs F per backend.
  python3 -I scaletest_compare.py <outdir> <verdict.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1]) / "dump"
NAMES = ["q-0", "attn_wo_a-0", "attn_out-0", "ffn_shexp-0"]
res, ok = {}, True
for b in ("cpu", "cuda"):
    for x in NAMES:
        fn, ff = D / f"N_{b}.{x}.0.bin", D / f"F_{b}.{x}.0.bin"
        if not (fn.exists() and ff.exists()):
            res[f"{b}/{x}"] = {"missing": True, "pass": False}
            ok = False
            continue
        n = np.fromfile(fn, np.float32).astype(np.float64)
        f = np.fromfile(ff, np.float32).astype(np.float64)
        r = {"n": int(f.size), "finite": bool(np.isfinite(n).all() and np.isfinite(f).all())}
        if n.size != f.size or not r["finite"]:
            r["pass"] = False
        else:
            nf = np.linalg.norm(f)
            r.update(rel=float(np.linalg.norm(n - f) / nf), cos=float(n @ f / (np.linalg.norm(n) * nf)),
                     ratio=float(np.linalg.norm(n) / nf), max_abs=float(np.abs(n - f).max()))
            r["pass"] = r["rel"] <= 0.05 and r["cos"] >= 0.998 and 0.95 <= r["ratio"] <= 1.05
        ok &= r["pass"]
        res[f"{b}/{x}"] = r
for b in ("cpu", "cuda"):
    ln, lf = D / f"N_{b}", D / f"F_{b}"
    if ln.exists() and lf.exists():
        a, c = np.fromfile(ln, np.float32), np.fromfile(lf, np.float32)
        nv = a.size // 192
        if a.size == c.size and nv * 192 == a.size:
            res[f"{b}/logits_top1_agree"] = int((a.reshape(192, nv).argmax(1) == c.reshape(192, nv).argmax(1)).sum())
res["verdict"] = "PASS" if ok else "FAIL"
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
print(json.dumps(res))
