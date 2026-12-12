"""FP-9 pooltest verdict (rule registered in SPRINT_LOG 2026-12-07 tick 175, before data).
  python3 -I ops/gguf/pooltest_compare.py <dir with logits_<arm>_<be>.f32> <n_vocab> <out.json>
R1 (gating): S == U bit-identical, on cpu and on cuda.
R2 (gating): P vs U on cpu and on cuda: top-1 identical at every position AND max|dlogit| <= 1e-3 * max|logit_U|.
Reported only: bit-identical position fraction of P vs U; R arm finite + cpu-vs-cuda top-1 agreement; U cpu-vs-cuda.
"""
import json
import sys
from pathlib import Path

import numpy as np

D, NV, OUTJ = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]


def ld(arm, be):
    a = np.fromfile(D / f"logits_{arm}_{be}.f32", dtype=np.float32)
    return a.reshape(-1, NV)


def cmp(a, b):
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"n_pos": int(a.shape[0]), "bit_identical": bool(np.array_equal(a.view(np.uint32), b.view(np.uint32))),
            "pos_bit_identical": int(sum(np.array_equal(a[i].view(np.uint32), b[i].view(np.uint32))
                                         for i in range(a.shape[0]))),
            "top1_agree": int((a.argmax(1) == b.argmax(1)).sum()), "max_abs": float(d.max()),
            "max_abs_ref": float(np.abs(b).max()), "finite": bool(np.isfinite(a).all() and np.isfinite(b).all())}


res, ok = {}, True
for be in ("cpu", "cuda"):
    U = ld("U", be)
    r1 = cmp(ld("S", be), U)
    r2 = cmp(ld("P", be), U)
    r2["pass"] = r2["finite"] and r2["top1_agree"] == r2["n_pos"] and r2["max_abs"] <= 1e-3 * r2["max_abs_ref"]
    r1["pass"] = r1["bit_identical"]
    res[f"R1_{be}"], res[f"R2_{be}"] = r1, r2
    ok &= r1["pass"] and r2["pass"]
res["U_cpu_vs_cuda"] = cmp(ld("U", "cuda"), ld("U", "cpu"))
try:
    res["R_cpu_vs_cuda"] = cmp(ld("R", "cuda"), ld("R", "cpu"))
except FileNotFoundError as e:
    res["R_cpu_vs_cuda"] = f"missing: {e}"
res["verdict"] = "PASS" if ok else "FAIL"
json.dump(res, open(OUTJ, "w"), indent=1)
print(f"[pooltest] verdict {res['verdict']}")
print(json.dumps(res))
