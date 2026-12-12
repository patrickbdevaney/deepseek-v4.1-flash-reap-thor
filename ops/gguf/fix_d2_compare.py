#!/usr/bin/env python3
"""D3 diagnostic (SPRINT_LOG 2026-12-08/09 "D3 = MoE CUDA fix + re-validation"): DIAGNOSTIC ONLY, NOT A GATE.

Compares the post-fix CUDA dump (d3_cuda.*, written by ops/gguf/fix_check_gpu.sh with the fork at
v41-moe-cuda-fix) against the EXISTING pre-fix CPU dump of D2 (d2_cpu.*; same GGUF, same 256 tokens, same
LD_DUMP names) and, for context, the pre-fix CUDA dump (d2_cuda.*). CPU reads only; numpy over .bin files.
  python fix_d2_compare.py N   -> $W/gguf/kl_diag/d3.json + stdout
Printed per tensor: rel = ||x - cpu|| / ||cpu||, for the fixed CUDA (new) and the old CUDA (old), plus the
per-row max for contiguous [*, N] f32 tensors; routing top-k set agreement vs CPU for layers 0-3; and logits
mean KL(cpu || cuda) / top-1 agreement over the N positions. The registered decision is gguf_validate (G1-G3
+ S1/S2), never these numbers.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

import os
D = Path(os.environ.get("FIX_D3_DIR", str(Path.home() / "models/v41-work/gguf/kl_diag")))
DT = {"f32": np.float32, "f16": np.float16, "i32": np.int32}
VOCAB, E, K = 129280, 312, 6


def meta(arm):
    out = []
    for ln in (D / f"{arm}.meta").read_text(errors="replace").splitlines():
        m = re.search(r"dump (\S+) k (\d+) type (\S+) ne (\d+) (\d+) (\d+) (\d+) contiguous (\d)", ln)
        if m:
            out.append((m[1], int(m[2]), m[3], [int(m[i]) for i in range(4, 8)], int(m[8])))
    return out


def rel(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.linalg.norm((a - b)[ok]) / (np.linalg.norm(b[ok]) or 1.0)), int((~ok).sum())


def main():
    N = int(sys.argv[1])
    rows = []
    for n, k, t, ne, c in meta("d3_cuda"):
        if n.startswith("ffn_moe_topk") or t not in DT:
            continue
        fn, fp, fo = (D / f"{p}.f32.{n}.{k}.bin" for p in ("d3_cuda", "d2_cpu", "d2_cuda"))
        r = {"name": n, "k": k, "ne": ne}
        if not fp.exists():
            r["skip"] = "no cpu dump"; rows.append(r); continue
        a, b = np.fromfile(fn, DT[t]).astype(np.float64), np.fromfile(fp, DT[t]).astype(np.float64)
        if a.size != b.size:
            r["skip"] = f"size {a.size} vs {b.size}"; rows.append(r); continue
        r["rel_new"], r["nonfinite_new"] = rel(a, b)
        if fo.exists():
            r["rel_old"] = rel(np.fromfile(fo, DT[t]).astype(np.float64), b)[0]
        if c and t == "f32" and ne[1] == N and ne[2] == ne[3] == 1 and a.size == N * ne[0]:
            A, B = a.reshape(N, ne[0]), b.reshape(N, ne[0])
            rr = np.linalg.norm(A - B, axis=1) / np.maximum(np.linalg.norm(B, axis=1), 1e-30)
            r["rel_row_max_new"] = float(rr.max()); r["rel_row_argmax_new"] = int(rr.argmax())
        rows.append(r)
    topk = {}
    for L in range(4):
        fa, fb = D / f"d3_cuda.f32.ffn_moe_topk-{L}.0.bin", D / f"cpu.f32.ffn_moe_topk-{L}.0.bin"
        if fa.exists() and fb.exists():
            a, b = np.fromfile(fa, np.int32), np.fromfile(fb, np.int32)
            sa = [set(a[i * E:i * E + K]) for i in range(N)]
            sb = [set(b[i * E:i * E + K]) for i in range(N)]
            topk[L] = float(np.mean([x == y for x, y in zip(sa, sb)]))
    lg = {}
    fa, fb, fo = D / "d3_cuda.f32", D / "d2_cpu.f32", D / "d2_cuda.f32"
    if fa.exists() and fb.exists() and fa.stat().st_size == fb.stat().st_size:
        P = np.memmap(fb, np.float32, "r").reshape(-1, VOCAB)
        for tag, f in (("new", fa), ("old", fo)):
            if not f.exists():
                continue
            Q = np.memmap(f, np.float32, "r").reshape(-1, VOCAB)
            kl, agree = [], []
            for i in range(P.shape[0]):
                p = P[i].astype(np.float64); q = Q[i].astype(np.float64)
                lp = p - p.max(); lp -= np.log(np.exp(lp).sum())
                lq = q - q.max(); lq -= np.log(np.exp(lq).sum())
                kl.append(float((np.exp(lp) * (lp - lq)).sum())); agree.append(bool(p.argmax() == q.argmax()))
            lg[tag] = {"kl_cpu_cuda_mean": float(np.mean(kl)), "kl_max": float(np.max(kl)),
                       "top1_agree": float(np.mean(agree))}
    res = {"n": N, "diagnostic_only": True, "rows": rows, "topk_set_agree_vs_cpu": topk, "logits": lg}
    (D / "d3.json").write_text(json.dumps(res, indent=1))
    print("[fix-d3] per-layer ffn_moe_out rel vs CPU (diagnostic, not a gate): new (fixed CUDA) | old (pre-fix CUDA)")
    for r in rows:
        if r["name"].startswith("ffn_moe_out-"):
            print(f"[fix-d3]   {r['name']:>16} new {r.get('rel_new', float('nan')):.4e}  old {r.get('rel_old', float('nan')):.4e}"
                  f"  rowmax_new {r.get('rel_row_max_new')} {r.get('skip', '')}")
    print("[fix-d3] all dumped tensors:")
    for r in rows:
        print(f"[fix-d3]   {r['name']:>16} new {r.get('rel_new', float('nan')):.3e} old {r.get('rel_old', float('nan')):.3e} {r.get('skip', '')}")
    print(f"[fix-d3] routing top-k set agreement vs CPU, layers 0-3: {topk}  (pre-fix CUDA: 0.98/0.88/0.77/0.69)")
    print(f"[fix-d3] logits vs CPU: {lg}")


if __name__ == "__main__":
    main()
