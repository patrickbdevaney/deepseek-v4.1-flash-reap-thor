#!/usr/bin/env python3
"""gguf_validate FAIL diagnosis D2 (registered SPRINT_LOG 2026-12-08 tick 201, before any D2 data; diagnostic, NOT a gate).

D1 (tick 201) put the defect in the fork's CUDA path (cpu spike-mean kl32 1.16 ~ engine 0.87, cuda 3.20) with
routing diverging cuda-vs-cpu from layer 1 (rows equal 0.98 / 0.88 / 0.77 / 0.69 at layers 0-3).
D2 dumps the named intermediate tensors of layers 0-3 on CUDA (ngl 99) and CPU (ngl 0) for the same 256 tokens and
reports, in graph order, rel = ||cuda - cpu|| / ||cpu|| per tensor (over the dumped span; also over the D1 spike rows
when the tensor is contiguous f32 with ne1 == N).
  report N   -> $W/gguf/kl_diag/d2.json + stdout
Reading rule (fixed before data): suspect = the FIRST tensor in graph order with rel > 1e-2 AND rel >= 10x the rel of
the previous dumped tensor; its producing op is the D3 target. No tensor > 1e-2 in layers 0-3 -> report as found
(defect is outside the dumped set), extend the dump set.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

D = Path.home() / "models/v41-work/gguf/kl_diag"
SPIKES = [9, 93, 102, 140, 141, 152, 162, 171]
DT = {"f32": np.float32, "f16": np.float16, "i32": np.int32}


def meta(arm):
    out = []
    for ln in (D / f"d2_{arm}.meta").read_text(errors="replace").splitlines():
        m = re.search(r"dump (\S+) k (\d+) type (\S+) ne (\d+) (\d+) (\d+) (\d+) contiguous (\d)", ln)
        if m:
            out.append((m[1], int(m[2]), m[3], [int(m[i]) for i in range(4, 8)], int(m[8])))
    return out


def main():
    N = int(sys.argv[2])
    mc = {(n, k): (t, ne, c) for n, k, t, ne, c in meta("cuda")}
    rows = []
    prev = None
    for n, k, t, ne, c in meta("cpu"):            # graph order of the CPU arm
        fc, fp = D / f"d2_cuda.f32.{n}.{k}.bin", D / f"d2_cpu.f32.{n}.{k}.bin"
        r = {"name": n, "k": k, "type": t, "ne": ne, "contig": c}
        if (n, k) not in mc or not fc.exists() or t not in DT or mc[(n, k)][0] != t:
            r["skip"] = "missing/type"; rows.append(r); continue
        a, b = np.fromfile(fc, DT[t]).astype(np.float64), np.fromfile(fp, DT[t]).astype(np.float64)
        if a.size != b.size:
            r["skip"] = f"size {a.size} vs {b.size}"; rows.append(r); continue
        ok = np.isfinite(a) & np.isfinite(b)
        r["nonfinite"] = int((~ok).sum())
        den = np.linalg.norm(b[ok]) or 1.0
        r["rel"] = float(np.linalg.norm((a - b)[ok]) / den)
        if c and t == "f32" and ne[1] == N and a.size == N * ne[0] * ne[2] * ne[3] and ne[2] == ne[3] == 1:
            A, B = a.reshape(N, ne[0]), b.reshape(N, ne[0])
            rr = np.linalg.norm(A - B, axis=1) / np.maximum(np.linalg.norm(B, axis=1), 1e-30)
            r["rel_row_median"] = float(np.median(rr)); r["rel_row_max"] = float(rr.max())
            r["rel_spike_rows"] = {str(i): round(float(rr[i]), 5) for i in SPIKES if i < N}
        r["jump"] = (r["rel"] / prev) if prev else None
        prev = max(r["rel"], 1e-12)
        rows.append(r)
    sus = next((r for r in rows if r.get("rel", 0) > 1e-2 and (r["jump"] is None or r["jump"] >= 10)), None)
    res = {"n": N, "rows": rows, "suspect": sus and f"{sus['name']}#{sus['k']}",
           "reading": "suspect op = D3 target" if sus else "no tensor > 1e-2 in layers 0-3: outside the dumped set"}
    (D / "d2.json").write_text(json.dumps(res, indent=1))
    for r in rows:
        print(f"{r['name']:>16} k{r['k']} {r['type']} rel {r.get('rel', float('nan')):.3e} jump {r.get('jump')} "
              f"rowmed {r.get('rel_row_median')} {r.get('skip', '')}")
    print("SUSPECT", res["suspect"], "|", res["reading"])


if __name__ == "__main__":
    main()
