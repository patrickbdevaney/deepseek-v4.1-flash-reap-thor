#!/usr/bin/env python3
"""Lever 3 Gate-0 prep (checks 1 and 3): CPU cost of dequantizing KU312 expert pools.

A differentiable torch U312 forward must rebuild each layer's frozen experts from the served KU312 pools
(docs/levers/LEVER3_PLAN.md check 1). This measures, per pool level, the CPU wall of
ops/s5/quant.dequant_part for a few sampled slots (single thread), and extrapolates to a full layer and to a full
40-layer pass. Measured: per-slot seconds. Extrapolated (marked as such): per-layer and per-pass seconds.
It reads layer files read-only and never touches the GPU. Run it under a CPU scope (MemoryMax=6G, nice 19).

usage: l3_dequant_probe.py [--build DIR] [--layers 0,20,39] [--per-pool 2] [--out JSON]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

S5 = Path(os.environ.get("V41_S5", Path.home() / "v41-s5"))
sys.path.insert(0, str(S5))
from ops.lib import st_io  # noqa: E402
from ops.lib import thor_format as TF  # noqa: E402
from ops.s5 import quant as Q  # noqa: E402

WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))


def slot_dequant(brd, P, j, levels) -> float:
    """dequantize every projection of pool slot j to float32; return wall seconds"""
    t0 = time.perf_counter()
    for proj in Q.PROJ:
        o, i = Q.SHAPE[proj]
        W = np.zeros((o, i), np.float32)
        for pr, part, qt, rows, cols, rsl, csl in Q.parts(P["level"]):
            if pr != proj:
                continue
            k = proj + (".lo" if part == "lo" else "")
            nm, first = P["src"][k]["t"], int(P["src"][k].get("first", 0))
            arr = np.asarray(brd.get(nm)[first + j])
            if qt == "MXFP4_SRC":
                sc = np.asarray(brd.get(P["src"][proj + "s"]["t"])[first + j])
                W = Q.R.mxfp4_dequant(arr, sc).astype(np.float32).reshape(o, i)
                continue
            W[rsl, csl] = Q.dequant_part(arr, qt, rows, cols, levels)
        assert np.isfinite(W).all(), f"non-finite dequant {P['level']} {proj}"
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=Path, default=WORK / "thor" / "KU312")
    ap.add_argument("--layers", default="0,20,39")
    ap.add_argument("--per-pool", type=int, default=2)
    ap.add_argument("--out", type=Path, default=WORK / "lever3" / "dequant_probe.json")
    a = ap.parse_args()
    m = json.load(open(a.build / "thor.json"))
    levels = {"iq2_xxs": tuple(m["d2"]["levels"]["iq2_xxs"]), "iq2_xs": tuple(m["d2"]["levels"]["iq2_xs"]),
              "iq1_m": None}
    res = {"build": str(a.build), "keepset_sha256": m.get("keepset_sha256"), "per_pool": a.per_pool, "layers": {}}
    for L in [int(x) for x in a.layers.split(",")]:
        brd = st_io.Reader(a.build / TF.layer_file(L))
        rng = np.random.default_rng(L)
        lay = {"pools": [], "extrap_layer_s": 0.0}
        for P in m["pools"][str(L)]["pools"]:
            n = int(P["hi"]) - int(P["lo"])
            js = sorted(rng.choice(n, min(a.per_pool, n), replace=False).tolist())
            ts = [slot_dequant(brd, P, j, levels) for j in js]
            per = float(np.median(ts))
            lay["pools"].append({"level": P["level"], "n_slots": n, "sampled": js, "slot_s": ts, "median_s": per})
            lay["extrap_layer_s"] += per * n
            print(f"L{L} {P['level']:>18} n={n:3d} slot_s {', '.join(f'{t:.2f}' for t in ts)}", flush=True)
        res["layers"][str(L)] = lay
        print(f"L{L} extrapolated layer dequant {lay['extrap_layer_s']:.0f} s (1 thread)", flush=True)
    mean_layer = float(np.mean([v["extrap_layer_s"] for v in res["layers"].values()]))
    res["extrap_pass_s_1thread"] = mean_layer * 40
    res["bf16_bytes_per_expert"] = sum(o * i for o, i in Q.SHAPE.values()) * 2
    res["note"] = "slot_s measured; extrap_* = median slot x n_slots, single thread, estimate"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"[l3-dq] pass (40 layers) extrapolated {res['extrap_pass_s_1thread']:.0f} s single-thread; "
          f"bf16 per expert {res['bf16_bytes_per_expert'] / 2**20:.1f} MiB -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
