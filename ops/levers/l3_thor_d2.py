#!/usr/bin/env python3
"""Lever 3 Gate-0 checks 1-2 prep: dequantize one layer of a typed-pool Thor build (KU312) into full expert matrices.

`ops/lib/replay.thor_experts` cannot read s5-build typed pools (thor.json "pools": D2 IQ1_M/IQ2_XS/IQ2_XXS, K-quant,
MXFP4_SRC); lever 1 amendment. This module fills that gap for a layer-streamed torch U312 forward:

    layer_experts(build, L, device) -> {teacher expert id: {"w1": [inter, dim], "w3": ..., "w2": [dim, inter]}}

D2 parts go through l3_d2_torch.part_dequant_t on `device` (bit-exact with quant.dequant_part, selftested 12-04);
K-quant parts through quant.dequant_part (CPU); MXFP4_SRC through d2_ref.mxfp4_dequant (CPU). Split levels (hi/lo
rungs) are reassembled with quant.parts' row/col slices, the same way s5_build.check_build does.

`selftest` (CPU only, scope MemoryMax=6G): for sampled slots per pool of the given layers, asserts
  (1) the pools' teacher ids, sorted, equal keepset.json's keep list for the layer and every slot is covered once;
  (2) every matrix from layer_experts(device=cpu, float32) equals an independent numpy rebuild bit for bit.

usage: l3_thor_d2.py selftest [--build DIR] [--layers 0,20,39] [--per-pool 1] [--threads 2] [--out JSON]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l3_d2_torch as D  # noqa: E402  (puts ~/v41-s5 and its d2 tools on sys.path)
from l3_d2_torch import Q, R, TF, st_io, WORK  # noqa: E402,F401


def _levels(m: dict) -> dict:
    return {"iq2_xxs": tuple(m["d2"]["levels"]["iq2_xxs"]), "iq2_xs": tuple(m["d2"]["levels"]["iq2_xs"]),
            "iq1_m": None}


class Layer:
    """One layer file of a typed-pool build, opened once; slots dequantized on demand."""

    def __init__(self, build: Path, L: int, m: dict | None = None):
        self.build, self.L = Path(build), L
        self.m = m or json.load(open(self.build / "thor.json"))
        if "pools" not in self.m:
            raise ValueError(f"{build}: not a typed-pool build (no thor.json 'pools')")
        self.levels = _levels(self.m)
        self.rd = st_io.Reader(self.build / TF.layer_file(L))
        self.pools = self.m["pools"][str(L)]["pools"]

    def slots(self):
        """-> [(pool, j, teacher id)] in slot order"""
        out = []
        for P in self.pools:
            for j in range(int(P["hi"]) - int(P["lo"])):
                out.append((P, j, int(P["teacher"][j])))
        return out

    def _arr(self, P: dict, key: str, j: int) -> np.ndarray:
        s = P["src"][key]
        return np.ascontiguousarray(np.asarray(self.rd.get(s["t"])[int(s.get("first", 0)) + j]))

    def expert(self, P: dict, j: int, device, dtype) -> dict:
        out = {}
        for proj in Q.PROJ:
            o, i = Q.SHAPE[proj]
            if Q.LEVELS[Q.level_name(P["level"])]["q13"] == "MXFP4_SRC":
                w = R.mxfp4_dequant(self._arr(P, proj, j), self._arr(P, proj + "s", j))
                out[proj] = torch.from_numpy(np.asarray(w, np.float32)).to(device, dtype)
                continue
            W = torch.zeros((o, i), dtype=torch.float32, device=device)
            for pr, part, qt, rows, cols, rsl, csl in Q.parts(P["level"]):
                if pr != proj:
                    continue
                arr = self._arr(P, proj + (".lo" if part == "lo" else ""), j)
                if qt in Q.D2_FMT:
                    W[rsl, csl] = D.part_dequant_t(torch.from_numpy(arr.reshape(-1)).to(device), qt, rows, cols,
                                                   self.levels)
                else:
                    W[rsl, csl] = torch.from_numpy(Q.dequant_part(arr, qt, rows, cols, self.levels)).to(device)
            out[proj] = W.to(dtype)
        return out

    def expert_np(self, P: dict, j: int) -> dict:
        """independent numpy rebuild (s5_build.check_build's path) for the selftest"""
        out = {}
        for proj in Q.PROJ:
            o, i = Q.SHAPE[proj]
            Wd = np.zeros((o, i), np.float32)
            for pr, part, qt, rows, cols, rsl, csl in Q.parts(P["level"]):
                if pr != proj:
                    continue
                arr = self._arr(P, proj + (".lo" if part == "lo" else ""), j)
                if qt == "MXFP4_SRC":
                    Wd = np.asarray(R.mxfp4_dequant(arr, self._arr(P, proj + "s", j)), np.float32)
                else:
                    Wd[rsl, csl] = Q.dequant_part(arr, qt, rows, cols, self.levels)
            out[proj] = Wd
        return out


def layer_experts(build: Path, L: int, device="cuda", dtype=torch.bfloat16, m: dict | None = None) -> dict:
    lay = Layer(build, L, m)
    return {tid: lay.expert(P, j, device, dtype) for P, j, tid in lay.slots()}


def selftest(a) -> bool:
    torch.set_num_threads(a.threads)
    m = json.load(open(a.build / "thor.json"))
    keep = json.load(open(a.build / "keepset.json"))
    keep = keep.get("keep", keep)
    res = {"build": str(a.build), "keepset_sha256": m.get("keepset_sha256"), "layers": []}
    ok = True
    for L in [int(x) for x in a.layers.split(",")]:
        lay = Layer(a.build, L, m)
        sl = lay.slots()
        tids = sorted(t for _, _, t in sl)
        kl = sorted(int(x) for x in keep[str(L)])
        ids_ok = tids == kl and len(sl) == int(m["pools"][str(L)]["n_slots"])
        rng = np.random.default_rng(3000 + L)
        rec = {"L": L, "slots": len(sl), "ids_ok": ids_ok, "checked": [], "mismatch": 0}
        for P in lay.pools:
            n = int(P["hi"]) - int(P["lo"])
            for j in rng.choice(n, min(a.per_pool, n), replace=False).tolist():
                t0 = time.perf_counter()
                wt = lay.expert(P, j, "cpu", torch.float32)
                dt = time.perf_counter() - t0
                wn = lay.expert_np(P, j)
                good = all(np.array_equal(wt[p].numpy(), wn[p]) for p in Q.PROJ)
                rec["checked"].append({"level": P["level"], "slot": int(P["lo"]) + j, "teacher": int(P["teacher"][j]),
                                       "equal": good, "torch_cpu_s": round(dt, 3)})
                rec["mismatch"] += 0 if good else 1
        ok &= ids_ok and rec["mismatch"] == 0 and len(rec["checked"]) > 0
        res["layers"].append(rec)
        print(f"[l3-thor-d2] L{L}: slots {len(sl)} ids_ok {ids_ok} checked {len(rec['checked'])} "
              f"mismatch {rec['mismatch']}", flush=True)
    res["pass"] = bool(ok)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print(f"[l3-thor-d2] selftest {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--build", type=Path, default=WORK / "thor" / "KU312")
    s.add_argument("--layers", default="0,20,39")
    s.add_argument("--per-pool", type=int, default=1)
    s.add_argument("--threads", type=int, default=2)
    s.add_argument("--out", type=Path, default=WORK / "lever3" / "thor_d2_selftest.json")
    a = ap.parse_args()
    sys.exit(0 if selftest(a) else 1)


if __name__ == "__main__":
    main()
