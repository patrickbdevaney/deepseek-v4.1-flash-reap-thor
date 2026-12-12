#!/usr/bin/env python3
"""Lever 3 Gate-0 check 1 prep: torch port of the D2 pool unpack + dequant (runs on cpu or cuda).

The tick-129 probe measured CPU numpy `quant.dequant_part` at ~2 s per IQ1_M expert (docs/levers/LEVER3_PLAN.md
check 1), far too slow to rebuild frozen experts per training step. This ports `d2_ref.d2_unpack` (D2 bytes -> codes)
to torch int64 bit ops so the whole D2 path (unpack + dequant) can run on the GPU from the packed pools.
`dequant_t` follows `quant_torch.dequant_codes_t` (float32, exact: 11-bit d x 6-bit scale x <= 6-bit magnitude).

`selftest` (CPU only, no GPU): for sampled D2 slots of a build it asserts
  (1) every unpacked code array equals `d2_ref.d2_unpack` exactly, and
  (2) the torch float32 dequant equals `quant.dequant_part` (the numpy reference) bit for bit,
and reports per-expert torch CPU wall. K-quant (Q2_K/Q3_K) and MXFP4_SRC parts are NOT ported here (few slots per
layer; they can be dequantized once on CPU and cached in bf16).

usage: l3_d2_torch.py selftest [--build DIR] [--layers 0,20,39] [--per-pool 2] [--threads 4] [--out JSON]
       l3_d2_torch.py layertime [--device cuda] [--layers 0,20,39] [--max-slots 0] [--check-per-pool 1] (GPU gap only)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

S5 = Path(os.environ.get("V41_S5", Path.home() / "v41-s5"))
sys.path.insert(0, str(S5))
sys.path.insert(0, str(S5 / "cuda" / "tools" / "d2"))
import d2_ref as R  # noqa: E402
from ops.lib import st_io  # noqa: E402
from ops.lib import thor_format as TF  # noqa: E402
from ops.s5 import quant as Q  # noqa: E402

WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
QK = 256
M32 = 0xFFFFFFFF


def _u32(buf: torch.Tensor, a: int, b: int) -> torch.Tensor:
    """bytes [a, b) of a uint8 tensor as little-endian u32 values held in int64"""
    return buf[a:b].contiguous().view(torch.int32).to(torch.int64) & M32


def _f16(bits: torch.Tensor) -> torch.Tensor:
    """int64 holding u16 bit patterns -> float16 values"""
    return ((bits ^ 0x8000) - 0x8000).to(torch.int16).view(torch.float16)


def _c_to_s7(c: torch.Tensor) -> torch.Tensor:
    b = [(c >> i) & 1 for i in range(7)]
    b3 = b[3] ^ b[0] ^ b[1] ^ b[2]
    return b[0] | b[1] << 1 | b[2] << 2 | b3 << 3 | b[4] << 4 | b[5] << 5 | b[6] << 6


def d2_unpack_t(buf: torch.Tensor, fmt: str, N: int, K: int) -> dict:
    """torch port of d2_ref.d2_unpack; buf = uint8 tensor (any device); codes as int64 (d as float16)"""
    nsb, T = K // QK, N // 16
    cnt = T * nsb

    def untile(a, per):   # (T, S, 16, per) -> (N, nsb * per)
        return a.permute(0, 2, 1, 3).reshape(N, nsb * per)

    def nib(u, width, n):   # u: [..., 2] u32 (lo, hi) -> [..., n] fields of `width` bits from the 64-bit value
        v = u[..., 0] | (u[..., 1] << 32)          # wraps for hi >= 2^31; masked after the shift, so exact
        sh = torch.arange(n, device=u.device) * width
        return (v[..., None] >> sh) & ((1 << width) - 1)

    if fmt in ("iq2_xxs", "iq2_xs"):
        E = _u32(buf, 0, cnt * 1024).reshape(T, nsb, 8, 8, 2, 2)
        w = E.permute(0, 1, 4, 3, 2, 5).reshape(T, nsb, 16, 16)
        off = cnt * 1024
        if fmt == "iq2_xxs":
            e0, e1 = w & 0x7FFF, (w >> 15) & 0x7FFF
            sb2 = w >> 30
            ls = sb2[..., 0::2] | (sb2[..., 1::2] << 2)
            e = torch.stack([e0, e1], -1).reshape(T, nsb, 16, 32)
            cc = (e & 15) | ((e >> 12) << 4)
            grid = (e >> 4) & 255
            lsr = untile(ls, 8)
        else:
            e = torch.stack([w & 0xFFFF, w >> 16], -1).reshape(T, nsb, 16, 32)
            cc = (e & 15) | ((e >> 13) << 4)
            grid = (e >> 4) & 511
            S = _u32(buf, off, off + cnt * 128).reshape(T, nsb, 8, 2, 2)   # [T,S,8,u64 idx,lo/hi]
            off += cnt * 128
            u = torch.cat([S[..., 0, :], S[..., 1, :]], 2)                     # [T,S,16,2]
            lsr = untile(nib(u, 4, 16), 16)
        dp = _u32(buf, off, off + cnt * 32).reshape(T, nsb, 8)
        dd = torch.cat([dp & 0xFFFF, dp >> 16], -1)
        d = _f16(untile(dd[..., None], 1)).reshape(N, nsb)
        return {"fmt": fmt, "d": d, "grid": untile(grid, 32), "s7": _c_to_s7(untile(cc, 32)), "ls": lsr}
    E = _u32(buf, 0, cnt * 768).reshape(T, nsb, 3, 8, 2, 4)                    # [T,S,c,g,p,4]
    st = E.permute(0, 1, 3, 4, 2, 5).reshape(T, nsb, 8, 2, 2, 6)               # [T,S,g,p,hrow,6 u32]
    st = st.permute(0, 1, 4, 2, 3, 5).reshape(T, nsb, 16, 2, 6)                # [T,S,row(hrow,g),p,6 u32]
    fs = []
    for j in range(16):
        o = 12 * j
        k, bo = o // 32, o % 32
        v = st[..., k] >> bo
        if bo + 12 > 32:
            v = v | (st[..., k + 1] << (32 - bo))
        fs.append(v & 0xFFF)
    f = torch.stack(fs, -2).reshape(T, nsb, 16, 32)                           # [T,S,row,(j,p)]
    S = _u32(buf, cnt * 768, cnt * 896).reshape(T, nsb, 8, 2, 2)
    u = torch.cat([S[..., 0, :], S[..., 1, :]], 2)                             # [T,S,16,2]
    ls = nib(u, 3, 16)
    dd = (u[..., 1] >> 16) & 0xFFFF
    return {"fmt": "iq1_m", "d": _f16(untile(dd[..., None], 1)).reshape(N, nsb),
            "grid": untile(f & 2047, 32), "dneg": untile(f >> 11, 32), "ls": untile(ls, 16)}


_G: dict = {}


def dequant_t(c: dict, levels) -> torch.Tensor:
    """torch codes -> float32 [N, K] on the codes' device (quant_torch.dequant_codes_t semantics)"""
    fmt, dev = c["fmt"], c["grid"].device
    N, ne = c["grid"].shape
    K = ne * 8
    key = (fmt, str(dev), tuple(levels) if levels is not None else None)
    if key not in _G:
        gr = R.load_grids()
        if fmt == "iq1_m":
            _G[key] = torch.from_numpy(gr["iq1s_tern"].astype(np.float32)).to(dev)
        else:
            lv = gr["iq2xxs_lv" if fmt == "iq2_xxs" else "iq2xs_lv"].astype(np.int64)
            _G[key] = torch.from_numpy(np.asarray(levels, np.float32)[lv]).to(dev)
    Tb = _G[key]
    d = c["d"].to(torch.float32)
    ls = c["ls"].to(torch.float32)
    if fmt == "iq1_m":
        sig = d.repeat_interleave(16, 1) * (2.0 * ls + 1.0)
        dl = torch.where(c["dneg"].bool(), -0.125, 0.125).to(torch.float32)
        return ((Tb[c["grid"]] + dl[..., None]) * sig.repeat_interleave(2, 1)[..., None]).reshape(N, K)
    gs = 32 if fmt == "iq2_xxs" else 16
    sig = d.repeat_interleave(QK // gs, 1) * (0.5 + ls) * 0.25
    bits = (c["s7"][..., None] >> torch.arange(7, device=dev)) & 1
    par = bits.sum(-1, keepdim=True) & 1
    sgn = 1.0 - 2.0 * torch.cat([bits, par], -1).to(torch.float32)
    return (Tb[c["grid"]] * sgn * sig.repeat_interleave(gs // 8, 1)[..., None]).reshape(N, K)


def part_dequant_t(buf: torch.Tensor, qt: str, rows: int, cols: int, levels: dict) -> torch.Tensor:
    fmt = Q.D2_FMT[qt]
    return dequant_t(d2_unpack_t(buf, fmt, rows, cols), levels[fmt])


def selftest(a) -> bool:
    torch.set_num_threads(a.threads)
    m = json.load(open(a.build / "thor.json"))
    levels = {"iq2_xxs": tuple(m["d2"]["levels"]["iq2_xxs"]), "iq2_xs": tuple(m["d2"]["levels"]["iq2_xs"]),
              "iq1_m": None}
    res = {"build": str(a.build), "keepset_sha256": m.get("keepset_sha256"), "threads": a.threads, "parts": []}
    ok, n = True, 0
    for L in [int(x) for x in a.layers.split(",")]:
        brd = st_io.Reader(a.build / TF.layer_file(L))
        rng = np.random.default_rng(1000 + L)
        for P in m["pools"][str(L)]["pools"]:
            npool = int(P["hi"]) - int(P["lo"])
            for j in sorted(rng.choice(npool, min(a.per_pool, npool), replace=False).tolist()):
                for pr, part, qt, rows, cols, rsl, csl in Q.parts(P["level"]):
                    if qt not in Q.D2_FMT:
                        continue
                    k = pr + (".lo" if part == "lo" else "")
                    nm, first = P["src"][k]["t"], int(P["src"][k].get("first", 0))
                    arr = np.ascontiguousarray(np.asarray(brd.get(nm)[first + j])).reshape(-1)
                    fmt = Q.D2_FMT[qt]
                    ref_c = R.d2_unpack(arr, fmt, rows, cols)
                    ref_w = Q.dequant_part(arr, qt, rows, cols, levels)
                    t0 = time.perf_counter()
                    c = d2_unpack_t(torch.from_numpy(arr), fmt, rows, cols)
                    w = dequant_t(c, levels[fmt])
                    dt = time.perf_counter() - t0
                    codes_eq = all(np.array_equal(np.asarray(ref_c[x]).astype(np.int64)
                                                  if x != "d" else np.asarray(ref_c[x]),
                                                  c[x].numpy()) for x in ref_c if x != "fmt")
                    w_eq = np.array_equal(w.numpy(), ref_w)
                    good = codes_eq and w_eq
                    ok &= good
                    n += 1
                    res["parts"].append({"L": L, "level": P["level"], "slot": j, "proj": pr, "part": part, "qt": qt,
                                         "codes_equal": codes_eq, "dequant_equal": w_eq, "torch_cpu_s": dt})
                    print(f"L{L} {P['level']:>16} slot {j:3d} {pr}{'.lo' if part == 'lo' else ''} {qt:>11}: "
                          f"codes {codes_eq} dequant {w_eq} torch-cpu {dt:.3f}s {'ok' if good else 'FAIL'}",
                          flush=True)
    res["n_parts"], res["pass"] = n, bool(ok and n > 0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"[l3-d2t] selftest {'PASS' if res['pass'] else 'FAIL'}: {n} D2 parts -> {a.out}", flush=True)
    return res["pass"]


def layertime(a) -> bool:
    """Gate-0 check 1 (timing part): per layer, move every D2 part of every slot onto --device as packed uint8, then
    time d2_unpack_t + dequant_t + cast to bf16 for the whole layer (each expert freed after use, as a layer-streamed
    forward would). Records wall, packed bytes and (cuda) peak allocated memory. Sampled parts are also checked bit
    for bit against the numpy reference on CPU (--check-per-pool per pool). Run on cuda ONLY in a GPU gap through
    ops/zenith/gpuq.sh (GPUQ_MIN_GIB=108); --device cpu with --max-slots is the CPU smoke test."""
    dev = torch.device(a.device)
    torch.set_num_threads(a.threads)
    m = json.load(open(a.build / "thor.json"))
    levels = {"iq2_xxs": tuple(m["d2"]["levels"]["iq2_xxs"]), "iq2_xs": tuple(m["d2"]["levels"]["iq2_xs"]),
              "iq1_m": None}
    res = {"build": str(a.build), "keepset_sha256": m.get("keepset_sha256"), "device": str(dev),
           "threads": a.threads, "max_slots": a.max_slots, "layers": []}
    ok = True
    for L in [int(x) for x in a.layers.split(",")]:
        brd = st_io.Reader(a.build / TF.layer_file(L))
        rng = np.random.default_rng(2000 + L)
        jobs, skipped, packed = [], {}, 0
        for P in m["pools"][str(L)]["pools"]:
            npool = int(P["hi"]) - int(P["lo"])
            nuse = npool if a.max_slots <= 0 else min(npool, a.max_slots)
            chk = set(rng.choice(nuse, min(a.check_per_pool, nuse), replace=False).tolist())
            for pr, part, qt, rows, cols, rsl, csl in Q.parts(P["level"]):
                if qt not in Q.D2_FMT:
                    skipped[qt] = skipped.get(qt, 0) + nuse
                    continue
                k = pr + (".lo" if part == "lo" else "")
                nm, first = P["src"][k]["t"], int(P["src"][k].get("first", 0))
                t = brd.get(nm)
                for j in range(nuse):
                    arr = np.ascontiguousarray(np.asarray(t[first + j])).reshape(-1)
                    packed += arr.nbytes
                    jobs.append((P["level"], j, k, qt, rows, cols, torch.from_numpy(arr).to(dev),
                                 arr if j in chk else None))
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for lv, j, k, qt, rows, cols, buf, _ in jobs:
            w = part_dequant_t(buf, qt, rows, cols, levels).to(torch.bfloat16)
            del w
        if dev.type == "cuda":
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        peak = (torch.cuda.max_memory_allocated() - base) if dev.type == "cuda" else None
        nchk = nbad = 0
        for lv, j, k, qt, rows, cols, buf, arr in jobs:
            if arr is None:
                continue
            w = part_dequant_t(buf, qt, rows, cols, levels).cpu().numpy()
            good = np.array_equal(w, Q.dequant_part(arr, qt, rows, cols, levels))
            nchk += 1
            nbad += 0 if good else 1
            if not good:
                print(f"L{L} {lv} slot {j} {k} {qt}: MISMATCH vs dequant_part", flush=True)
        ok &= nbad == 0 and nchk > 0
        rec = {"L": L, "parts": len(jobs), "packed_bytes": packed, "wall_s": wall, "peak_extra_bytes": peak,
               "checked": nchk, "mismatch": nbad, "not_ported_parts": skipped}
        res["layers"].append(rec)
        print(f"[l3-d2t] L{L}: {len(jobs)} D2 parts, packed {packed / 2**30:.2f} GiB, unpack+dequant+bf16 "
              f"{wall:.2f} s on {dev}, peak extra {'-' if peak is None else f'{peak / 2**30:.2f} GiB'}, "
              f"checked {nchk} mismatch {nbad}, not ported {skipped}", flush=True)
        del jobs
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    res["pass"] = bool(ok)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"[l3-d2t] layertime {'PASS' if ok else 'FAIL'} -> {a.out}", flush=True)
    return res["pass"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "layertime"])
    ap.add_argument("--build", type=Path, default=WORK / "thor" / "KU312")
    ap.add_argument("--layers", default="0,20,39")
    ap.add_argument("--per-pool", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-slots", type=int, default=0, help="layertime: slots per pool (0 = all)")
    ap.add_argument("--check-per-pool", type=int, default=1)
    a = ap.parse_args()
    if a.out is None:
        a.out = WORK / "lever3" / ("d2_torch_selftest.json" if a.cmd == "selftest" else f"d2_layertime_{a.device}.json")
    sys.exit(0 if (selftest(a) if a.cmd == "selftest" else layertime(a)) else 1)


if __name__ == "__main__":
    main()
