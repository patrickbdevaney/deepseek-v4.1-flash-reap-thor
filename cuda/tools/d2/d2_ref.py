#!/usr/bin/env python3
"""D2 "e4m3-lattice" routed-expert format: CPU reference.  Run with python3 -I.

The D2 format carries exactly the information of ggml's IQ2_XXS / IQ2_XS / IQ1_M blocks (same bits per
weight: 2.0625 / 2.3125 / 1.75), with two changes:
  * IQ2 grid magnitudes {8, 25, 43} are re-fit to e4m3-exact values (25 and 43 are not e4m3), so every
    table entry is an exact e4m3 byte and the decoded bytes are the mma A operand with no conversion.
    IQ1_M's ternary grid plus its +-1/8 shift is already e4m3-exact ({+-0.125, +-0.875, +-1.125}).
  * the bytes are re-ordered into mma fragment order (rows in 16-row tiles x 256-weight superblocks),
    with the IQ2 sign bits re-coded so each half-entry's 4 signs depend on 4 contiguous stored bits.
Layouts are documented in docs/D2_KERNEL.md and in kernels/v41/v41_d2_mma.cuh.

Subcommands
  grids   --ggml PATH            parse ggml-common.h, write kernels/v41/v41_d2_grids.h (grids + refit levels)
  refit   [--rows R]             grid-refit error vs the stock ggml grids on random Gaussian rows
  golden  --out DIR              quantize Gaussian weights at V4.1 expert shapes, pack D2, write golden files
  selftest                       ggml-block <-> codes <-> D2 round trips on random codes (bit-exact)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CUDA = HERE.parent.parent
GRIDS_H = CUDA / "kernels" / "v41" / "v41_d2_grids.h"
GRIDS_NPZ = HERE / "d2_grids.npz"
DEFAULT_GGML = Path.home() / "deepseek-v4.1-flash-reap-thor/llamacpp/fork-pub/ggml/src/ggml-common.h"
QK = 256
FMTS = ("iq2_xxs", "iq2_xs", "iq1_m")
BPW = {"iq2_xxs": 2.0625, "iq2_xs": 2.3125, "iq1_m": 1.75}
ROW_SB_BYTES = {"iq2_xxs": 66, "iq2_xs": 74, "iq1_m": 56}
STOCK_LEVELS = (8.0, 25.0, 43.0)


# ----------------------------------------------------------------------------------------------- e4m3
def e4m3_decode_table() -> np.ndarray:
    v = np.zeros(256, np.float64)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        if e == 15 and m == 7:
            v[b] = np.nan
        elif e == 0:
            v[b] = m / 8.0 * 2.0 ** -6
        else:
            v[b] = (1 + m / 8.0) * 2.0 ** (e - 7)
        if s:
            v[b] = -v[b]
    return v


E4M3 = e4m3_decode_table()
_E4M3_POS = {float(E4M3[b]): b for b in range(0x7F)}          # non-negative finite values -> byte


def e4m3_byte(x: float) -> int:
    """exact e4m3 encoding of x (raises if x is not representable)"""
    a = abs(float(x))
    if a not in _E4M3_POS:
        raise ValueError(f"{x} is not e4m3-exact")
    b = _E4M3_POS[a]
    return b | (0x80 if x < 0 or (x == 0 and np.signbit(x)) else 0)


def e4m3_values_in(lo: float, hi: float) -> list[float]:
    return sorted(v for v in _E4M3_POS if lo <= v <= hi)


# ----------------------------------------------------------------------------------------------- grids
def parse_ggml_tables(path: Path) -> dict[str, np.ndarray]:
    src = path.read_text()
    out = {}
    for name, n in (("iq2xxs_grid", 256), ("iq2xs_grid", 512), ("iq1s_grid", 2048)):
        m = re.search(r"GGML_TABLE_BEGIN\(uint64_t,\s*%s,\s*\w+\)(.*?)GGML_TABLE_END" % name, src, re.S)
        if not m:
            raise SystemExit(f"{name} not found in {path}")
        vals = [int(t, 16) for t in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
        if len(vals) != n:
            raise SystemExit(f"{name}: {len(vals)} entries, expected {n}")
        out[name] = np.array(vals, dtype=np.uint64)
    return out


def grid_bytes(g: np.ndarray) -> np.ndarray:
    """u64 grid -> (n, 8) uint8, byte j = coordinate j (little-endian, as ggml reads it)"""
    return g.astype("<u8").view(np.uint8).reshape(-1, 8)


def load_grids() -> dict[str, np.ndarray]:
    """level / ternary form: iq2 -> (n, 8) level index 0..2 ; iq1 -> (n, 8) int8 in {-1, 0, 1}"""
    z = np.load(GRIDS_NPZ)
    return {k: z[k] for k in z.files}


def grids_from_ggml(path: Path) -> dict[str, np.ndarray]:
    t = parse_ggml_tables(path)
    lv = {0x08: 0, 0x19: 1, 0x2B: 2}
    out = {}
    for name, key in (("iq2xxs_grid", "iq2xxs_lv"), ("iq2xs_grid", "iq2xs_lv")):
        b = grid_bytes(t[name])
        assert set(np.unique(b)) <= set(lv), name
        out[key] = np.vectorize(lv.get)(b).astype(np.uint8)
        out[name] = t[name]
    b1 = grid_bytes(t["iq1s_grid"]).view(np.int8)
    assert set(np.unique(b1)) <= {-1, 0, 1}
    out["iq1s_tern"] = b1.astype(np.int8)
    out["iq1s_grid"] = t["iq1s_grid"]
    return out


# ------------------------------------------------------------------------------------------ fp16 helpers
def f16(x) -> np.ndarray:
    return np.asarray(x, np.float32).astype(np.float16)


def f16_bits(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, np.float16).view(np.uint16)


# ------------------------------------------------------------------------------------------- quantizers
# Codes are dicts of numpy arrays with shape (N, ...):
#   iq2_xxs: d (N, nsb) f16, grid (N, K/8) 0..255, s7 (N, K/8) 0..127 (ggml sign index), ls (N, K/32) 0..15
#   iq2_xs : d, grid (N, K/8) 0..511, s7, ls (N, K/16) 0..15
#   iq1_m  : d, grid (N, K/8) 0..2047, dneg (N, K/8) 0/1 (1 -> shift -1/8), ls (N, K/16) 0..7
def _signs_from_s7(s7: np.ndarray) -> np.ndarray:
    """(…,) 7-bit ggml sign index -> (…, 8) bool negative flags (8th = even parity)"""
    bits = ((s7[..., None].astype(np.uint32) >> np.arange(7)) & 1).astype(bool)
    par = np.bitwise_xor.reduce(bits, axis=-1)
    return np.concatenate([bits, par[..., None]], axis=-1)


def iq2_values(lv: np.ndarray, levels) -> np.ndarray:
    return np.asarray(levels, np.float64)[lv]                      # (n, 8)


def _nearest_codes(t: np.ndarray, wt: np.ndarray, C: np.ndarray, sig: np.ndarray):
    """per group: argmin_c sum_j wt (t_j - sig * C_cj)^2.  t, wt (G, 8); C (n, 8); sig (G,) -> (idx, err)"""
    idx = np.empty(len(t), np.int64)
    err = np.empty(len(t))
    CC = (C * C).T
    for i in range(0, len(t), 16384):                              # chunked: (G, n) temporaries stay small
        sl = slice(i, i + 16384)
        a = (wt[sl] * t[sl]) @ C.T                                 # (g, n)
        b = wt[sl] @ CC
        sg = sig[sl, None]
        e = sg * (sg * b - 2.0 * a)
        ix = np.argmin(e, axis=1)
        idx[sl] = ix
        err[sl] = e[np.arange(len(ix)), ix] + (wt[sl] * t[sl] * t[sl]).sum(1)
    return idx, err


def _weights(G8: np.ndarray, x_shape, K: int, imat, wmode: str) -> np.ndarray:
    if imat is not None:
        wt = np.broadcast_to(imat.reshape(1, K), x_shape).reshape(-1, 8).astype(np.float64)
    elif wmode == "uniform":
        wt = np.ones_like(G8)
    else:                                                          # ggml's no-imatrix default
        wt = G8 * G8
    return wt + 1e-3 * (G8 * G8).mean()


def quantize_iq2(x: np.ndarray, fmt: str, levels, grids, nsig: int = 15, imat: np.ndarray | None = None, wmode: str = "x2"):
    """ggml-style IQ2_XXS / IQ2_XS quantization (signs with even parity, grid search over a scale sweep with
    one least-squares refinement, 4-bit sub-scales against an fp16 superblock d, final re-assignment at the
    quantized scale).  x (N, K) float."""
    N, K = x.shape
    G8 = x.reshape(-1, 8).astype(np.float64)
    wt = _weights(G8, x.shape, K, imat, wmode)
    neg = G8 < 0
    a = np.abs(G8)
    # parity fix: flip the sign of the least important element of every odd-parity group
    odd = (neg.sum(1) & 1).astype(bool)
    jmin = np.argmin(wt * G8 * G8, axis=1)
    flip = np.zeros_like(neg)
    flip[np.arange(len(G8))[odd], jmin[odd]] = True
    t = np.where(flip, -a, a)
    negf = neg ^ flip                                              # stored signs (even parity)
    lv = grids["iq2xxs_lv" if fmt == "iq2_xxs" else "iq2xs_lv"]
    C = iq2_values(lv, levels)                                     # (n, 8), positive
    gs = 32 if fmt == "iq2_xxs" else 16                            # weights per sub-scale
    epg = gs // 8                                                  # entries per sub-scale group
    ng = len(G8) // epg
    amax = a.reshape(ng, gs).max(1)
    best = np.full(ng, np.inf)
    sig_best = np.zeros(ng)
    for f in np.linspace(0.4, 1.25, nsig):
        sig = np.repeat(np.maximum(amax * f / levels[2], 1e-30), epg)
        idx, err = _nearest_codes(t, wt, C, sig)
        e = err.reshape(ng, epg).sum(1)
        better = e < best
        best[better] = e[better]
        sig_best[better] = sig.reshape(ng, epg)[better, 0]
    sig = np.repeat(sig_best, epg)
    idx, _ = _nearest_codes(t, wt, C, sig)
    q = C[idx]
    num = (wt * t * q).reshape(ng, -1).sum(1)
    den = (wt * q * q).reshape(ng, -1).sum(1)
    sig_ls = np.where(den > 0, num / np.maximum(den, 1e-300), sig_best)
    sig_ls = np.maximum(sig_ls, 0.0)
    # superblock d and 4-bit sub-scales: sigma = d * (0.5 + ls) / 4
    nsb = K // QK
    sub = sig_ls.reshape(N, nsb, -1)
    d = f16(sub.max(2) / (15.5 / 4.0)).astype(np.float64)
    dsafe = np.where(d > 0, d, 1.0)
    ls = np.clip(np.rint(sub * 4.0 / dsafe[..., None] - 0.5), 0, 15).astype(np.uint8)
    sigq = (d[..., None] * (0.5 + ls) * 0.25).reshape(-1)
    idx, _ = _nearest_codes(t, wt, C, np.repeat(sigq, epg))
    bitw = 1 << np.arange(7)
    s7 = (negf[:, :7].astype(np.uint32) * bitw).sum(1).astype(np.uint8)
    return {"fmt": fmt, "d": d.astype(np.float16), "grid": idx.reshape(N, K // 8).astype(np.uint16),
            "s7": s7.reshape(N, K // 8), "ls": ls.reshape(N, -1)}


def iq1_candidates(grids) -> np.ndarray:
    tern = grids["iq1s_tern"].astype(np.float64)                   # (2048, 8)
    return np.concatenate([tern + 0.125, tern - 0.125], 0)         # index c: grid c & 2047, dneg c >> 11


def quantize_iq1m(x: np.ndarray, grids, nsig: int = 15, imat: np.ndarray | None = None, wmode: str = "x2"):
    N, K = x.shape
    G8 = x.reshape(-1, 8).astype(np.float64)
    wt = _weights(G8, x.shape, K, imat, wmode)
    C = iq1_candidates(grids)
    ng = len(G8) // 2
    amax = np.abs(G8).reshape(ng, 16).max(1)
    best = np.full(ng, np.inf)
    sig_best = np.zeros(ng)
    for f in np.linspace(0.4, 1.25, nsig):
        sig = np.repeat(np.maximum(amax * f / 1.125, 1e-30), 2)
        idx, err = _nearest_codes(G8, wt, C, sig)
        e = err.reshape(ng, 2).sum(1)
        better = e < best
        best[better] = e[better]
        sig_best[better] = sig.reshape(ng, 2)[better, 0]
    idx, _ = _nearest_codes(G8, wt, C, np.repeat(sig_best, 2))
    q = C[idx]
    num = (wt * G8 * q).reshape(ng, -1).sum(1)
    den = (wt * q * q).reshape(ng, -1).sum(1)
    sig_ls = np.maximum(np.where(den > 0, num / np.maximum(den, 1e-300), sig_best), 0.0)
    nsb = K // QK
    sub = sig_ls.reshape(N, nsb, 16)
    d = f16(sub.max(2) / 15.0).astype(np.float64)
    dsafe = np.where(d > 0, d, 1.0)
    ls = np.clip(np.rint((sub / dsafe[..., None] - 1.0) / 2.0), 0, 7).astype(np.uint8)
    sigq = (d[..., None] * (2.0 * ls + 1.0)).reshape(-1)
    idx, _ = _nearest_codes(G8, wt, C, np.repeat(sigq, 2))
    return {"fmt": "iq1_m", "d": d.astype(np.float16), "grid": (idx & 2047).reshape(N, K // 8).astype(np.uint16),
            "dneg": (idx >> 11).reshape(N, K // 8).astype(np.uint8), "ls": ls.reshape(N, -1)}


# ------------------------------------------------------------------------------------------- dequant
def dequant_codes(c: dict, levels, grids) -> np.ndarray:
    """ggml semantics (with the given IQ2 magnitudes); float64, (N, K)"""
    fmt = c["fmt"]
    N, ne = c["grid"].shape
    K = ne * 8
    d = c["d"].astype(np.float64)                                  # (N, nsb)
    if fmt in ("iq2_xxs", "iq2_xs"):
        lv = grids["iq2xxs_lv" if fmt == "iq2_xxs" else "iq2xs_lv"]
        mag = iq2_values(lv, levels)[c["grid"].astype(np.int64)]    # (N, ne, 8)
        sgn = np.where(_signs_from_s7(c["s7"]), -1.0, 1.0)
        gs = 32 if fmt == "iq2_xxs" else 16
        sig = np.repeat(d, QK // gs, axis=1) * (0.5 + c["ls"]) * 0.25  # (N, K/gs)
        w = mag * sgn * np.repeat(sig, gs // 8, axis=1)[..., None]
    else:
        tern = grids["iq1s_tern"].astype(np.float64)[c["grid"].astype(np.int64)]
        dl = np.where(c["dneg"].astype(bool), -0.125, 0.125)
        sig = np.repeat(d, 16, axis=1) * (2.0 * c["ls"] + 1.0)      # (N, K/16)
        w = (tern + dl[..., None]) * np.repeat(sig, 2, axis=1)[..., None]
    return w.reshape(N, K)


# ------------------------------------------------------------------------------------ ggml block bytes
def to_ggml_blocks(c: dict) -> np.ndarray:
    """codes -> ggml block bytes (N * K/256 blocks, row-major), for the transcode round trip"""
    fmt = c["fmt"]
    N, ne = c["grid"].shape
    nsb = ne // 32
    d = f16_bits(c["d"]).reshape(N, nsb, 1)
    g = c["grid"].astype(np.uint32).reshape(N, nsb, 32)
    if fmt == "iq2_xxs":
        s7 = c["s7"].astype(np.uint32).reshape(N, nsb, 8, 4)
        ls = c["ls"].astype(np.uint32).reshape(N, nsb, 8)
        aux0 = (g.reshape(N, nsb, 8, 4) << (8 * np.arange(4, dtype=np.uint32))).sum(-1).astype(np.uint32)
        aux1 = ((s7 << (7 * np.arange(4, dtype=np.uint32))).sum(-1) | (ls << 28)).astype(np.uint32)
        qs = np.stack([aux0, aux1], -1).reshape(N, nsb, 16).astype("<u4").view("<u2").reshape(N, nsb, 32)
        blk = np.concatenate([d, qs], -1).astype("<u2").view(np.uint8)
    elif fmt == "iq2_xs":
        s7 = c["s7"].astype(np.uint32).reshape(N, nsb, 32)
        qs = (g | (s7 << 9)).astype("<u2")
        ls = c["ls"].astype(np.uint8).reshape(N, nsb, 8, 2)
        sc = (ls[..., 0] | (ls[..., 1] << 4)).astype(np.uint8)
        blk = np.concatenate([np.concatenate([d, qs], -1).astype("<u2").view(np.uint8).reshape(N, nsb, 66), sc], -1)
    else:
        qs = (g & 255).astype(np.uint8)                              # (N, nsb, 32)
        hi = (g >> 8).astype(np.uint8).reshape(N, nsb, 16, 2)
        dn = c["dneg"].astype(np.uint8).reshape(N, nsb, 16, 2)
        qh = (hi[..., 0] | (dn[..., 0] << 3) | (hi[..., 1] << 4) | (dn[..., 1] << 7)).astype(np.uint8)
        ls = c["ls"].astype(np.uint16).reshape(N, nsb, 4, 4)         # 4 u16 x (2 blocks x 2 halves)
        sc = ls[..., 0] | (ls[..., 1] << 3) | (ls[..., 2] << 6) | (ls[..., 3] << 9)
        db = d.reshape(N, nsb).astype(np.uint16)
        for k in range(4):
            sc[..., k] |= ((db >> (4 * k)) & 0xF) << 12
        blk = np.concatenate([qs, qh, sc.astype("<u2").view(np.uint8).reshape(N, nsb, 8)], -1)
    return np.ascontiguousarray(blk.reshape(N * nsb, -1), np.uint8)


def from_ggml_blocks(b: np.ndarray, fmt: str, N: int, K: int) -> dict:
    nsb = K // QK
    b = b.reshape(N, nsb, ROW_SB_BYTES[fmt])
    if fmt in ("iq2_xxs", "iq2_xs"):
        d = b[..., :2].copy().view("<u2").view(np.float16).reshape(N, nsb)
        qs = b[..., 2:66].copy().view("<u2").reshape(N, nsb, 32).astype(np.uint32)
        if fmt == "iq2_xxs":
            w = b[..., 2:66].copy().view("<u4").reshape(N, nsb, 8, 2).astype(np.uint32)
            grid = ((w[..., 0:1] >> (8 * np.arange(4, dtype=np.uint32))) & 255).reshape(N, -1)
            s7 = ((w[..., 1:2] >> (7 * np.arange(4, dtype=np.uint32))) & 127).reshape(N, -1)
            ls = (w[..., 1] >> 28).reshape(N, -1)
        else:
            grid = (qs & 511).reshape(N, -1)
            s7 = (qs >> 9).reshape(N, -1)
            sc = b[..., 66:74].astype(np.uint8)
            ls = np.stack([sc & 15, sc >> 4], -1).reshape(N, -1)
        return {"fmt": fmt, "d": d, "grid": grid.astype(np.uint16), "s7": s7.astype(np.uint8), "ls": ls.astype(np.uint8)}
    qs = b[..., :32].astype(np.uint16)
    qh = b[..., 32:48].astype(np.uint16)
    sc = b[..., 48:56].copy().view("<u2").reshape(N, nsb, 4).astype(np.uint32)
    hi = np.stack([qh & 7, (qh >> 4) & 7], -1).reshape(N, nsb, 32)
    dn = np.stack([(qh >> 3) & 1, (qh >> 7) & 1], -1).reshape(N, nsb, 32)
    grid = qs | (hi << 8)
    ls = np.stack([(sc >> (3 * k)) & 7 for k in range(4)], -1).reshape(N, -1)
    du = (sc[..., 0] >> 12) | ((sc[..., 1] >> 8) & 0xF0) | ((sc[..., 2] >> 4) & 0xF00) | (sc[..., 3] & 0xF000)
    d = du.astype(np.uint16).view(np.float16)
    return {"fmt": "iq1_m", "d": d, "grid": grid.reshape(N, -1).astype(np.uint16),
            "dneg": dn.reshape(N, -1).astype(np.uint8), "ls": ls.astype(np.uint8)}


# ----------------------------------------------------------------------------------- D2 fragment layout
# Common: rows in tiles of 16, superblocks of 256 weights; idx = tile * nsb + sb, cnt = (N/16) * nsb.
# mma.m16n8k16 A fragment: lane l = 4g + t holds rows g and g+8, weights 16*step + 4t .. +3 of the
# superblock (natural order).  Step `step` covers ggml entries 2*step (lanes t = 0, 1) and 2*step+1
# (t = 2, 3); lane t uses half (t & 1) of its entry.
#
# IQ2 sign re-coding: ggml s7 = b0..b6 (b7 = parity).  Stored c = b0 b1 b2 p b4 b5 b6 with p = b0^b1^b2^b3,
# so signs 0..3 are a function of c0..c3 and signs 4..7 of c3..c6.
# Entry fields: XXS 15 bits c0..3 | grid8 << 4 | c4..6 << 12 ; XS 16 bits c0..3 | grid9 << 4 | c4..6 << 13
# IQ1_M entry field: 12 bits grid11 | dneg << 11.
def s7_to_c(s7: np.ndarray) -> np.ndarray:
    s = s7.astype(np.uint32)
    b = [(s >> i) & 1 for i in range(7)]
    p = b[0] ^ b[1] ^ b[2] ^ b[3]
    return (b[0] | b[1] << 1 | b[2] << 2 | p << 3 | b[4] << 4 | b[5] << 5 | b[6] << 6).astype(np.uint32)


def c_to_s7(c: np.ndarray) -> np.ndarray:
    c = c.astype(np.uint32)
    b = [(c >> i) & 1 for i in range(7)]
    b3 = b[3] ^ b[0] ^ b[1] ^ b[2]
    return (b[0] | b[1] << 1 | b[2] << 2 | b3 << 3 | b[4] << 4 | b[5] << 5 | b[6] << 6).astype(np.uint8)


def _tiles(a: np.ndarray, N: int, nsb: int, per_row_sb: int) -> np.ndarray:
    """(N, nsb * per_row_sb) -> (ntile, nsb, 16 rows, per_row_sb)"""
    return a.reshape(N // 16, 16, nsb, per_row_sb).transpose(0, 2, 1, 3)


def _b(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a).view(np.uint8).reshape(-1)


def d2_pack(c: dict) -> np.ndarray:
    fmt = c["fmt"]
    N, ne = c["grid"].shape
    K = ne * 8
    assert N % 16 == 0 and K % QK == 0
    nsb = K // QK
    cnt = (N // 16) * nsb
    grid = c["grid"].astype(np.uint32)
    dbits = _tiles(f16_bits(c["d"]).astype(np.uint32), N, nsb, 1)[..., 0]     # (T, S, 16)
    dpair = (dbits[..., :8] | (dbits[..., 8:] << 16)).astype("<u4")            # (T, S, 8): [g] d_g | d_g+8 << 16
    if fmt in ("iq2_xxs", "iq2_xs"):
        cc = s7_to_c(c["s7"])
        if fmt == "iq2_xxs":
            e = (cc & 15) | (grid << 4) | ((cc >> 4) << 12)                     # 15 bits
            e = _tiles(e, N, nsb, 32).reshape(N // 16, nsb, 16, 16, 2)          # [T,S,row,step,entry]
            ls = _tiles(c["ls"].astype(np.uint32), N, nsb, 8)                   # [T,S,row,block]
            sbits = np.stack([ls & 3, ls >> 2], -1).reshape(N // 16, nsb, 16, 16)  # per step: 2 scale bits
            w = e[..., 0] | (e[..., 1] << 15) | (sbits << 30)                   # [T,S,row,step]
        else:
            e = (cc & 15) | (grid << 4) | ((cc >> 4) << 13)                     # 16 bits
            e = _tiles(e, N, nsb, 32).reshape(N // 16, nsb, 16, 16, 2)
            w = e[..., 0] | (e[..., 1] << 16)
        # E plane: [T,S][b 0..7][g 0..7][4 u32: (g, 2b) (g, 2b+1) (g+8, 2b) (g+8, 2b+1)]
        wr = w.reshape(N // 16, nsb, 2, 8, 8, 2)                               # [T,S,hrow,g,b,q]
        E = wr.transpose(0, 1, 4, 3, 2, 5).astype("<u4")                       # [T,S,b,g,hrow,q]
        parts = [_b(E)]
        if fmt == "iq2_xs":
            ls = _tiles(c["ls"].astype(np.uint64), N, nsb, 16)                  # [T,S,row,16]
            u = (ls << (4 * np.arange(16, dtype=np.uint64))).sum(-1).astype("<u8")   # [T,S,row]
            S = np.stack([u[..., :8], u[..., 8:]], -1)                         # [T,S,g,2]
            parts.append(_b(S))
        parts.append(_b(dpair))
        return np.concatenate(parts)
    # IQ1_M: E plane 768 B per idx: [c 0..2][g 0..7][p 0..1][16 B]; the 12 u32 of (g, p) are the 192-bit
    # streams of row g then row g+8, entry 2*step + p at bit 12*step.
    f = grid | (c["dneg"].astype(np.uint32) << 11)                             # 12 bits
    f = _tiles(f, N, nsb, 32).reshape(N // 16, nsb, 16, 16, 2).astype(np.uint64)  # [T,S,row,step,p]
    # stream (row, p): 16 x 12 bits -> 3 u64 = 6 u32
    st = np.zeros(f.shape[:3] + (2, 3), np.uint64)                            # [T,S,row,p,3 x u64]
    for j in range(16):
        o = 12 * j
        k, bo = o // 64, o % 64
        v = f[..., j, :]
        st[..., k] |= (v << np.uint64(bo)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        if bo + 12 > 64:
            st[..., k + 1] |= v >> np.uint64(64 - bo)
    st32 = np.ascontiguousarray(st.astype("<u8")).view("<u4").reshape(N // 16, nsb, 2, 8, 2, 6)      # [T,S,hrow,g,p,6]
    E = st32.transpose(0, 1, 3, 4, 2, 5).reshape(N // 16, nsb, 8, 2, 12)        # [T,S,g,p, hrow*6+w]
    E = E.reshape(N // 16, nsb, 8, 2, 3, 4).transpose(0, 1, 4, 2, 3, 5)         # [T,S,c,g,p,4]
    ls = _tiles(c["ls"].astype(np.uint64), N, nsb, 16)
    u = (ls << (3 * np.arange(16, dtype=np.uint64))).sum(-1) | (dbits.astype(np.uint64) << np.uint64(48))
    S = np.stack([u[..., :8], u[..., 8:]], -1).astype("<u8")                   # [T,S,g,2]
    return np.concatenate([_b(E.astype("<u4")), _b(S)])


def d2_unpack(buf: np.ndarray, fmt: str, N: int, K: int) -> dict:
    nsb = K // QK
    cnt = (N // 16) * nsb
    T = N // 16

    def untile(a, per):   # (T, S, 16, per) -> (N, nsb * per)
        return a.transpose(0, 2, 1, 3).reshape(N, nsb * per)

    if fmt in ("iq2_xxs", "iq2_xs"):
        E = buf[: cnt * 1024].copy().view("<u4").reshape(T, nsb, 8, 8, 2, 2).astype(np.uint32)  # [T,S,b,g,hrow,q]
        w = E.transpose(0, 1, 4, 3, 2, 5).reshape(T, nsb, 16, 16)                # [T,S,row,step]
        off = cnt * 1024
        if fmt == "iq2_xxs":
            e0, e1 = w & 0x7FFF, (w >> 15) & 0x7FFF
            sb2 = w >> 30
            ls = (sb2[..., 0::2] | (sb2[..., 1::2] << 2)).astype(np.uint8)    # [T,S,row,8]
            e = np.stack([e0, e1], -1).reshape(T, nsb, 16, 32)
            cc = (e & 15) | ((e >> 12) << 4)
            grid = (e >> 4) & 255
            lsr = untile(ls, 8)
        else:
            e = np.stack([w & 0xFFFF, w >> 16], -1).reshape(T, nsb, 16, 32)
            cc = (e & 15) | ((e >> 13) << 4)
            grid = (e >> 4) & 511
            S = buf[off: off + cnt * 128].copy().view("<u8").reshape(T, nsb, 8, 2)
            off += cnt * 128
            u = np.concatenate([S[..., 0], S[..., 1]], -1)                      # [T,S,16 rows]
            ls = ((u[..., None] >> (4 * np.arange(16, dtype=np.uint64))) & np.uint64(15)).astype(np.uint8)
            lsr = untile(ls, 16)
        dp = buf[off: off + cnt * 32].copy().view("<u4").reshape(T, nsb, 8)
        dd = np.concatenate([dp & 0xFFFF, dp >> 16], -1).astype(np.uint16)      # [T,S,16]
        d = untile(dd[..., None], 1).view(np.float16).reshape(N, nsb)
        return {"fmt": fmt, "d": d, "grid": untile(grid, 32).astype(np.uint16),
                "s7": c_to_s7(untile(cc, 32)), "ls": lsr}
    E = buf[: cnt * 768].copy().view("<u4").reshape(T, nsb, 3, 8, 2, 4)          # [T,S,c,g,p,4]
    st32 = E.transpose(0, 1, 3, 4, 2, 5).reshape(T, nsb, 8, 2, 2, 6)             # [T,S,g,p,hrow,6]
    st = st32.copy().view("<u8").reshape(T, nsb, 8, 2, 2, 3).transpose(0, 1, 4, 2, 3, 5)  # [T,S,hrow,g,p,3]
    st = st.reshape(T, nsb, 16, 2, 3)
    f = np.zeros((T, nsb, 16, 16, 2), np.uint64)
    for j in range(16):
        o = 12 * j
        k, bo = o // 64, o % 64
        v = st[..., k] >> np.uint64(bo)
        if bo + 12 > 64:
            v = v | (st[..., k + 1] << np.uint64(64 - bo))
        f[..., j, :] = v & np.uint64(0xFFF)
    f = f.reshape(T, nsb, 16, 32).astype(np.uint32)
    S = buf[cnt * 768: cnt * 896].copy().view("<u8").reshape(T, nsb, 8, 2)
    u = np.concatenate([S[..., 0], S[..., 1]], -1)
    ls = ((u[..., None] >> (3 * np.arange(16, dtype=np.uint64))) & np.uint64(7)).astype(np.uint8)
    dd = (u >> np.uint64(48)).astype(np.uint16)
    return {"fmt": "iq1_m", "d": untile(dd[..., None], 1).view(np.float16).reshape(N, nsb),
            "grid": untile(f & 2047, 32).astype(np.uint16), "dneg": untile(f >> 11, 32).astype(np.uint8),
            "ls": untile(ls, 16)}


def d2_bytes(fmt: str, N: int, K: int) -> int:
    return N * (K // QK) * ROW_SB_BYTES[fmt]


# ------------------------------------------------------------------------------------- decode tables
def d2_table(fmt: str, levels, grids) -> np.ndarray:
    """the shared-memory table, as uint32 words (byte i of a word = weight 4h + i of the entry)"""
    if fmt == "iq1_m":
        tern = grids["iq1s_tern"].astype(np.float64)
        out = np.zeros((4096, 2), np.uint32)
        for idx in range(4096):
            v = tern[idx & 2047] + (-0.125 if idx >> 11 else 0.125)
            for h in range(2):
                out[idx, h] = sum(e4m3_byte(v[4 * h + i]) << (8 * i) for i in range(4))
        return out.reshape(-1)
    gb = 8 if fmt == "iq2_xxs" else 9
    lv = grids["iq2xxs_lv" if fmt == "iq2_xxs" else "iq2xs_lv"]
    mb = [e4m3_byte(m) for m in levels]
    n = 1 << (gb + 4)
    out = np.zeros((2, n), np.uint32)
    gmask = (1 << gb) - 1
    for h in range(2):
        for idx in range(n):
            if h == 0:
                c = idx & 15
                g = (idx >> 4) & gmask
                bits = [(c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1]
                bits.append(((c >> 3) & 1) ^ bits[0] ^ bits[1] ^ bits[2])
            else:
                p = idx & 1
                g = (idx >> 1) & gmask
                c456 = idx >> (gb + 1)
                bits = [(c456 >> 0) & 1, (c456 >> 1) & 1, (c456 >> 2) & 1]
                bits.append(p ^ bits[0] ^ bits[1] ^ bits[2])
            word = 0
            for i in range(4):
                b = mb[lv[g, 4 * h + i]] | (0x80 if bits[i] else 0)
                word |= b << (8 * i)
            out[h, idx] = word
    return out.reshape(-1)


# -------------------------------------------------------------------------------------------- levels
def chosen_levels() -> dict[str, tuple]:
    z = np.load(GRIDS_NPZ)
    return {"iq2_xxs": tuple(float(v) for v in z["lv_xxs"]), "iq2_xs": tuple(float(v) for v in z["lv_xs"]),
            "iq1_m": None}


# ------------------------------------------------------------------------------------------- commands
def cmd_grids(args):
    g = grids_from_ggml(Path(args.ggml))
    lv_xxs = np.array(args.xxs if args.xxs else STOCK_LEVELS, np.float64)
    lv_xs = np.array(args.xs if args.xs else STOCK_LEVELS, np.float64)
    for v in list(lv_xxs) + list(lv_xs):
        e4m3_byte(v)
    np.savez(GRIDS_NPZ, iq2xxs_lv=g["iq2xxs_lv"], iq2xs_lv=g["iq2xs_lv"], iq1s_tern=g["iq1s_tern"],
             lv_xxs=lv_xxs, lv_xs=lv_xs)

    def arr(name, vals, per=4):
        rows = [", ".join(f"0x{int(v):016x}ull" for v in vals[i:i + per]) for i in range(0, len(vals), per)]
        return f"static const uint64_t {name}[{len(vals)}] = {{\n    " + ",\n    ".join(rows) + "\n};\n"

    hdr = ["// v41_d2_grids.h -- GENERATED by cuda/tools/d2/d2_ref.py grids; do not edit.",
           "// ggml IQ grids (llama.cpp ggml-common.h, MIT) and the D2 e4m3 re-fit magnitudes.",
           "#pragma once", "#include <cstdint>", "",
           f"// IQ2 magnitude levels 0x08/0x19/0x2b re-fit to e4m3-exact values (stock: 8, 25, 43)",
           f"static const float D2_LV_XXS[3] = {{{', '.join(f'{v:.1f}f' for v in lv_xxs)}}};",
           f"static const float D2_LV_XS[3] = {{{', '.join(f'{v:.1f}f' for v in lv_xs)}}};",
           f"static const uint8_t D2_LVB_XXS[3] = {{{', '.join(f'0x{e4m3_byte(v):02x}' for v in lv_xxs)}}};",
           f"static const uint8_t D2_LVB_XS[3] = {{{', '.join(f'0x{e4m3_byte(v):02x}' for v in lv_xs)}}};", "",
           arr("d2_iq2xxs_grid", g["iq2xxs_grid"]), arr("d2_iq2xs_grid", g["iq2xs_grid"]),
           arr("d2_iq1s_grid", g["iq1s_grid"])]
    GRIDS_H.write_text("\n".join(hdr))
    print(f"wrote {GRIDS_H} and {GRIDS_NPZ}: XXS levels {tuple(lv_xxs)}, XS levels {tuple(lv_xs)}")


def rel_err(x, xh, w=None):
    if w is None:
        return float(((x - xh) ** 2).sum() / (x ** 2).sum())
    return float((w * (x - xh) ** 2).sum() / (w * x ** 2).sum())


def cmd_refit(args):
    grids = load_grids()
    rng = np.random.default_rng(args.seed)
    res = {"rows": args.rows, "K": args.K, "seed": args.seed, "nsig": args.nsig, "weight": args.weight, "formats": {}}
    W = (lambda X: None) if args.weight == "uniform" else (lambda X: X.astype(np.float64) ** 2)
    # candidate e4m3 magnitude triples; the overall scale is free (absorbed by d), so a is in [6, 10]
    cands = []
    for a in e4m3_values_in(6.0, 10.0):
        for b in e4m3_values_in(a * 2.6, a * 3.7):
            for c in e4m3_values_in(a * 4.6, a * 6.2):
                cands.append((a, b, c))
    print(f"{len(cands)} e4m3 triples")
    xs_small = rng.standard_normal((args.screen_rows, args.K)).astype(np.float32)
    x = rng.standard_normal((args.rows, args.K)).astype(np.float32)
    # heavy-tailed control rows (Student-t, 5 dof), real expert rows are not Gaussian
    xt = rng.standard_t(5, (args.rows, args.K)).astype(np.float32)
    for fmt in ("iq2_xxs", "iq2_xs"):
        t0 = time.time()
        scr = []
        for lv in cands:
            c = quantize_iq2(xs_small, fmt, lv, grids, nsig=args.nsig, wmode=args.weight)
            scr.append((rel_err(xs_small, dequant_codes(c, lv, grids), W(xs_small)), lv))
        scr.sort()
        stock_s = rel_err(xs_small, dequant_codes(quantize_iq2(xs_small, fmt, STOCK_LEVELS, grids, nsig=args.nsig, wmode=args.weight), STOCK_LEVELS, grids), W(xs_small))
        top = [lv for _, lv in scr[:6]]
        for named in ((8.0, 24.0, 44.0), (8.0, 26.0, 44.0)):
            if named not in top:
                top.append(named)
        rows = []
        for data_name, X in (("gauss", x), ("t5", xt)):
            st = rel_err(X, dequant_codes(quantize_iq2(X, fmt, STOCK_LEVELS, grids, nsig=args.nsig, wmode=args.weight), STOCK_LEVELS, grids), W(X))
            for lv in top:
                e = rel_err(X, dequant_codes(quantize_iq2(X, fmt, lv, grids, nsig=args.nsig, wmode=args.weight), lv, grids), W(X))
                rows.append({"data": data_name, "levels": lv, "eps": e, "stock_eps": st, "loss_pct": 100 * (e / st - 1)})
        best = min((r for r in rows if r["data"] == "gauss"), key=lambda r: r["eps"])
        res["formats"][fmt] = {"screen_stock_eps": stock_s, "screen_top": [(e, lv) for e, lv in scr[:10]],
                               "eval": rows, "best_gauss": best["levels"], "secs": time.time() - t0}
        print(f"\n== {fmt} ({time.time() - t0:.0f} s); screen stock eps {stock_s:.5f}")
        for e, lv in scr[:10]:
            print(f"   screen {lv}: eps {e:.5f} ({100 * (e / stock_s - 1):+.2f}%)")
        for r in rows:
            print(f"   {r['data']:5s} {r['levels']}: eps {r['eps']:.5f} vs stock {r['stock_eps']:.5f}  ({r['loss_pct']:+.2f}%)")
    # IQ1_M: e4m3-exact as is (no re-fit); report its eps for reference
    for data_name, X in (("gauss", x), ("t5", xt)):
        c = quantize_iq1m(X, grids, nsig=args.nsig, wmode=args.weight)
        e = rel_err(X, dequant_codes(c, None, grids), W(X))
        res["formats"].setdefault("iq1_m", {})[data_name] = e
        print(f"   iq1_m {data_name}: eps {e:.5f} (grid already e4m3-exact: re-fit loss 0)")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float))
        print(f"wrote {args.json}")


V41_SHAPES = {"w1": (2304, 5120), "w3": (2304, 5120), "w2": (5120, 2304)}
MASTER = Path.home() / "models/DeepSeek-V4.1-Flash-1017"
BANK = Path.home() / "models/v41-work/s03/bank"


# ------------------------------------------------------------------------------- real expert rows
class STReader:
    """read-only memory-mapped safetensors file (raw storage bytes)"""
    DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "F8_E4M3": np.uint8, "F8_E8M0": np.uint8,
          "I8": np.int8, "U8": np.uint8, "I32": np.int32, "I64": np.int64, "U16": np.uint16, "U32": np.uint32}

    def __init__(self, path: Path):
        import struct
        self.path = Path(path)
        with open(self.path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            self.h = json.loads(fh.read(n))
        self.h.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="r")

    def get(self, name: str) -> np.ndarray:
        e = self.h[name]
        a, b = e["data_offsets"]
        return self.mm[self.base + a:self.base + b].view(self.DT[e["dtype"]]).reshape(e["shape"])


E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def mxfp4_dequant(wbytes: np.ndarray, scale: np.ndarray, rows=None) -> np.ndarray:
    """checkpoint float4_e2m1fn_x2 [R, C/2] + E8M0 [R, C/32] -> float32 [R, C] (low nibble = even element)"""
    b = np.asarray(wbytes).view(np.uint8)
    s = np.asarray(scale).view(np.uint8)
    if rows is not None:
        b, s = b[rows], s[rows]
    c = np.empty((b.shape[0], b.shape[1] * 2), np.uint8)
    c[:, 0::2] = b & 15
    c[:, 1::2] = b >> 4
    if (s == 0xFF).any():
        raise ValueError("E8M0 NaN scale")
    sc = np.ldexp(np.float32(1), s.astype(np.int32) - 127).astype(np.float32)
    R, C = c.shape
    return (E2M1[c].reshape(R, C // 32, 32) * sc.reshape(R, C // 32, 1)).reshape(R, C)


_MASTER_MAP = None


def master_expert(L: int, e: int, proj: str, rows=None) -> np.ndarray:
    """teacher MXFP4 expert projection (read-only master checkpoint) -> float32 [out, in] (or the given rows)"""
    global _MASTER_MAP
    if _MASTER_MAP is None:
        _MASTER_MAP = json.load(open(MASTER / "model.safetensors.index.json"))["weight_map"]
    n = f"layers.{L}.ffn.experts.{e}.{proj}"
    rd = STReader(MASTER / _MASTER_MAP[n + ".weight"])
    return mxfp4_dequant(rd.get(n + ".weight"), rd.get(n + ".scale"), rows)


def bank_imatrix(L: int):
    """s03 teacher bank: per-expert mean x^2 of the w1|w3 input [384, 5120] and of the w2 input [384, 2304],
    and the per-expert saliency sum (g * ||f||)"""
    z = np.load(BANK / f"L{L}.npz")
    n = np.maximum(z["n_tok"], 1)[:, None]
    return z["x2_in"] / n, z["x2_mid"] / n, z["sum"].sum(0), z["n_tok"]


def cmd_refit_real(args):
    """Grid re-fit on imatrix-weighted REAL expert rows: the teacher's MXFP4 experts (master checkpoint), the
    s03 bank's per-expert x^2 as the importance (search weights AND metric, so the two match: the synthetic
    sweep's -6% came from searching with x^2 and scoring unweighted). Same quantizer for every grid."""
    grids = load_grids()
    rng = np.random.default_rng(args.seed)
    t_start = time.time()
    # the sample: per layer the top-saliency experts plus random ones (routed at least min_tok times)
    sample = []
    for L in args.layers:
        a_in, a_mid, sal, ntok = bank_imatrix(L)
        ok = np.where(ntok >= args.min_tok)[0]
        top = ok[np.argsort(-sal[ok])][: args.top]
        rest = np.setdiff1d(ok, top)
        pick = list(top) + list(rng.choice(rest, args.experts - len(top), replace=False))
        for e in sorted(int(x) for x in pick):
            for proj in ("w1", "w3", "w2"):
                N, K = V41_SHAPES[proj]
                rows = np.sort(rng.choice(N, args.rows, replace=False))
                W = master_expert(L, e, proj, rows)
                imat = (a_mid if proj == "w2" else a_in)[e].astype(np.float32) + 1e-12
                sample.append({"L": L, "e": e, "proj": proj, "W": W, "imat": imat})
    print(f"{len(sample)} tensors ({args.rows} rows each) from layers {args.layers}, {time.time() - t_start:.0f} s", flush=True)

    def eps_of(fmt, lv, items):
        num = den = 0.0
        per = []
        for it in items:
            X, A = it["W"], it["imat"]
            if fmt == "iq1_m":
                c = quantize_iq1m(X, grids, nsig=args.nsig, imat=A)
                Xh = dequant_codes(c, None, grids)
            else:
                c = quantize_iq2(X, fmt, lv, grids, nsig=args.nsig, imat=A)
                Xh = dequant_codes(c, lv, grids)
            w = np.broadcast_to(A, X.shape)
            n_, d_ = float((w * (X - Xh) ** 2).sum()), float((w * X.astype(np.float64) ** 2).sum())
            num += n_; den += d_; per.append(n_ / d_)
        return num / den, np.array(per)

    # wider than the synthetic sweep's box (b <= 3.7a, c <= 6.2a): heavy-tailed real rows pick c ~ 6a at its edge
    cands = []
    for a in e4m3_values_in(6.0, 10.0):
        for b in e4m3_values_in(a * 2.6, a * args.bmax):
            for c in e4m3_values_in(a * 4.6, a * args.cmax):
                cands.append((a, b, c))
    # screen on a subset (first rows of a few tensors), evaluate the leaders on everything
    scr_items = [dict(it, W=it["W"][: args.screen_rows]) for it in sample[:: max(1, len(sample) // args.screen_tensors)]]
    res = {"layers": args.layers, "experts_per_layer": args.experts, "rows": args.rows, "nsig": args.nsig,
           "tensors": [(it["L"], it["e"], it["proj"]) for it in sample], "formats": {}}
    for fmt in ("iq2_xxs", "iq2_xs"):
        t0 = time.time()
        stock_s, _ = eps_of(fmt, STOCK_LEVELS, scr_items)
        scr = sorted((eps_of(fmt, lv, scr_items)[0], lv) for lv in cands)
        print(f"\n== {fmt}: screen {len(cands)} triples on {len(scr_items)} x {args.screen_rows} rows, "
              f"{time.time() - t0:.0f} s; stock {stock_s:.5f}", flush=True)
        for e, lv in scr[:8]:
            print(f"   screen {lv}: {e:.5f} ({100 * (e / stock_s - 1):+.2f}%)", flush=True)
        top = [lv for _, lv in scr[: args.eval_top]]
        for named in ((10.0, 28.0, 48.0), (8.0, 24.0, 44.0), (8.0, 26.0, 44.0)):
            if named not in top:
                top.append(named)
        st_eps, st_per = eps_of(fmt, STOCK_LEVELS, sample)
        rows = []
        for lv in top:
            e, per = eps_of(fmt, lv, sample)
            rel = per / st_per - 1
            # paired over tensors: mean relative change and a bootstrap 95% interval
            bs = np.array([rel[rng.integers(0, len(rel), len(rel))].mean() for _ in range(2000)])
            by = {p: float(np.mean([r for r, it in zip(rel, sample) if it["proj"] == p])) for p in ("w1", "w3", "w2")}
            rows.append({"levels": lv, "eps": e, "stock_eps": st_eps, "pooled_pct": 100 * (e / st_eps - 1),
                         "paired_mean_pct": 100 * float(rel.mean()), "ci95_pct": [100 * float(np.quantile(bs, 0.025)), 100 * float(np.quantile(bs, 0.975))],
                         "by_proj_pct": {k: 100 * v for k, v in by.items()}, "worse_tensors": int((rel > 0).sum())})
            r = rows[-1]
            print(f"   {lv}: eps {e:.5f} vs stock {st_eps:.5f} pooled {r['pooled_pct']:+.2f}%, paired {r['paired_mean_pct']:+.2f}% "
                  f"[{r['ci95_pct'][0]:+.2f}, {r['ci95_pct'][1]:+.2f}], w1/w3/w2 {by['w1'] * 100:+.2f}/{by['w3'] * 100:+.2f}/{by['w2'] * 100:+.2f}%, "
                  f"worse on {r['worse_tensors']}/{len(rel)}", flush=True)
        best = min(rows, key=lambda r: r["eps"])
        res["formats"][fmt] = {"screen_stock_eps": stock_s, "screen_top": [(e, lv) for e, lv in scr[:12]], "eval": rows,
                               "best": best["levels"], "secs": time.time() - t0}
        print(f"   best on real rows: {best['levels']} ({best['pooled_pct']:+.2f}% pooled)", flush=True)
    e1, _ = eps_of("iq1_m", None, sample)
    res["formats"]["iq1_m"] = {"eps": e1}
    print(f"\n   iq1_m: eps {e1:.5f} (grid e4m3-exact as is, re-fit loss 0)")
    res["secs"] = time.time() - t_start
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float))
        print(f"wrote {args.json}")


def cmd_golden(args):
    grids = load_grids()
    levels = chosen_levels()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    meta = {"seed": args.seed, "levels": {k: v for k, v in levels.items()}, "tensors": []}
    for fmt in (args.fmts or FMTS):
        tab = d2_table(fmt, levels[fmt], grids)
        tab.astype("<u4").tofile(out / f"{fmt}.table.bin")
        for name, (N, K) in V41_SHAPES.items():
            if args.rows:
                N = min(N, args.rows)
            t0 = time.time()
            x = (rng.standard_normal((N, K)) * 0.02).astype(np.float32)
            imat = rng.gamma(2.0, 0.5, K).astype(np.float32)          # a synthetic importance vector
            if fmt == "iq1_m":
                c = quantize_iq1m(x, grids, nsig=args.nsig, imat=imat)
            else:
                c = quantize_iq2(x, fmt, levels[fmt], grids, nsig=args.nsig, imat=imat)
            w = dequant_codes(c, levels[fmt], grids)
            w32 = w.astype(np.float32)
            assert np.array_equal(w32.astype(np.float64), w), "dequant not exact in fp32"
            # round trips: codes -> ggml blocks -> codes ; codes -> D2 -> codes
            gb = to_ggml_blocks(c)
            assert gb.size == d2_bytes(fmt, N, K)
            c2 = from_ggml_blocks(gb, fmt, N, K)
            d2 = d2_pack(c2)
            assert d2.size == d2_bytes(fmt, N, K), (d2.size, d2_bytes(fmt, N, K))
            c3 = d2_unpack(d2, fmt, N, K)
            w3 = dequant_codes(c3, levels[fmt], grids)
            assert np.array_equal(w3, w), f"{fmt} {name}: D2 round trip changed the weights"
            d2.tofile(out / f"{fmt}.{name}.d2.bin")
            w32.tofile(out / f"{fmt}.{name}.deq.f32")
            e = rel_err(x, w)
            meta["tensors"].append({"fmt": fmt, "name": name, "N": N, "K": K, "bytes": int(d2.size),
                                    "bpw": d2.size * 8 / (N * K), "eps": e})
            print(f"{fmt:8s} {name} {N}x{K}: {d2.size} B ({d2.size * 8 / (N * K):.4f} bpw), eps {e:.5f}, "
                  f"round trips exact, {time.time() - t0:.0f} s", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}")


def random_codes(fmt, N, K, rng):
    ne = K // 8
    nsb = K // QK
    d = f16(rng.uniform(0.002, 0.02, (N, nsb)))
    if fmt == "iq2_xxs":
        return {"fmt": fmt, "d": d, "grid": rng.integers(0, 256, (N, ne)).astype(np.uint16),
                "s7": rng.integers(0, 128, (N, ne)).astype(np.uint8), "ls": rng.integers(0, 16, (N, K // 32)).astype(np.uint8)}
    if fmt == "iq2_xs":
        return {"fmt": fmt, "d": d, "grid": rng.integers(0, 512, (N, ne)).astype(np.uint16),
                "s7": rng.integers(0, 128, (N, ne)).astype(np.uint8), "ls": rng.integers(0, 16, (N, K // 16)).astype(np.uint8)}
    return {"fmt": fmt, "d": d, "grid": rng.integers(0, 2048, (N, ne)).astype(np.uint16),
            "dneg": rng.integers(0, 2, (N, ne)).astype(np.uint8), "ls": rng.integers(0, 8, (N, K // 16)).astype(np.uint8)}


def cmd_selftest(args):
    grids = load_grids()
    levels = chosen_levels()
    rng = np.random.default_rng(7)
    for fmt in FMTS:
        for N, K in ((16, 256), (32, 512), (48, 2304)):
            c = random_codes(fmt, N, K, rng)
            gb = to_ggml_blocks(c)
            c2 = from_ggml_blocks(gb, fmt, N, K)
            for k in c:
                if k != "fmt":
                    assert np.array_equal(np.asarray(c[k]).view(np.uint16) if c[k].dtype == np.float16 else c[k],
                                          np.asarray(c2[k]).view(np.uint16) if c2[k].dtype == np.float16 else c2[k]), (fmt, k, "ggml")
            d2 = d2_pack(c)
            assert d2.size == d2_bytes(fmt, N, K)
            c3 = d2_unpack(d2, fmt, N, K)
            for k in c:
                if k != "fmt":
                    a, b = np.asarray(c[k]), np.asarray(c3[k])
                    if a.dtype == np.float16:
                        a, b = a.view(np.uint16), b.view(np.uint16)
                    assert np.array_equal(a.astype(np.int64), b.astype(np.int64)), (fmt, k, "d2")
            # the table decode reproduces ggml-semantics dequant (signs, parity, levels, delta)
            tab = d2_table(fmt, levels[fmt], grids).reshape(-1) if N <= 32 else None
            if tab is not None:
                w = dequant_codes(c, levels[fmt], grids)
                wt = table_dequant(d2, fmt, N, K, tab)
                assert np.array_equal(w, wt), f"{fmt}: table decode differs"
        print(f"{fmt}: ggml <-> codes <-> D2 round trips and table decode bit-exact")
        if args.ggml_chk:   # our ggml-semantics dequant vs llama.cpp's own dequantize_row_* (stock IQ2 levels)
            import subprocess
            import tempfile
            N, K = 64, 2304
            c = random_codes(fmt, N, K, rng)
            with tempfile.TemporaryDirectory() as td:
                bp, op = Path(td) / "b.bin", Path(td) / "y.f32"
                to_ggml_blocks(c).tofile(bp)
                subprocess.run([args.ggml_chk, str(FMTS.index(fmt)), str(bp), str(N * K), str(op)], check=True)
                y = np.fromfile(op, np.float32).reshape(N, K)
            w = dequant_codes(c, STOCK_LEVELS if fmt != "iq1_m" else None, grids).astype(np.float32)
            print(f"{fmt}: vs llama.cpp dequantize_row_{fmt} (stock levels): {int((y != w).sum())} / {y.size} differ, "
                  f"max |diff| {float(np.abs(y - w).max()):.3g}")
            assert np.array_equal(y, w), f"{fmt}: ggml dequant mismatch"


def table_dequant(d2: np.ndarray, fmt: str, N: int, K: int, tab: np.ndarray) -> np.ndarray:
    """decode D2 bytes the way the kernel does (fields -> table words -> e4m3 bytes), scalar python"""
    nsb = K // QK
    cnt = (N // 16) * nsb
    tb = tab.astype("<u4").view(np.uint8)
    w = np.zeros((N, K))
    u32 = d2.view("<u4")
    for T in range(N // 16):
        for s in range(nsb):
            idx = T * nsb + s
            for g in range(8):
                for t in range(4):
                    h = t & 1
                    for hr in range(2):
                        row = T * 16 + g + 8 * hr
                        for step in range(16):
                            if fmt in ("iq2_xxs", "iq2_xs"):
                                b, q = step >> 1, step & 1
                                word = int(u32[(idx * 1024 + b * 128 + g * 16) // 4 + 2 * hr + q])
                                if fmt == "iq2_xxs":
                                    start = 15 * (t >> 1) + 3 * h
                                    fld = (word >> start) & 0xFFF
                                    off = (h << 14) | (fld << 2)
                                    sc4 = (int(u32[(idx * 1024 + b * 128 + g * 16) // 4 + 2 * hr]) >> 30) | \
                                          ((int(u32[(idx * 1024 + b * 128 + g * 16) // 4 + 2 * hr + 1]) >> 30) << 2)
                                    dw = int(u32[(cnt * 1024 + idx * 32 + g * 4) // 4])
                                    dv = float(np.uint16((dw >> (16 * hr)) & 0xFFFF).view(np.float16))
                                    m = dv * (0.5 + sc4) * 0.25
                                else:
                                    start = 16 * (t >> 1) + 3 * h
                                    fld = (word >> start) & 0x1FFF
                                    off = (h << 15) | (fld << 2)
                                    so = cnt * 1024 + idx * 128 + g * 16 + 8 * hr
                                    su = int(d2[so: so + 8].copy().view("<u8")[0])
                                    ls = (su >> (4 * step)) & 15
                                    dw = int(u32[(cnt * 1152 + idx * 32 + g * 4) // 4])
                                    dv = float(np.uint16((dw >> (16 * hr)) & 0xFFFF).view(np.float16))
                                    m = dv * (0.5 + ls) * 0.25
                            else:
                                p = t >> 1
                                words = [int(u32[(idx * 768 + c * 256 + (g * 2 + p) * 16) // 4 + i]) for c in range(3) for i in range(4)]
                                stream = sum(words[6 * hr + i] << (32 * i) for i in range(6))
                                fld = (stream >> (12 * step)) & 0xFFF
                                off = (fld << 3) | (h << 2)
                                su = int(d2[cnt * 768 + idx * 128 + g * 16 + 8 * hr: cnt * 768 + idx * 128 + g * 16 + 8 * hr + 8].copy().view("<u8")[0])
                                ls = (su >> (3 * step)) & 7
                                dv = float(np.uint16(su >> 48).view(np.float16))
                                m = dv * (2 * ls + 1)
                            for i in range(4):
                                k = s * QK + 16 * step + 4 * t + i
                                w[row, k] = m * E4M3[tb[off + i]]
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("grids")
    a.add_argument("--ggml", default=str(DEFAULT_GGML))
    a.add_argument("--xxs", type=float, nargs=3)
    a.add_argument("--xs", type=float, nargs=3)
    a = sp.add_parser("refit")
    a.add_argument("--rows", type=int, default=128)
    a.add_argument("--screen-rows", type=int, default=16)
    a.add_argument("--K", type=int, default=4096)
    a.add_argument("--nsig", type=int, default=15)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--weight", choices=("uniform", "x2"), default="uniform",
                   help="search weights and eps metric: uniform MSE, or ggml's no-imatrix x^2 weighting")
    a.add_argument("--json")
    a = sp.add_parser("refit-real")
    a.add_argument("--layers", type=int, nargs="+", default=[5, 20, 35])
    a.add_argument("--experts", type=int, default=7, help="experts per layer (top-saliency + random)")
    a.add_argument("--top", type=int, default=3, help="of which top by s03 saliency")
    a.add_argument("--min-tok", type=int, default=64, help="only experts routed at least this often in s03")
    a.add_argument("--rows", type=int, default=64, help="random rows per tensor")
    a.add_argument("--screen-tensors", type=int, default=12)
    a.add_argument("--screen-rows", type=int, default=16)
    a.add_argument("--eval-top", type=int, default=6)
    a.add_argument("--bmax", type=float, default=4.0, help="candidate box: b <= bmax * a")
    a.add_argument("--cmax", type=float, default=7.4, help="candidate box: c <= cmax * a")
    a.add_argument("--nsig", type=int, default=15)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--json")
    a = sp.add_parser("golden")
    a.add_argument("--out", required=True)
    a.add_argument("--rows", type=int, default=0, help="cap rows per tensor (0 = real shapes)")
    a.add_argument("--nsig", type=int, default=7)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--fmts", nargs="+", choices=FMTS)
    a = sp.add_parser("selftest")
    a.add_argument("--ggml-chk", help="binary wrapping llama.cpp dequantize_row_{iq2_xxs,iq2_xs,iq1_m}")
    args = ap.parse_args()
    {"grids": cmd_grids, "refit": cmd_refit, "refit-real": cmd_refit_real, "golden": cmd_golden,
     "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
