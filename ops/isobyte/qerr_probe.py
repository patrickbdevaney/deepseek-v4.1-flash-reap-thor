#!/usr/bin/env python3
"""Iso-byte sweep, sensitivity input 1: per-format quantization error on REAL MXFP4 experts (CPU only).

For sampled (layer, expert) pairs it reads the expert's MXFP4 bytes from the teacher shards (the master truth),
dequantizes them exactly (ops/lib/ggml_quants.src_dequant), quantizes a row subset of w1|w3 and w2 to every
expert level once, FROM THE SOURCE, and reports the imatrix-weighted relative error

    eps = sum (W - Q(W))^2 * a  /  sum W^2 * a        a = per-column mean x^2 of THAT expert's input (s03 bank)

which is the expected relative error energy of the projection's output under the calibration activations.
Formats:
  ggml types (IQ1_S .. IQ3_S, Q2_K, Q3_K) via libggml-base.so's own quantizers with the expert's imatrix
  (ggml_quantize_chunk: what llama-quantize does, RTN + imatrix-weighted search; no GPU, no CUDA library),
  KT2 / KT3 via ops/lib/kt.py (the CUDA server's trellis; no-feedback Viterbi encode, as s07's error table).
GPTQ error feedback (s07 thor builds) is not applied here: eps is the RTN error of each format, so it ranks
formats; the build's GPTQ lowers every format's error by a roughly common factor (measure with --gptq later).

    python3 ops/isobyte/qerr_probe.py run --layers 3 20 35 --experts 6 --rows 128 [--kt]
    -> ops/isobyte/out/qerr.json

RSS: one expert at a time (~0.5 GB peak). Reads ~57 MB of shard bytes per expert.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.isobyte import budget as BU  # noqa: E402

LIB = Path(os.environ.get("ISOBYTE_GGML_BASE",
                          REPO / "llamacpp" / "llama.cpp" / "build-thor" / "bin" / "libggml-base.so"))
GGML_ID = {v: k for k, v in BU.GGML_TYPE_NAMES.items()}
GGML_FORMATS = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "Q3_K", "IQ3_S"]


class _Traits(ctypes.Structure):
    _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64),
                ("blck_size_interleave", ctypes.c_int64), ("type_size", ctypes.c_size_t),
                ("is_quantized", ctypes.c_bool), ("to_float", ctypes.c_void_p), ("from_float_ref", ctypes.c_void_p)]


_TO_FLOAT = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)


class Ggml:
    def __init__(self, path: Path = LIB):
        self.L = ctypes.CDLL(str(path))
        self.L.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.L.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
                                               ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                               ctypes.POINTER(ctypes.c_float)]
        self.L.ggml_row_size.restype = ctypes.c_size_t
        self.L.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        self.L.ggml_get_type_traits.restype = ctypes.POINTER(_Traits)
        self.L.ggml_get_type_traits.argtypes = [ctypes.c_int]
        self.L.ggml_quantize_init.argtypes = [ctypes.c_int]

    def row_size(self, fmt: str, n: int) -> int:
        return int(self.L.ggml_row_size(GGML_ID[fmt], n))

    def roundtrip(self, fmt: str, W: np.ndarray, imat: np.ndarray) -> np.ndarray:
        t = GGML_ID[fmt]
        self.L.ggml_quantize_init(t)
        W = np.ascontiguousarray(W, np.float32)
        R, C = W.shape
        rs = self.row_size(fmt, C)
        buf = (ctypes.c_uint8 * (rs * R))()
        im = np.ascontiguousarray(imat, np.float32)
        n = self.L.ggml_quantize_chunk(t, W.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), buf, 0, R, C,
                                       im.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        assert n == rs * R, (fmt, n, rs * R)
        tf = _TO_FLOAT(self.L.ggml_get_type_traits(t).contents.to_float)
        out = np.empty((R, C), np.float32)
        base = ctypes.addressof(buf)
        for r in range(R):
            tf(ctypes.c_void_p(base + r * rs), out[r].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), C)
        return out


def rel_err(W: np.ndarray, Wq: np.ndarray, a: np.ndarray) -> float:
    d = W.astype(np.float64) - Wq
    return float((d * d * a).sum() / max((W.astype(np.float64) ** 2 * a).sum(), 1e-30))


def expert_weights(L: int, e: int):
    from ops.lib import ggml_quants as G, st_io
    rd = st_io.Reader(BU.TEACHER / f"model-{L + 3:05d}-of-00048.safetensors")   # ops/lib/shards.shard_for_layer
    out = {}
    for p in ("w1", "w2", "w3"):
        k = f"layers.{L}.ffn.experts.{e}.{p}"
        out[p] = G.src_dequant(rd.get(k + ".weight"), rd.get(k + ".scale"))
    return out


def pick_experts(L: int, n: int, seed: int) -> list[int]:
    """half top by REAP-sum saliency, half uniform random (as s07 layer_errors)."""
    z = np.load(BU.WORK / "s03" / "bank" / f"L{L}.npz")
    sal = z["sum"].sum(0)
    top = list(np.argsort(-sal)[: n // 2])
    rng = np.random.default_rng(seed + L)
    rest = [int(x) for x in rng.permutation(BU.N_EXPERTS) if x not in top][: n - len(top)]
    return sorted(int(x) for x in top + rest)


def probe(L: int, experts: list[int], rows: int, kt: bool, seed: int, gg: Ggml) -> dict:
    z = np.load(BU.WORK / "s03" / "bank" / f"L{L}.npz")
    n_tok = np.maximum(z["n_tok"], 1)
    x2_in, x2_mid = z["x2_in"], z["x2_mid"]
    rng = np.random.default_rng(seed * 1000 + L)
    res = {}
    for e in experts:
        t0 = time.time()
        W = expert_weights(L, e)
        a_in = (x2_in[e] / n_tok[e] + 1e-12).astype(np.float32)
        a_mid = (x2_mid[e] / n_tok[e] + 1e-12).astype(np.float32)
        r13 = np.sort(rng.choice(BU.INTER, rows, replace=False))
        r2 = np.sort(rng.choice(BU.DIM, rows, replace=False))
        parts = {"w13": [(W["w1"][r13], a_in), (W["w3"][r13], a_in)], "w2": [(W["w2"][r2], a_mid)]}
        er = {"w13": {}, "w2": {}}
        for part, mats in parts.items():
            for f in GGML_FORMATS:
                er[part][f] = float(np.mean([rel_err(M, gg.roundtrip(f, M, a), a) for M, a in mats]))
            if kt:
                from ops.lib import kt as KT
                sg = KT.signs(f"L{L}.{part}", mats[0][0].shape[1])
                for f in ("KT2", "KT3"):
                    vals = []
                    for M, a in mats:
                        wt = np.repeat(a.reshape(-1, KT.RHT).mean(1), KT.RHT).astype(np.float32)
                        Mq = KT.dequant(f, *KT.quantize_rows(M, f, sg, wt), M.shape[1], sg)
                        vals.append(rel_err(M, Mq, a))
                    er[part][f] = float(np.mean(vals))
            er[part]["MXFP4"] = 0.0
        res[str(e)] = {"eps": er, "sal": float(z["sum"].sum(0)[e]), "s": round(time.time() - t0, 1)}
        print(f"L{L} e{e}: Q2_K w13 {er['w13']['Q2_K']:.4f} w2 {er['w2']['Q2_K']:.4f} | "
              f"IQ2_XXS {er['w13']['IQ2_XXS']:.4f} | IQ1_S {er['w13']['IQ1_S']:.4f} ({res[str(e)]['s']} s)", flush=True)
    return res


def summarize(raw: dict) -> dict:
    """per layer and pooled: median eps per format and part, and eps relative to Q2_K (format efficiency)."""
    out = {}
    pooled = {"w13": {}, "w2": {}}
    for L, ex in raw.items():
        d = {"w13": {}, "w2": {}}
        for part in d:
            fmts = next(iter(ex.values()))["eps"][part].keys()
            for f in fmts:
                v = [x["eps"][part][f] for x in ex.values()]
                d[part][f] = float(np.median(v))
                pooled[part].setdefault(f, []).extend(v)
        out[L] = d
    out["pooled_median"] = {p: {f: float(np.median(v)) for f, v in d.items()} for p, d in pooled.items()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--layers", type=int, nargs="+", default=[3, 20, 35])
    r.add_argument("--experts", type=int, default=6)
    r.add_argument("--rows", type=int, default=128)
    r.add_argument("--kt", action="store_true")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default=str(REPO / "ops" / "isobyte" / "out" / "qerr.json"))
    a = ap.parse_args(argv)
    gg = Ggml()
    raw = {}
    for L in a.layers:
        raw[str(L)] = probe(L, pick_experts(L, a.experts, a.seed), a.rows, a.kt, a.seed, gg)
    res = {"method": "imatrix-weighted relative error, RTN-class quantizers from the MXFP4 source",
           "rows_per_projection": a.rows, "layers": a.layers, "kt": a.kt, "lib": str(LIB),
           "raw": raw, "summary": summarize(raw)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"]["pooled_median"], indent=1))


if __name__ == "__main__":
    sys.exit(main())
