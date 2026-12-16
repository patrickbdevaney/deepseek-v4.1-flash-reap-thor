"""S5 expert quantizer: one (layer, teacher expert, level) -> the stored bytes of a pooled thor-v1 build.

Shared by the S5 builder (ops/s5/s5_build.py) and the S2-lite fake-quant harness (ops/s5/s2lite.py), so the
fake-quant arm and the CUDA build are the same bytes (S5 G3 compares them within +-0.03 kl32).

LEVELS (one pool type each; ops/lib/thor_format.md "D2 experts and typed pools"):
  MXFP4        the master's own bytes (MXFP4_SRC), verbatim
  Q3_K, Q2_K   ggml blocks: POOL384's GPTQ bytes when that layer's pool type equals the level for the
               projection (the pool is GPTQ'd from the master under teacher routing), else ggml
               imatrix RTN (ggml_quantize_chunk, what llama-quantize does)
  IQ2_XS       D2_IQ2_XS: python ggml-semantics quantizer at the build's D2 levels (d2_ref), nsig 5
  IQ2_XXS      D2_IQ2_XXS: same, nsig 5
  IQ1_M        D2_IQ1_M: ggml C IQ1_M (D2 IQ1_M is ggml IQ1_M bit for bit)
  T(Q3_K|IQ2_XXS), T(Q2_K|IQ1_M)  tier rungs: w1/w3 rows [0, 768) and w2 columns [0, 768) at the K-quant
               (ggml RTN), the rest at the D2 format. No neuron permutation in v1 (rows [0, 768) as stored).
Measured on L20 e7 w2 (imatrix-weighted relative error, 2026-11-24): ggml IQ2_XXS 0.110 vs python D2 nsig 5
0.098 (nsig 1: 0.133, nsig 9: 0.098); ggml IQ2_XS 0.084 vs python nsig 3 0.077, nsig 9 0.074; ggml IQ1_M
0.187; stock levels {8, 25, 43} at nsig 5: 0.0988 vs the D2 levels 0.0982. Python IQ1_M is ~25x
slower than ggml C (230 s vs 9 s per projection), hence ggml C for IQ1_M.

IMPORTANCE (per expert, per projection input column), plan section 3.2 "importance statistics":
  w1|w3: s03 bank mean x^2 of the FFN input (normalised to mean 1) + S1 g^2-weighted x^2 with toolcall and
         multilingual x2 (normalised), shrunk toward the layer statistic with n0 = 5,120 tokens
  w2:    the same with the expert's mid activations; the layer statistic is the token-weighted mean over experts
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "cuda" / "tools" / "d2"))
import d2_ref as R  # noqa: E402
import d2_convert as DC  # noqa: E402

DIM, INTER, QK = 5120, 2304, 256
WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
POOL = WORK / "thor" / "POOL384"
# 1214 SHIP: S5_IMP_WORK = the work root whose s03/bank + s1/bank feed importance() (default V41_WORK); dry runs may
# point it at the 1017 banks as a stand-in. A missing POOL384 under V41_WORK already means "no pool bytes" (RTN).
IMP_WORK = Path(os.environ.get("S5_IMP_WORK", str(WORK)))
GGML_LIB = Path(os.environ.get("S5_GGML_BASE", Path.home() / "deepseek-v4.1-flash-reap-thor" / "llamacpp" / "llama.cpp"
                               / "build-thor" / "bin" / "libggml-base.so"))
GGML_ID = {"Q2_K": 10, "Q3_K": 11, "IQ2_XXS": 16, "IQ2_XS": 17, "IQ1_M": 29}
KQ_BB = {"Q2_K": 84, "Q3_K": 110}
D2_SB = {"D2_IQ2_XXS": 66, "D2_IQ2_XS": 74, "D2_IQ1_M": 56}
D2_FMT = {"D2_IQ2_XXS": "iq2_xxs", "D2_IQ2_XS": "iq2_xs", "D2_IQ1_M": "iq1_m"}
NSIG = {"iq2_xxs": 5, "iq2_xs": 5}
RUNG_SPLIT = 768
PROJ = ("w1", "w3", "w2")
SHAPE = {"w1": (INTER, DIM), "w3": (INTER, DIM), "w2": (DIM, INTER)}

# level -> pool spec. Order = pool order inside a layer (descending bytes per expert).
LEVELS = {
    "MXFP4": {"q13": "MXFP4_SRC", "q2": "MXFP4_SRC"},
    "Q3_K": {"q13": "Q3_K", "q2": "Q3_K"},
    "Q2_K": {"q13": "Q2_K", "q2": "Q2_K"},
    "T(Q3_K|IQ2_XXS)": {"q13": "Q3_K", "q2": "Q3_K", "split": RUNG_SPLIT, "lo": "D2_IQ2_XXS"},
    "IQ2_XS": {"q13": "D2_IQ2_XS", "q2": "D2_IQ2_XS"},
    "T(Q2_K|IQ1_M)": {"q13": "Q2_K", "q2": "Q2_K", "split": RUNG_SPLIT, "lo": "D2_IQ1_M"},
    "IQ2_XXS": {"q13": "D2_IQ2_XXS", "q2": "D2_IQ2_XXS"},
    "IQ1_M": {"q13": "D2_IQ1_M", "q2": "D2_IQ1_M"},
}
ALIASES = {"MXFP4_SRC": "MXFP4"}


def level_name(lv: str) -> str:
    lv = ALIASES.get(lv, lv)
    if lv not in LEVELS:
        raise SystemExit(f"unknown S5 level {lv!r} (known: {list(LEVELS)})")
    return lv


def part_bytes(qt: str, rows: int, cols: int) -> int:
    """stored bytes of one [rows, cols] matrix of one expert in pool qtype qt"""
    if qt == "MXFP4_SRC":
        return rows * cols // 2 + rows * cols // 32
    if qt in KQ_BB:
        return rows * (cols // QK) * KQ_BB[qt]
    return rows * (cols // QK) * D2_SB[qt]


def parts(level: str) -> list[tuple[str, str, str, int, int, slice, slice]]:
    """-> [(proj, part, qtype, rows, cols, row_slice, col_slice)]; part '' = whole, 'hi' / 'lo' = rung halves"""
    s = LEVELS[level_name(level)]
    out = []
    for p in PROJ:
        o, i = SHAPE[p]
        q = s["q2"] if p == "w2" else s["q13"]
        if "split" not in s:
            out.append((p, "", q, o, i, slice(None), slice(None)))
            continue
        R_ = s["split"]
        if p == "w2":
            out.append((p, "hi", q, o, R_, slice(None), slice(0, R_)))
            out.append((p, "lo", s["lo"], o, i - R_, slice(None), slice(R_, None)))
        else:
            out.append((p, "hi", q, R_, i, slice(0, R_), slice(None)))
            out.append((p, "lo", s["lo"], o - R_, i, slice(R_, None), slice(None)))
    return out


def expert_bytes(level: str) -> int:
    return sum(part_bytes(q, r, c) for _, _, q, r, c, _, _ in parts(level))


# ----------------------------------------------------------------------------- ggml C
class Ggml:
    """ggml_quantize_chunk -> raw ggml block bytes (no dequant)"""

    def __init__(self, path: Path = GGML_LIB):
        self.L = ctypes.CDLL(str(path))
        self.L.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.L.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
                                               ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                               ctypes.POINTER(ctypes.c_float)]
        self.L.ggml_row_size.restype = ctypes.c_size_t
        self.L.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        self.L.ggml_quantize_init.argtypes = [ctypes.c_int]

    def blocks(self, fmt: str, W: np.ndarray, imat: np.ndarray) -> np.ndarray:
        t = GGML_ID[fmt]
        self.L.ggml_quantize_init(t)
        W = np.ascontiguousarray(W, np.float32)
        Rn, C = W.shape
        rs = int(self.L.ggml_row_size(t, C))
        out = np.empty((Rn, rs), np.uint8)
        im = np.ascontiguousarray(imat, np.float32)
        assert im.shape == (C,), (im.shape, C)
        n = self.L.ggml_quantize_chunk(t, W.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out.ctypes.data, 0, Rn, C,
                                       im.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        assert n == rs * Rn, (fmt, n, rs * Rn)
        return out


_GG = None


def gg() -> Ggml:
    global _GG
    if _GG is None:
        _GG = Ggml()
    return _GG


# ----------------------------------------------------------------------------- importance
def importance(L: int, n0: float = 5120.0, s1: bool = True) -> dict:
    """{'in': [384, 5120], 'mid': [384, 2304]} float32 per-expert column importance (mean ~1 per expert)."""
    b3 = np.load(IMP_WORK / "s03" / "bank" / f"L{L}.npz")
    n = b3["n_tok"].astype(np.float64)
    nn = np.maximum(n, 1)[:, None]
    x_in, x_mid = b3["x2_in"] / nn, b3["x2_mid"] / nn
    norm = lambda a: a / np.maximum(a.mean(axis=-1, keepdims=True), 1e-30)
    A_in, A_mid = norm(x_in + 1e-30), norm(x_mid + 1e-30)
    s1p = IMP_WORK / "s1" / "bank" / f"L{L}.npz"
    used_s1 = False
    if s1 and s1p.exists():
        y = np.load(s1p)
        bw = np.array([2.0 if str(b) in ("toolcall", "multilingual") else 1.0 for b in y["buckets"]])
        g_in = np.einsum("b,bef->ef", bw, y["x2g_in"])
        g_mid = np.einsum("b,bef->ef", bw, y["x2g_mid"])
        have = g_in.sum(-1) > 0
        A_in = np.where(have[:, None], A_in + norm(g_in + 1e-30), A_in)
        A_mid = np.where(have[:, None], A_mid + norm(g_mid + 1e-30), A_mid)
        n = n + y["n_tok"]
        used_s1 = True
    # layer statistics: w1|w3 input = the FFN input (shared-expert bank, every token); w2 input = token-weighted
    lay_in = norm(b3["x2_in_sh"][None] / max(float(b3["n_tok_sh"][0]), 1.0) + 1e-30)
    w = n / max(n.sum(), 1.0)
    lay_mid = norm((A_mid * w[:, None]).sum(0, keepdims=True))
    A_in, A_mid = norm(A_in), norm(A_mid)
    k = (n / (n + n0))[:, None]
    return {"in": (k * A_in + (1 - k) * lay_in).astype(np.float32),
            "mid": (k * A_mid + (1 - k) * lay_mid).astype(np.float32), "n_tok": n, "s1": used_s1, "n0": n0}


# ----------------------------------------------------------------------------- sources
_MAP = None
_READERS: dict = {}


def master_reader(L: int, e: int, proj: str):
    global _MAP
    if _MAP is None:
        import json
        _MAP = json.load(open(R.MASTER / "model.safetensors.index.json"))["weight_map"]
    n = f"layers.{L}.ffn.experts.{e}.{proj}"
    f = _MAP[n + ".weight"]
    if f not in _READERS:
        _READERS[f] = R.STReader(R.MASTER / f)
    return _READERS[f], n


def master_raw(L: int, e: int, proj: str) -> tuple[np.ndarray, np.ndarray]:
    rd, n = master_reader(L, e, proj)
    return np.asarray(rd.get(n + ".weight")).view(np.uint8), np.asarray(rd.get(n + ".scale")).view(np.uint8)


def master_f32(L: int, e: int, proj: str) -> np.ndarray:
    w, s = master_raw(L, e, proj)
    return R.mxfp4_dequant(w, s)


_POOLM = None


def pool_bytes(L: int, e: int, proj: str, qt: str) -> np.ndarray | None:
    """POOL384's GPTQ bytes of teacher expert e (pool stacked index = teacher id) if the pool's type matches"""
    global _POOLM
    if os.environ.get("S5_NO_POOL") == "1" or not (POOL / "thor.json").exists():
        return None
    if _POOLM is None:
        import json
        _POOLM = json.load(open(POOL / "thor.json"))
    a = _POOLM["alloc"][str(L)]
    if (a["w2"] if proj == "w2" else a["w13"]) != qt:
        return None
    n = f"layers.{L}.ffn.experts.{proj}.qweight"
    t = _POOLM["tensors"][n]
    key = ("pool", t["file"])
    if key not in _READERS:
        _READERS[key] = R.STReader(POOL / t["file"])
    return np.asarray(_READERS[key].get(n)[e])


# ----------------------------------------------------------------------------- one expert
def quant_part(L: int, e: int, proj: str, part: str, qt: str, rsl: slice, csl: slice, imp: dict,
               levels: dict | None = None, d2: bool = True) -> tuple[np.ndarray, str]:
    """-> (stored bytes of this part as U8 [rows, row_bytes] or [d2_bytes], source tag).
    d2=False returns the ggml blocks of the IQ formats (converter input) instead of D2 bytes."""
    o, i = SHAPE[proj]
    if qt == "MXFP4_SRC":
        raise ValueError("MXFP4_SRC is two tensors (weight, scale): use master_raw")
    if qt in KQ_BB and part == "":
        pb = pool_bytes(L, e, proj, qt)
        if pb is not None:
            return pb, "pool384"
    W = master_f32(L, e, proj)[rsl, csl]
    A = (imp["mid"][e] if proj == "w2" else imp["in"][e])[csl]
    if qt in KQ_BB:
        return gg().blocks(qt, W, A), "ggml_rtn"
    fmt = D2_FMT[qt]
    rows, cols = W.shape
    if fmt == "iq1_m":
        blocks = gg().blocks("IQ1_M", W, A)
        src = "ggml_iq1_m"
    else:
        lv = (levels or R.chosen_levels())[fmt]
        c = R.quantize_iq2(W, fmt, lv, R.load_grids(), nsig=NSIG[fmt], imat=A)
        blocks = R.to_ggml_blocks(c).reshape(rows, -1)
        src = f"py_{fmt}_nsig{NSIG[fmt]}"
    if not d2:
        return blocks, src
    return DC.ggml_to_d2(blocks[None], fmt, rows, cols, verify=True)[0], src


def dequant_part(buf: np.ndarray, qt: str, rows: int, cols: int, levels: dict | None = None) -> np.ndarray:
    """stored bytes of one part -> float32 [rows, cols] (K-quant: ggml blocks; D2: D2 bytes)"""
    from ops.lib import ggml_quants as G
    if qt in KQ_BB:
        return G.dequant(qt, np.asarray(buf).reshape(rows, -1)).reshape(rows, cols)
    fmt = D2_FMT[qt]
    lv = (levels or R.chosen_levels())[fmt]
    return R.dequant_codes(R.d2_unpack(np.ascontiguousarray(buf).reshape(-1), fmt, rows, cols), lv, R.load_grids()).astype(np.float32)


def fake_quant_expert(L: int, e: int, level: str, imp: dict, levels: dict | None = None) -> dict[str, np.ndarray]:
    """{proj: float32 [out, in]} the dequantized weights the CUDA build would serve for (L, e, level)."""
    out = {}
    for proj in PROJ:
        o, i = SHAPE[proj]
        if LEVELS[level_name(level)]["q13"] == "MXFP4_SRC":
            out[proj] = master_f32(L, e, proj)
            continue
        Wf = np.zeros((o, i), np.float32)
        for p, part, qt, rows, cols, rsl, csl in parts(level):
            if p != proj:
                continue
            b, _ = quant_part(L, e, p, part, qt, rsl, csl, imp, levels)
            Wf[rsl, csl] = dequant_part(b, qt, rows, cols, levels)
        out[proj] = Wf
    return out
