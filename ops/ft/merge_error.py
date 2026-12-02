"""Serve a LoRA unmerged (runtime low-rank add) or merge it and re-quantize? Measured on REAL weights.

Takes real dense projections from the A192 thor-v1 build (FP8 e4m3 with 32x32 E8M0 block scales --
the checkpoint's own format; a few MB each, read through the safetensors header, nothing else loaded)
and a synthetic rank-r delta dW = B.A at relative sizes rho = |dW|_F / |W|_F. For each:

  runtime   serve Q(W) + dW with the adapter in bf16 beside the quantized base
            -> the delta arrives intact (bf16 rounding only); the base error is today's error
  merge-FP8 re-quantize W + dW to the checkpoint's FP8 32x32 format (fresh pow2 block scales)
  merge-NV4 re-quantize W + dW to the NVFP4 overlay format (16-blocks, e4m3 scale, f32 global)

Reported per format, as fractions of |dW|:
  retained  = <Q(W+dW) - Q(W), dW> / |dW|^2    (how much of the update survives, 1 = all)
  noise     = |Q(W+dW) - Q(W) - retained*dW| / |dW|   (extra error the merge injects ON TOP of the
              base model's own quantization error, relative to the update it was meant to apply)
and the base format's own error |Q(W) - W| / |W| for scale. Frobenius norms = output error under
isotropic inputs; real activations are anisotropic, which this cannot see (stated in the doc).

    .venv/bin/python -m ops.ft.merge_error [--layer 0] [--r 16]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from ops.lib import ggml_quants as gq
from ops.lib import st_io

WORK = Path(os.environ.get("V41_WORK", Path.home() / "models/v41-work"))
BUILD = WORK / "thor/A192"
TENSORS = ["attn.wq_a", "attn.wkv", "ffn.shared_experts.w1", "ffn.shared_experts.w2"]   # <= 12 M params each: stays far below the 2 GiB rule


def fp8_block_dequant(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    R, C = w.shape
    br, bc = R // s.shape[0], C // s.shape[1]
    sc = gq.e8m0(s.view(np.uint8))
    return (gq.e4m3_decode(w.view(np.uint8)).reshape(s.shape[0], br, s.shape[1], bc) *
            sc[:, None, :, None]).reshape(R, C)


_E4M3_TAB = None


def _e4m3_round_signed(x: np.ndarray) -> np.ndarray:
    global _E4M3_TAB
    if _E4M3_TAB is None:
        _E4M3_TAB = gq.e4m3_decode(np.arange(0x7F, dtype=np.uint8))
    tab = _E4M3_TAB
    a = np.minimum(np.abs(x), tab[-1])
    hi = np.clip(np.searchsorted(tab, a), 1, tab.size - 1)
    lo = hi - 1
    v = np.where(np.abs(a - tab[lo]) <= np.abs(tab[hi] - a), tab[lo], tab[hi])
    return np.sign(x) * v


def fp8_block_quant(W: np.ndarray, br: int = 32, bc: int = 32) -> np.ndarray:
    """RTN to e4m3 with a power-of-two (E8M0) scale per br x bc block, as the checkpoint's format;
    returns the dequantized matrix."""
    R, C = W.shape
    Wb = W.reshape(R // br, br, C // bc, bc)
    amax = np.abs(Wb).max((1, 3), keepdims=True)
    sc = np.exp2(np.ceil(np.log2(np.maximum(amax, 1e-30) / 448.0)))
    return (_e4m3_round_signed(Wb / sc) * sc).reshape(R, C).astype(np.float32)


def nvfp4_roundtrip(W: np.ndarray) -> np.ndarray:
    q = gq.nvfp4_quantize(W)
    return gq.nvfp4_dequant(q["weight"], q["weight_scale"], float(q["weight_scale_2"]))


def bf16_round(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.view(np.float32)


def study(W: np.ndarray, r: int, rhos, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    R, C = W.shape
    nW = np.linalg.norm(W)
    base = {"fp8": fp8_block_quant(W), "nvfp4": nvfp4_roundtrip(W)}
    out = {"shape": [R, C], "base_rel_err": {k: float(np.linalg.norm(v - W) / nW) for k, v in base.items()}}
    # the build's own FP8 is the reference W; fp8_block_quant(W) must reproduce it (sanity of the format model)
    out["fp8_requant_identity_rel"] = float(np.linalg.norm(base["fp8"] - W) / nW)
    rows = []
    for rho in rhos:
        A = rng.standard_normal((r, C)).astype(np.float32)
        B = rng.standard_normal((R, r)).astype(np.float32)
        dW = B @ A
        dW *= rho * nW / np.linalg.norm(dW)
        n2 = float((dW * dW).sum())
        rec = {"rho": rho}
        rt = bf16_round(dW)
        rec["runtime"] = {"retained": float((rt * dW).sum() / n2), "noise": float(np.linalg.norm(rt - dW) / np.sqrt(n2))}
        for k, q in (("fp8", fp8_block_quant), ("nvfp4", nvfp4_roundtrip)):
            d = q(W + dW) - base[k]
            ret = float((d * dW).sum() / n2)
            rec[f"merge_{k}"] = {"retained": ret, "noise": float(np.linalg.norm(d - ret * dW) / np.sqrt(n2))}
        rows.append(rec)
    out["rows"] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    rd = st_io.Reader(BUILD / f"layer-{a.layer:02d}.safetensors")
    res = {"layer": a.layer, "r": a.r, "tensors": {}}
    for t in TENSORS:
        n = f"layers.{a.layer}.{t}"
        W = fp8_block_dequant(np.asarray(rd.get(n + ".weight")), np.asarray(rd.get(n + ".scale")))
        res["tensors"][t] = study(W, a.r, [0.001, 0.003, 0.01, 0.03, 0.1])
    txt = json.dumps(res, indent=1)
    if a.out:
        a.out.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
