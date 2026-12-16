#!/usr/bin/env python3
"""thor2gguf: streaming thor-v1 (KU312 + NVFP4 GPTQ overlay) -> GGUF writer for the deepseek41 fork.

STATUS (2026-12-06, late): `plan` run (headers only). Producers written and 1-layer dryrun-checked:
passthrough, D2_IQ1_M, MXFP4, Q3_K (byte-exact + decodes to its teacher, L1), NVFP4, engram F8->BF16
(bit-exact vs an independent decode, L1), D2 IQ2 requant (ggml IQ2 at ggml levels with the S5 importance;
error measured by `requant1`, L0/L2). Full KV set DONE 2026-12-06 tick 167 (`kvtest` PASS: donor KVs from
ops/gguf/kv_donor.py copied verbatim + REAP overrides). Still TODO: global-tensor checks, requant over all 40 IQ2
slots, fork build + pooled-vs-unpooled exactness (GPU lane, rule registered first).

Why this exists: docs/gguf/FP9_MAPPING_CHECK.md. No converter in the fork reads thor-v1, and
convert_v41_reap.py (HF MXFP4 master -> GGUF) would requantise the experts and drop GPTQ.

Inputs
  $W = ~/models/v41-work/thor/KU312          thor.json (pools, alloc, tensors, keepset_sha256),
                                             layer-NN.safetensors, globals.safetensors, d2-tables
  $O = ~/models/v41-work/thor/overlay_nvfp4_gptq   LNN.safetensors: <m>.weight U8 E2M1,
                                             <m>.weight_scale F8_E4M3 /16, <m>.weight_scale_2 F32[1]

What is written (text GGUF; vision -> mmproj, MTP and Engram embed tables are NOT written)
  * token_embd / output / output_norm             BF16 passthrough (globals)
  * per layer, dense:
      attn_q_a, attn_q_b, attn_kv, attn_output_a, attn_output_b, indexer.attn_q_b,
      ffn_{gate,up,down}_shexp                     NVFP4 (overlay, bit-exact repack as conversion/base.py
                                                   _nvfp4_pack: E4M3 scale bits & 0x7F, nibble re-interleave)
      <each of the above>.scale                    F32 [1] = weight_scale_2   (fork patch A, branch
                                                   v41-nvfp4-scale, applies it via build_lora_mm w_s)
      attn_norm, ffn_norm, attn_q_a_norm, attn_kv_a_norm, compressor/indexer BF16, hc_* F32,
      attn_sinks F32                               passthrough
      engram_wkv                                   F8_E4M3 [32x32 E8M0 blocks] -> BF16 (exact)    
      engram_q / engram_k                          BF16 passthrough (engram_embd lives in row files)
  * per layer, router: ffn_gate_inp BF16 [312, 5120], exp_probs_b F32 [312], exp_probs_b_vl F32 [312]
      row r of the output = source row e with slot_of[e] == r (slot_of is a permutation 384 -> 0..311
      on kept experts, -1 on pruned). So router column s IS slot s of the pools below.
  * per layer, routed experts, ONE TENSOR SET PER POOL (see "Per-pool expert naming").

Per-pool expert naming (contract for fork patch B, per-pool experts in deepseek41 build_moe_ffn)
  thor.json pools[L].pools is an ordered list of contiguous slot ranges [lo, hi) covering 0..311,
  each with one qtype (q13 == q2 in every U312 pool). Pool p of layer L is written as

      blk.L.ffn_gate_exps.pool{p}.weight   ne = [n_embd=5120, n_ff_exp=2304, hi-lo]   (source w1)
      blk.L.ffn_up_exps.pool{p}.weight     ne = [5120, 2304, hi-lo]                    (source w3)
      blk.L.ffn_down_exps.pool{p}.weight   ne = [2304, 5120, hi-lo]                    (source w2)

  i.e. tn(LLM_TENSOR_FFN_{GATE,UP,DOWN}_EXPS, "pool<p>.weight", il) in the fork, no new enum needed.
  Expert index j inside pool p is global slot lo+j. Pool boundaries are written as KV
      deepseek41.expert_pool_bounds.L   UINT32 array [lo_0=0, hi_0, hi_1, ..., hi_last=312]
  plus deepseek41.expert_pool_count (UINT32 array, n_layer entries) for a quick loader check.
  The plain blk.L.ffn_*_exps.weight tensors are NOT written; patch B must load pool tensors when
  expert_pool_bounds.L is present and route: for each pool, ids' = ids - lo, mask weights of ids
  outside [lo, hi), mul_mat_id per pool, sum (or compact ids per pool). Types per pool:
      D2_IQ1_M   -> IQ1_M  (exact: d2_ref.d2_unpack -> to_ggml_blocks, the converter's own gate)
      MXFP4_SRC  -> MXFP4  (exact: E2M1 + E8M0/32, nibble re-interleave as repack_mxfp4_blocks)
      Q3_K       -> Q3_K   (exact: bytes are already ggml Q3_K blocks)
      D2_IQ2_XXS -> IQ2_XXS, D2_IQ2_XS -> IQ2_XS   NOT exact: D2 levels {8,24,44}/{10,32,60} differ from
                    ggml's {8,25,43}; requantised from the dequantised D2 values (option L2 in the FP-9
                    doc, 40 slots, 0.35 GiB). Byte size is unchanged so `plan` is exact either way.

Streaming (no temp file, no 2x disk)
  GGUFWriter is used only for header/KV/tensor-info: every tensor is declared with add_tensor_info
  (name, shape, raw ggml dtype, nbytes) computed from headers, then write_header_to_file,
  write_kv_data_to_file, write_ti_data_to_file. Data is then appended in the same order straight to
  writer.fout[0] in chunks (per expert slice for pools), with the 32-byte alignment padding the
  tensor-info offsets assumed; byte counts are asserted per tensor. Peak RAM ~ one layer's dense
  overlay + one expert slice (< 1 GB); run under `systemd-run --user --scope -p MemoryMax=...`.

Usage
  python -I ops/gguf/thor2gguf.py plan  [--work W] [--overlay O] [--json OUT]
  python -I ops/gguf/thor2gguf.py write --out FILE.gguf [--layers 0] ...    (skeleton, see TODOs)
"""
from __future__ import annotations

import argparse
import os
import json
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

HOME = Path.home()
REPO = HOME / "deepseek-v4.1-flash-reap-thor"
FORK = REPO / "llamacpp" / "fork-pub"
D2_DIR = REPO / "cuda" / "tools" / "d2"
# 1214 SHIP: T2G_WORK / T2G_OVERLAY / T2G_DONOR select another build (defaults = the 1017 KU312 + GPTQ overlay + donor)
DEF_W = Path(os.environ.get("T2G_WORK", str(HOME / "models/v41-work/thor/KU312")))
DEF_O = Path(os.environ.get("T2G_OVERLAY", str(HOME / "models/v41-work/thor/overlay_nvfp4_gptq")))
EXPECT_GIB = 97.6          # FP9_MAPPING_CHECK.md "text GGUF total"
EXPECT_TOL = 0.01          # 1% (the doc's 97.6 is itself rounded / partly estimated)
ALIGN = 32                 # GGUF default data alignment
N_LAYER = 40
N_SLOTS = 312

# ggml (block elements, block bytes); cross-checked against gguf-py GGML_QUANT_SIZES when importable
QSIZE = {"F32": (1, 4), "BF16": (1, 2), "F16": (1, 2), "Q3_K": (256, 110), "IQ1_M": (256, 56),
         "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "MXFP4": (32, 17), "NVFP4": (64, 36)}
POOL_TYPE = {"D2_IQ1_M": "IQ1_M", "MXFP4_SRC": "MXFP4", "Q3_K": "Q3_K",
             "D2_IQ2_XXS": "IQ2_XXS", "D2_IQ2_XS": "IQ2_XS"}
POOL_EXACT = {"D2_IQ1_M": True, "MXFP4_SRC": True, "Q3_K": True, "D2_IQ2_XXS": False, "D2_IQ2_XS": False}
ST_ELSIZE = {"F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E8M0": 1, "U8": 1, "I32": 4}

# thor-v1 per-layer source name (after "layers.L.") -> GGUF name (after "blk.L.")
OVERLAY_MAP = {  # NVFP4 from the overlay (+ .scale F32[1])
    "attn.wq_a": "attn_q_a", "attn.wq_b": "attn_q_b", "attn.wkv": "attn_kv",
    "attn.wo_a": "attn_output_a", "attn.wo_b": "attn_output_b", "attn.indexer.wq_b": "indexer.attn_q_b",
    "ffn.shared_experts.w1": "ffn_gate_shexp", "ffn.shared_experts.w3": "ffn_up_shexp",
    "ffn.shared_experts.w2": "ffn_down_shexp",
}
PASS_MAP = {  # kept as stored (BF16 / F32)
    "attn_norm.weight": "attn_norm.weight", "ffn_norm.weight": "ffn_norm.weight",
    "attn.q_norm.weight": "attn_q_a_norm.weight", "attn.kv_norm.weight": "attn_kv_a_norm.weight",
    "attn.attn_sink": "attn_sinks.weight",
    "hc_attn_fn": "hc_attn_fn.weight", "hc_attn_base": "hc_attn_base.weight", "hc_attn_scale": "hc_attn_scale.weight",
    "hc_ffn_fn": "hc_ffn_fn.weight", "hc_ffn_base": "hc_ffn_base.weight", "hc_ffn_scale": "hc_ffn_scale.weight",
    "attn.compressor.wkv.weight": "attn_compressor_kv.weight",
    "attn.compressor.wgate.weight": "attn_compressor_gate.weight",
    "attn.compressor.norm.weight": "attn_compressor_norm.weight",
    "attn.indexer.weights_proj.weight": "indexer.proj.weight",
    "attn.indexer.wk.weight": "indexer.attn_k.weight",
    "attn.indexer.k_norm.weight": "indexer.k_norm.weight",
    "engram.q_weight": "engram_q.weight", "engram.k_weight": "engram_k.weight",
}
F8_TO_BF16 = {"engram.wkv": "engram_wkv.weight"}          # F8_E4M3 + E8M0 block scale -> BF16
ROUTER = {"ffn.gate.weight": "ffn_gate_inp.weight", "ffn.gate.bias": "exp_probs_b.bias",
          "ffn.gate.bias_vl": "exp_probs_b_vl.bias"}
# consumed (not written as tensors): slot_of (gather), F8 dense + their E8M0 scales (replaced by overlay)
CONSUMED_SUFFIX = ("ffn.gate.slot_of",)
GLOBALS = {"embed.weight": "token_embd.weight", "head.weight": "output.weight", "norm.weight": "output_norm.weight"}
GLOBALS_SKIP = ("image_start", "image_end", "image_newline")   # vision special embeds -> mmproj (TODO check)
PROJ = (("w1", "ffn_gate_exps"), ("w3", "ffn_up_exps"), ("w2", "ffn_down_exps"))


def st_header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def nbytes(gtype: str, ne: list[int]) -> int:
    blk, bb = QSIZE[gtype]
    n = 1
    for d in ne:
        n *= d
    assert ne[0] % blk == 0, (gtype, ne)
    return n // blk * bb


@dataclass
class T:
    name: str
    gtype: str
    ne: list[int]              # ggml order (innermost first)
    src: str                   # producer kind
    args: dict = field(default_factory=dict)

    @property
    def nbytes(self) -> int:
        return nbytes(self.gtype, self.ne)


def _pass_t(name: str, dt: str, sh: list, file: str, key: str) -> "T":
    """passthrough tensor; 1-D BF16 (norm gains, biases) is widened to F32 exactly: ggml's CPU binary ops (mul/add)
    have no f32 x bf16 kernel (pooltest 2026-12-07 abort), and the upstream converters write 1-D tensors as F32"""
    if dt == "BF16" and len(sh) == 1:
        return T(name, "F32", sh[::-1], "pass", {"file": file, "t": key, "to_f32": True})
    return T(name, dt, sh[::-1], "pass", {"file": file, "t": key})


def _pass_bytes(t: "T", W: Path):
    import numpy as np
    b = read_st(W / t.args["file"], t.args["t"])
    if t.args.get("to_f32"):
        return (np.frombuffer(b.tobytes(), np.uint16).astype(np.uint32) << 16).view(np.float32).view(np.uint8)
    return b


def build_plan(W: Path, O: Path) -> tuple[list[T], dict, list[str]]:
    meta = json.loads((W / "thor.json").read_text())
    assert meta["format"] == "thor-v1", meta["format"]
    assert meta["n_routed_experts"] == N_SLOTS
    tens = meta["tensors"]
    issues: list[str] = []
    hdr_cache: dict[str, dict] = {}

    def hdr(fname: str) -> dict:
        if fname not in hdr_cache:
            hdr_cache[fname] = st_header(W / fname)
        return hdr_cache[fname]

    def src_shape(name: str) -> tuple[str, list[int]]:
        info = tens[name]
        h = hdr(info["file"])[name]
        assert h["shape"] == info["stored_shape"] and h["dtype"] == info["dtype"], name
        return info["dtype"], info["shape"]

    plan: list[T] = []
    for k, g in GLOBALS.items():
        dt, sh = src_shape(k)
        plan.append(_pass_t(g, dt, sh, tens[k]["file"], k))
    for k in tens:
        if not k.startswith("layers.") and tens[k]["file"] == "globals.safetensors" \
                and k not in GLOBALS and not k.startswith(GLOBALS_SKIP):
            issues.append(f"globals tensor not mapped: {k}")

    for L in range(N_LAYER):
        pre = f"layers.{L}."
        lt = {k[len(pre):]: k for k in tens if k.startswith(pre)}
        oh = st_header(O / f"L{L:02d}.safetensors")
        used: set[str] = set()
        # dense NVFP4 from the overlay
        for m, g in OVERLAY_MAP.items():
            if f"{m}.weight" not in oh:
                if f"{m}.weight" in lt:
                    issues.append(f"L{L} {m}: in KU312 but not in overlay (would need F8->BF16)")
                continue
            w, s, s2 = oh[f"{m}.weight"], oh[f"{m}.weight_scale"], oh[f"{m}.weight_scale_2"]
            rows, half = w["shape"]
            assert w["dtype"] == "U8" and s["dtype"] == "F8_E4M3" and s["shape"] == [rows, half * 2 // 16]
            assert s2["dtype"] == "F32" and s2["shape"] == [1]
            if f"{m}.weight" in lt:   # shape agrees with the KU312 F8 tensor it replaces
                assert tens[lt[f"{m}.weight"]]["shape"] == [rows, half * 2], (L, m)
            plan.append(T(f"blk.{L}.{g}.weight", "NVFP4", [half * 2, rows], "nvfp4", {"L": L, "m": m}))
            plan.append(T(f"blk.{L}.{g}.scale", "F32", [1], "nvfp4_s2", {"L": L, "m": m}))
            used |= {f"{m}.weight", f"{m}.scale"}
        for k, g in PASS_MAP.items():
            if k in lt:
                dt, sh = src_shape(lt[k])
                assert dt in ("BF16", "F32"), (k, dt)
                plan.append(_pass_t(f"blk.{L}.{g}", dt, sh, tens[lt[k]]["file"], lt[k]))
                used.add(k)
        for m, g in F8_TO_BF16.items():
            if f"{m}.weight" in lt:
                dt, sh = src_shape(lt[f"{m}.weight"])
                assert dt == "F8_E4M3"
                plan.append(T(f"blk.{L}.{g}", "BF16", sh[::-1], "f8_bf16", {"t": lt[f"{m}.weight"]}))
                used |= {f"{m}.weight", f"{m}.scale"}
        # router, gathered to slot order
        for k, g in ROUTER.items():
            dt, sh = src_shape(lt[k])
            assert sh[0] == 384, (k, sh)
            plan.append(T(f"blk.{L}.{g}", dt, ([sh[1]] if len(sh) == 2 else []) + [N_SLOTS], "router",
                          {"t": lt[k], "slot_of": lt["ffn.gate.slot_of"]}))
            used.add(k)
        used.add("ffn.gate.slot_of")
        # routed experts, one tensor set per pool
        pools = meta["pools"][str(L)]
        assert pools["n_slots"] == N_SLOTS
        cover = 0
        for p, pool in enumerate(pools["pools"]):
            assert pool["lo"] == cover and pool["q13"] == pool["q2"], (L, p)
            n = pool["hi"] - pool["lo"]
            cover = pool["hi"]
            q = pool["q13"]
            gt = POOL_TYPE[q]
            for wsrc, g in PROJ:
                s = pool["src"][wsrc]
                assert s["first"] == 0, (L, p, wsrc)
                info = tens[s["t"]]
                assert info["qtype"] == q and info["shape"][0] == n, (L, p, wsrc, info)
                _, out, inn = info["shape"]
                hdr(info["file"])  # header presence/agreement
                assert hdr(info["file"])[s["t"]]["shape"] == info["stored_shape"]
                plan.append(T(f"blk.{L}.{g}.pool{p}.weight", gt, [inn, out, n], "pool",
                              {"L": L, "p": p, "q": q, "w": wsrc, "t": s["t"],
                               "ts": pool["src"].get(wsrc + "s", {}).get("t"), "exact": POOL_EXACT[q]}))
                used.add(s["t"][len(pre):])
                if wsrc + "s" in pool["src"]:
                    used.add(pool["src"][wsrc + "s"]["t"][len(pre):])
        assert cover == N_SLOTS, (L, cover)
        # everything else in the layer must be an F8 dense tensor the overlay replaced, or reported
        for k in lt:
            if k in used:
                continue
            base = k.rsplit(".", 1)[0]
            if base in OVERLAY_MAP and f"{base}.weight" in oh:
                continue
            issues.append(f"L{L} unmapped source tensor: {k} {tens[lt[k]]['dtype']} {tens[lt[k]]['shape']}")
    names = [t.name for t in plan]
    assert len(names) == len(set(names)), "duplicate GGUF tensor names"
    return plan, meta, issues


def cross_check_gguf_py(issues: list[str]) -> None:
    sys.path.insert(0, str(FORK / "gguf-py"))
    try:
        import gguf  # type: ignore
    except Exception as e:  # noqa: BLE001
        issues.append(f"gguf-py not importable for size cross-check: {e}")
        return
    for k, v in QSIZE.items():
        if tuple(gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[k]]) != v:
            issues.append(f"QSIZE[{k}]={v} != gguf-py {gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[k]]}")


def cmd_plan(a) -> int:
    plan, meta, issues = build_plan(Path(a.work), Path(a.overlay))
    cross_check_gguf_py(issues)
    GiB = 1 << 30
    by_src: dict[str, int] = {}
    by_type: dict[str, int] = {}
    padded = 0
    for t in plan:
        if a.verbose:
            print(f"{t.name:48s} {t.gtype:8s} {str(t.ne):26s} {t.nbytes:>14,d}")
        by_src[t.src] = by_src.get(t.src, 0) + t.nbytes
        by_type[t.gtype] = by_type.get(t.gtype, 0) + t.nbytes
        padded += -(-t.nbytes // ALIGN) * ALIGN
    total = sum(t.nbytes for t in plan)
    pool_bytes = by_src.get("pool", 0)
    inexact = sum(t.nbytes for t in plan if t.src == "pool" and not t.args["exact"])
    print(f"tensors: {len(plan)}")
    for k, v in sorted(by_src.items(), key=lambda x: -x[1]):
        print(f"  by producer {k:9s} {v / GiB:9.3f} GiB  {v:>16,d} B")
    for k, v in sorted(by_type.items(), key=lambda x: -x[1]):
        print(f"  by type     {k:9s} {v / GiB:9.3f} GiB")
    print(f"routed experts: {pool_bytes:,d} B vs thor.json expert_bytes {meta['expert_bytes']:,d} "
          f"({'EQUAL' if pool_bytes == meta['expert_bytes'] else 'DIFF ' + str(pool_bytes - meta['expert_bytes'])})")
    print(f"inexact (D2 IQ2 requant) pools: {inexact / GiB:.3f} GiB")
    print(f"tensor data total: {total / GiB:.3f} GiB ({total:,d} B); with {ALIGN}-B padding {padded / GiB:.3f} GiB "
          f"(+ header/KV, a few MB incl. tokenizer)")
    ok = abs(total / GiB - EXPECT_GIB) <= EXPECT_TOL * EXPECT_GIB
    print(f"check vs ~{EXPECT_GIB} GiB (+-{EXPECT_TOL:.0%}): {'PASS' if ok else 'FAIL'}")
    for i in issues:
        print("ISSUE:", i)
    if a.json:
        Path(a.json).write_text(json.dumps({"total": total, "padded": padded, "by_src": by_src, "by_type": by_type,
                                            "issues": issues,
                                            "tensors": [[t.name, t.gtype, t.ne, t.nbytes] for t in plan]}, indent=0))
    return 0 if ok else 1


# ------------------------------------------------------------------------------- write (skeleton)

GGML_IQ2_LEVELS = (8.0, 25.0, 43.0)   # ggml iq2xxs/iq2xs grid magnitudes (0x08, 0x19, 0x2b)


def _d2():
    if str(D2_DIR) not in sys.path:
        sys.path.insert(0, str(D2_DIR))
    import d2_ref  # type: ignore
    return d2_ref


def nvfp4_pack(weight, scale):
    """numpy port of the fork's conversion/base.py ModelBase._nvfp4_pack (bit moves only):
    ModelOpt U8 [rows, cols/2] (low nibble = even element) + E4M3 [rows, cols/16] -> block_nvfp4 rows
    {d[4] UE4M3 = scale bits & 0x7F, qs[32] with byte j = elem j | elem j+8 << 4 per 16-group}.
    Kept in numpy so the writer needs no torch; `dryrun` cross-checks it against the fork function
    when torch + conversion/ import."""
    import numpy as np
    rows = weight.shape[0]
    nb = scale.shape[1]
    sb = np.asarray(scale).view(np.uint8).reshape(rows, nb)
    assert not (sb & 0x80).any() and not ((sb & 0x7F) == 0x7F).any(), "negative or NaN E4M3 block scale"
    w = np.asarray(weight).view(np.uint8).reshape(rows, nb, 8)
    vals = np.stack([w & 0x0F, w >> 4], axis=-1).reshape(rows, nb, 16)
    qs = (vals[:, :, :8] | (vals[:, :, 8:] << 4)).astype(np.uint8)
    ns = nb // 4
    raw = np.concatenate([(sb & 0x7F).reshape(rows, ns, 4), qs.reshape(rows, ns, 32)], axis=-1)
    return np.ascontiguousarray(raw.reshape(rows, ns * 36))


def mxfp4_pack(packed, scale):
    """numpy port of conversion/base.py repack_mxfp4_blocks: U8 [rows, cols/2] + E8M0 [rows, cols/32]
    -> block_mxfp4 rows {e8m0, qs[16] byte j = elem j | elem j+16 << 4}. Lossless."""
    import numpy as np
    p = np.asarray(packed).view(np.uint8)
    rows, pc = p.shape
    nb = pc * 2 // 32
    s = np.asarray(scale).view(np.uint8).reshape(rows, nb)
    src = p.reshape(rows, nb, 16)
    vals = np.stack((src & 0x0F, src >> 4), axis=-1).reshape(rows, nb, 32)
    qs = (vals[:, :, :16] | (vals[:, :, 16:] << 4)).astype(np.uint8)
    return np.ascontiguousarray(np.concatenate([s[..., None], qs], axis=-1).reshape(rows, nb * 17))


def d2_iq2_requant(buf, fmt: str, out: int, inn: int, d2_levels, imat=None, nsig: int = 5):
    """D2_IQ2_{XXS,XS} stored bytes of one expert part -> (ggml IQ2 blocks, rel. Frobenius error vs the D2
    dequant). D2 levels differ from ggml's {8,25,43}, so this is a requantisation of the dequantised D2
    values with d2_ref.quantize_iq2 at ggml's levels (gguf-py has no IQ2 quantizer; ggml's C one needs an
    imatrix). imat: per-input-column importance [inn]; `produce` passes the S5 importance of the slot's teacher
    expert (s5_importance). Measured 2026-12-06 (requant1, L0 + L2, 9 parts): this py+imat arm at nsig 5 has the
    lowest error of the three tried (rel vs D2 dequant 0.032-0.063; ggml's own C quantizer with the same imatrix
    0.068-0.089) and adds ~0.4-1.3 points to the D2 parts' 0.30-0.36 error vs the teacher master."""
    import numpy as np
    R = _d2()
    grids = R.load_grids()
    ref = R.dequant_codes(R.d2_unpack(np.ascontiguousarray(buf).reshape(-1), fmt, out, inn), d2_levels, grids)
    c = R.quantize_iq2(ref.astype(np.float32), fmt, GGML_IQ2_LEVELS, grids, nsig=nsig, imat=imat)
    blk = R.to_ggml_blocks(c)
    got = R.dequant_codes(R.from_ggml_blocks(blk.reshape(-1), fmt, out, inn), GGML_IQ2_LEVELS, grids)
    err = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))
    return blk, err


_IMP: dict = {}   # per-layer S5 importance cache for the IQ2 requant


def produce(t: T, W: Path, O: Path, meta: dict, max_experts: int | None = None):
    """yield bytes-like chunks for tensor t; total must equal t.nbytes (max_experts: dryrun truncation)"""
    import numpy as np
    tens = meta["tensors"]
    if t.src == "pass":
        yield _pass_bytes(t, W)
    elif t.src == "router":
        src = tens[t.args["t"]]
        so = tens[t.args["slot_of"]]
        assert so["dtype"] in ("I32", "I64"), so["dtype"]
        slot_of = read_st(W / so["file"], t.args["slot_of"]).view(np.int32 if so["dtype"] == "I32" else np.int64)
        assert slot_of.shape == (384,)
        kept = np.nonzero(slot_of >= 0)[0]
        assert len(kept) == N_SLOTS and sorted(slot_of[kept].tolist()) == list(range(N_SLOTS)), "slot_of not a perm"
        raw = read_st(W / src["file"], t.args["t"]).reshape(384, -1)          # bytes per source row
        out = np.empty((N_SLOTS, raw.shape[1]), np.uint8)
        out[slot_of[kept]] = raw[kept]
        yield out
    elif t.src == "pool":
        info = tens[t.args["t"]]
        n, out, inn = info["shape"]
        n_w = t.ne[2]
        q = t.args["q"]
        for j in range(n_w):   # one expert slice at a time
            buf = read_st_rows(W / info["file"], t.args["t"], j, 1).reshape(-1)
            if q == "D2_IQ1_M":
                R = _d2()
                assert buf.nbytes == R.d2_bytes("iq1_m", out, inn)
                blk = R.to_ggml_blocks(R.d2_unpack(buf, "iq1_m", out, inn))
            elif q == "Q3_K":
                blk = buf                                                     # already ggml Q3_K bytes
            elif q == "MXFP4_SRC":
                sinf = tens[t.args["ts"]]
                sc = read_st_rows(W / sinf["file"], t.args["ts"], j, 1)
                blk = mxfp4_pack(buf.reshape(out, inn // 2), sc.reshape(out, inn // 32))
            elif q in ("D2_IQ2_XXS", "D2_IQ2_XS"):
                fmt = q[3:].lower()
                L = int(t.name.split(".")[1])
                if _IMP.get("L") != L:
                    _IMP.clear()
                    _IMP.update(L=L, imp=s5_importance(L))
                pool = next(p for p in meta["pools"][str(L)]["pools"] if p["src"][t.args["w"]]["t"] == t.args["t"])
                imp = _IMP["imp"]["mid" if t.args["w"] == "w2" else "in"][pool["teacher"][j]].astype(np.float32)
                blk, err = d2_iq2_requant(buf, fmt, out, inn, meta["d2"]["levels"][fmt], imat=imp)
                print(f"  requant {t.name} expert {j}: rel err {err:.4f}", file=sys.stderr)
            else:
                raise ValueError(q)
            assert blk.nbytes == t.nbytes // n_w, (t.name, blk.nbytes, t.nbytes // n_w)
            yield np.ascontiguousarray(blk)
    elif t.src == "nvfp4":
        L, m = t.args["L"], t.args["m"]
        f = O / f"L{L:02d}.safetensors"
        w = read_st(f, f"{m}.weight")
        sc = read_st(f, f"{m}.weight_scale")
        rows = t.ne[1]
        yield nvfp4_pack(w.reshape(rows, -1), sc.reshape(rows, -1))
    elif t.src == "nvfp4_s2":
        L, m = t.args["L"], t.args["m"]
        s2 = read_st(O / f"L{L:02d}.safetensors", f"{m}.weight_scale_2").view(np.float32)
        assert s2.shape == (1,) and np.isfinite(s2).all() and (s2 > 0).all(), s2
        yield s2
    elif t.src == "f8_bf16":
        # F8_E4M3 * E8M0 block scale -> BF16. Exact: a 3-bit-mantissa value times 2^k fits bf16's 7 bits
        # (checked: the f32 product's low 16 bits must be zero).
        R = _d2()
        name = t.args["t"]
        sname = name[: -len(".weight")] + ".scale"
        info, sinf = tens[name], tens[sname]
        assert sinf["dtype"] == "F8_E8M0", sinf["dtype"]
        rows, cols = info["shape"]
        sr, sc_ = sinf["shape"]
        br, bc = rows // sr, cols // sc_
        e4 = R.e4m3_decode_table().astype(np.float32)
        step = br * max(1, (64 << 20) // (cols * 4 * br))                     # ~64 MB f32 per chunk
        for r0 in range(0, rows, step):
            nr = min(step, rows - r0)
            v = e4[read_st_rows(W / info["file"], name, r0, nr).reshape(nr, cols)]
            sb = read_st_rows(W / sinf["file"], sname, r0 // br, -(-nr // br)).reshape(-1, sc_)
            mul = np.ldexp(np.float32(1), sb.astype(np.int32) - 127).astype(np.float32)
            v *= np.repeat(np.repeat(mul, br, 0)[:nr], bc, 1)
            u = v.view(np.uint32)
            assert not (u & 0xFFFF).any(), "F8*E8M0 not exact in bf16"
            yield (u >> 16).astype(np.uint16)
    else:
        raise ValueError(t.src)


def read_st(path: Path, name: str):
    import numpy as np
    return read_st_rows(path, name, 0, None) if name else np.empty(0, np.uint8)


def read_st_rows(path: Path, name: str, r0: int, nr: int | None):
    """raw bytes of rows [r0, r0+nr) of the leading dim, via pread (no mmap of the whole file)"""
    import numpy as np
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))[name]
        b0, b1 = h["data_offsets"]
        row = (b1 - b0) // h["shape"][0]
        if nr is None:
            nr = h["shape"][0] - r0
        f.seek(8 + n + b0 + r0 * row)
        return np.frombuffer(f.read(nr * row), dtype=np.uint8)


# KV set: everything the fork's DeepseekV41Model writes (hparams + tokenizer + release chat template), made by
# ops/gguf/kv_donor.py (vocab-only run of the fork converter on the base config). Copied verbatim except the keys
# below, which write_gguf sets itself. Engram rows need no KV (LLAMA_ENGRAM_ROWFILE_DIR at load); MTP is not written,
# and the donor carries no nextn key (block_count 40), so no nextn override is needed.
DONOR = Path(os.environ.get("T2G_DONOR", str(HOME / "models/v41-work/gguf/kv_donor.gguf")))
DONOR_SKIP = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture",
              "general.file_type", "deepseek41.expert_count"}
SOURCE_REVISION = os.environ.get("V41_REV", "1bae0e1088993b9b82de08f59de5be5a34e42170")   # fallback only: thor.json wins


def copy_donor_kv(w, gguf, path: Path) -> int:
    r = gguf.GGUFReader(str(path))
    arch = r.fields["general.architecture"].contents()
    assert arch == "deepseek41", arch
    assert int(r.fields["deepseek41.block_count"].contents()) == N_LAYER
    assert "tokenizer.chat_template" in r.fields and "deepseek41.nextn_predict_layers" not in r.fields
    n = 0
    for k, f in r.fields.items():
        if k in DONOR_SKIP:
            continue
        vt = f.types[0]
        if vt == gguf.GGUFValueType.ARRAY:
            w.add_key_value(k, f.contents(), vt, sub_type=f.types[-1])
        else:
            w.add_key_value(k, f.contents(), vt)
        n += 1
    return n


def slot_keep(W: Path, meta: dict, L: int) -> list[int]:
    """source expert id of each output slot s = 0..311 (inverse of the layer's slot_of): GGUF expert s IS source
    expert keep[s], so reap.keep_ids is written in SLOT order (not ascending; the fork reads it as metadata only)"""
    import numpy as np
    name = f"layers.{L}.ffn.gate.slot_of"
    so = meta["tensors"][name]
    slot_of = read_st(W / so["file"], name).view(np.int32 if so["dtype"] == "I32" else np.int64)
    kept = np.nonzero(slot_of >= 0)[0]
    assert slot_of.shape == (384,) and len(kept) == N_SLOTS
    keep = np.empty(N_SLOTS, np.int64)
    keep[slot_of[kept]] = kept
    assert sorted(keep.tolist()) == kept.tolist()
    return keep.tolist()


def write_reap_kv(w, W: Path, meta: dict) -> None:
    """deepseek41.reap.* as llamacpp/convert_v41_reap.write_reap_kv (no routed_gain: U312 is unhealed), keep_ids in
    slot order and cross-checked against the build's keepset.json (same set per layer, same sha256 as thor.json)"""
    ks = json.load(open(W / "keepset.json"))
    assert ks["sha256"] == meta["keepset_sha256"], (ks["sha256"], meta["keepset_sha256"])
    assert meta.get("heal", {}).get("gains") in ({}, None), "healed build: write reap.routed_gain"
    flat = []
    for L in range(N_LAYER):
        k = slot_keep(W, meta, L)
        assert sorted(k) == sorted(int(i) for i in ks["keep"][str(L)]), f"L{L}: slot_of set != keepset.json"
        flat += k
    w.add_string("deepseek41.reap.keep_set_sha256", ks["sha256"])
    w.add_uint32("deepseek41.reap.source_expert_count", 384)
    w.add_array("deepseek41.reap.keep_ids", flat)
    w.add_string("deepseek41.reap.source_revision", meta.get("source_revision") or SOURCE_REVISION)
    w.add_string("deepseek41.reap.keep_ids_order", "slot")


def write_gguf(out: str, plan: list[T], meta: dict, W: Path, O: Path, layers: list[int],
               max_experts: int | None = None, full_kv: bool = True) -> list[T]:
    sys.path.insert(0, str(FORK / "gguf-py"))
    import gguf  # type: ignore
    import numpy as np
    w = gguf.GGUFWriter(out, "deepseek41", use_temp_file=False)
    assert w.data_alignment == ALIGN
    if full_kv:
        copy_donor_kv(w, gguf, DONOR)
        write_reap_kv(w, W, meta)
        w.add_uint32("general.file_type", int(gguf.LlamaFileType.GUESSED))   # mixed per-tensor types
    w.add_uint32("deepseek41.expert_count", N_SLOTS)
    for L in layers:
        pools = meta["pools"][str(L)]["pools"]
        w.add_array(f"deepseek41.expert_pool_bounds.{L}", [0] + [p["hi"] for p in pools])
    w.add_array("deepseek41.expert_pool_count",
                [len(meta["pools"][str(L)]["pools"]) if L in layers else 0 for L in range(N_LAYER)])
    for t in plan:
        if t.src == "pool" and max_experts is not None and t.ne[2] > max_experts:
            t.ne = t.ne[:2] + [max_experts]
        bshape = list(t.ne[::-1])
        bshape[-1] = t.nbytes // max(1, int(np.prod(bshape[:-1])))         # numpy-order BYTE shape
        w.add_tensor_info(t.name, bshape, np.dtype(np.uint8), t.nbytes,
                          raw_dtype=gguf.GGMLQuantizationType[t.gtype])     # converted back via quant_shape_from_byte_shape
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    fout = w.fout[0]
    for t in plan:
        fout.write(b"\0" * (-fout.tell() % ALIGN))   # first pad = data-section start (writer pads the same way)
        got = 0
        for chunk in produce(t, W, O, meta, max_experts):
            mv = memoryview(np.ascontiguousarray(chunk)).cast("B")
            fout.write(mv)
            got += mv.nbytes
        assert got == t.nbytes, (t.name, got, t.nbytes)
    fout.write(b"\0" * (-fout.tell() % ALIGN))
    w.close()
    return plan


def cmd_write(a) -> int:
    W, O = Path(a.work), Path(a.overlay)
    plan, meta, issues = build_plan(W, O)
    if issues and not a.allow_issues:
        print("\n".join("ISSUE: " + i for i in issues))
        return 2
    write_gguf(a.out, plan, meta, W, O, list(range(N_LAYER)))
    return 0


def cmd_kvtest(a) -> int:
    """full KV set + no tensors -> read back: donor KVs copied verbatim (values and types), REAP overrides present"""
    W, O = Path(a.work), Path(a.overlay)
    plan, meta, issues = build_plan(W, O)
    write_gguf(a.out, [], meta, W, O, list(range(N_LAYER)), full_kv=True)
    sys.path.insert(0, str(FORK / "gguf-py"))
    import gguf  # type: ignore
    r, d = gguf.GGUFReader(a.out), gguf.GGUFReader(str(DONOR))
    bad = []
    for k, f in d.fields.items():
        if k in DONOR_SKIP:
            continue
        g = r.fields.get(k)
        if g is None or g.types != f.types or g.contents() != f.contents():
            bad.append(k)
    keep = r.fields["deepseek41.reap.keep_ids"].contents()
    chk = {"expert_count": r.fields["deepseek41.expert_count"].contents() == N_SLOTS,
           "keep_ids_len": len(keep) == N_LAYER * N_SLOTS,
           "pool_bounds": all(f"deepseek41.expert_pool_bounds.{L}" in r.fields for L in range(N_LAYER)),
           "file_type": r.fields["general.file_type"].contents() == int(gguf.LlamaFileType.GUESSED),
           "arch": r.fields["general.architecture"].contents() == "deepseek41",
           "donor_mismatch": bad}
    ok = not bad and all(v for k, v in chk.items() if k != "donor_mismatch")
    print(f"[thor2gguf] kvtest {'PASS' if ok else 'FAIL'} fields {len(r.fields)} (donor {len(d.fields)}) {chk}")
    return 0 if ok else 1


def cmd_dryrun(a) -> int:
    """layer N only (no globals), tiny GGUF, read back with GGUFReader and byte-check against the source"""
    import numpy as np
    W, O = Path(a.work), Path(a.overlay)
    L = a.layer
    plan, meta, issues = build_plan(W, O)
    plan = [t for t in plan if t.name.startswith(f"blk.{L}.")]
    if a.skip_inexact:
        plan = [t for t in plan if not (t.src == "pool" and not t.args["exact"])]
    write_gguf(a.out, plan, meta, W, O, [L], a.max_experts, full_kv=False)
    sys.path.insert(0, str(FORK / "gguf-py"))
    import gguf  # type: ignore
    r = gguf.GGUFReader(a.out)
    rt = {t.name: t for t in r.tensors}
    bad = 0
    for t in plan:
        g = rt.get(t.name)
        ok = g is not None and g.tensor_type.name == t.gtype and int(g.n_bytes) == t.nbytes \
            and list(map(int, g.shape)) == list(t.ne) and int(g.data_offset) % ALIGN == 0
        bad += not ok
        if not ok:
            print("MISMATCH", t.name, t.gtype, t.ne, t.nbytes, g and (g.tensor_type.name, list(g.shape), g.n_bytes))
    raw = lambda n: np.asarray(rt[n].data).view(np.uint8).reshape(-1)   # noqa: E731
    checks = []
    tens = meta["tensors"]
    for t in plan:
        if t.src == "pass" and len(checks) < 3:
            checks.append((t.name, bool((raw(t.name) == _pass_bytes(t, W)).all())))
    R = _d2()
    for t in plan:
        if t.src != "pool":
            continue
        info = tens[t.args["t"]]
        n, out, inn = info["shape"]
        per = t.nbytes // t.ne[2]
        for j in sorted({0, t.ne[2] - 1}):
            got = raw(t.name)[j * per:(j + 1) * per]
            src = read_st_rows(W / info["file"], t.args["t"], j, 1).reshape(-1)
            if t.args["q"] == "D2_IQ1_M":     # GGUF blocks decode back to exactly the D2 codes
                c0, c1 = R.d2_unpack(src, "iq1_m", out, inn), R.from_ggml_blocks(got, "iq1_m", out, inn)
                same = all(np.array_equal(np.asarray(c0[k]), np.asarray(c1[k])) for k in c0 if k in c1)
            elif t.args["q"] == "Q3_K":
                same = bool((got == src).all())
                if a.master:   # semantic check: the slot decodes (fork gguf-py Q3_K) close to its teacher expert
                    sys.path.insert(0, str(REPO))
                    from ops.s5 import quant as Q  # type: ignore
                    pool = next(p for p in meta["pools"][str(L)]["pools"]
                                if p["src"][t.args["w"]]["t"] == t.args["t"])
                    tid = pool["teacher"][j]
                    dq = gguf.quants.dequantize(got.reshape(out, -1), gguf.GGMLQuantizationType.Q3_K).reshape(out, inn)
                    ms = Q.master_f32(L, tid, t.args["w"])
                    rel = float(np.linalg.norm(dq - ms) / np.linalg.norm(ms))
                    other = Q.master_f32(L, (tid + 1) % 384, t.args["w"])
                    rel_o = float(np.linalg.norm(dq - other) / np.linalg.norm(other))
                    checks.append((f"{t.name}[{j}] Q3_K vs teacher {tid} rel {rel:.4f} (vs expert {(tid + 1) % 384}: "
                                   f"{rel_o:.4f})", rel < 0.5 and rel < rel_o))
            elif t.args["q"] == "MXFP4_SRC":  # undo the interleave and compare nibbles + scales
                b = got.reshape(out, inn // 32, 17)
                lo, hi = b[..., 1:] & 15, b[..., 1:] >> 4
                vals = np.concatenate([lo, hi], -1).reshape(out, inn // 2, 2)
                sc = read_st_rows(W / tens[t.args["ts"]]["file"], t.args["ts"], j, 1).reshape(out, inn // 32)
                same = bool(((vals[..., 0] | (vals[..., 1] << 4)) == src.reshape(out, inn // 2)).all()
                            and (b[..., 0] == sc).all())
            else:
                continue
            checks.append((f"{t.name}[{j}] {t.args['q']}", same))
    for t in plan:
        if t.src == "nvfp4":
            f = O / f"L{L:02d}.safetensors"
            rows = t.ne[1]
            b = raw(t.name).reshape(rows, -1, 36)
            sc = read_st(f, f"{t.args['m']}.weight_scale").reshape(rows, -1)
            q = b[..., 4:].reshape(rows, -1, 4, 8)
            vals = np.concatenate([q & 15, q >> 4], -1).reshape(rows, -1)        # elements in order
            src = read_st(f, f"{t.args['m']}.weight").reshape(rows, -1)
            same = bool(((vals[:, 0::2] | (vals[:, 1::2] << 4)) == src).all() and (b[..., :4].reshape(rows, -1) == sc).all())
            checks.append((f"{t.name} NVFP4", same))
            try:   # cross-check against the fork's own packer when importable
                sys.path.insert(0, str(FORK))
                import torch  # type: ignore
                from conversion.base import ModelBase  # type: ignore
                ref, _ = ModelBase._nvfp4_pack(torch.from_numpy(src.copy()), torch.from_numpy(sc.copy()).view(torch.float8_e4m3fn))
                checks.append((f"{t.name} == fork _nvfp4_pack", bool((ref.reshape(-1) == raw(t.name)).all())))
            except Exception as e:  # noqa: BLE001
                checks.append((f"fork _nvfp4_pack not importable ({type(e).__name__}: {str(e)[:60]})", None))
            break
    for t in plan:   # engram F8_E4M3 x E8M0 -> BF16: independent bit-level decode of sampled row blocks
        if t.src != "f8_bf16":
            continue
        name = t.args["t"]
        sname = name[: -len(".weight")] + ".scale"
        rows, cols = tens[name]["shape"]
        sr, sc_ = tens[sname]["shape"]
        br, bc = rows // sr, cols // sc_
        g = raw(t.name).view(np.uint16).reshape(rows, cols)
        ok = True
        nz = 0
        for r0 in sorted({0, rows // 2 - (rows // 2) % br, rows - br}):
            b = read_st_rows(W / tens[name]["file"], name, r0, br).reshape(br, cols).astype(np.int64)
            e8 = read_st_rows(W / tens[sname]["file"], sname, r0 // br, 1).reshape(sc_).astype(np.int64)
            sgn = np.where(b & 0x80, -1.0, 1.0)
            ex, mn = (b >> 3) & 15, b & 7
            mag = np.where(ex == 0, mn / 8.0 * 2.0 ** -6, (1 + mn / 8.0) * 2.0 ** (ex - 7))
            assert not ((ex == 15) & (mn == 7)).any(), "E4M3 NaN code"
            assert not (e8 == 255).any(), "E8M0 NaN scale"
            ref = sgn * mag * np.repeat(2.0 ** (e8 - 127), bc)[None, :]
            gv = (g[r0:r0 + br].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            ok &= bool(np.array_equal(gv, ref))
            nz += int((ref != 0).sum())
        checks.append((f"{t.name} F8xE8M0->BF16 bit-exact vs independent decode (3 row blocks of {br}, "
                       f"{nz:,d} nonzero; block {br}x{bc})", ok))
    print(f"dryrun layer {L}: {len(plan)} tensors, {sum(t.nbytes for t in plan):,d} B data, "
          f"file {Path(a.out).stat().st_size:,d} B, header/info mismatches {bad}")
    for n, ok in checks:
        print(f"  {'OK  ' if ok else ('SKIP' if ok is None else 'FAIL')} {n}")
    fails = bad + sum(1 for _, ok in checks if ok is False)
    print("DRYRUN", "PASS" if fails == 0 else f"FAIL ({fails})")
    return 0 if fails == 0 else 1


def s5_importance(L: int) -> dict:
    """the S5 build's own per-expert column importance (ops/s5/quant.py importance(): s03 bank x^2 + S1
    g^2-weighted x^2, shrunk to the layer statistic), indexed by TEACHER expert id: {'in': [384, 5120],
    'mid': [384, 2304]}. This is the imatrix the D2 IQ2 codes were searched with."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from ops.s5 import quant as Q  # type: ignore
    return Q.importance(L)


def ggml_iq2_blocks(fmt: str, W, imat):
    """ggml's own C quantizer (ggml_quantize_chunk from the existing, already built libggml-base.so used by
    S5; nothing is compiled here) = what llama-quantize would write for this matrix with this imatrix"""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from ops.s5 import quant as Q  # type: ignore
    return Q.gg().blocks(fmt.upper(), W, imat)


def _rel(got, ref, w=None) -> float:
    import numpy as np
    d = (got - ref).astype(np.float64)
    r = ref.astype(np.float64)
    if w is None:
        return float(np.sqrt((d * d).sum() / max((r * r).sum(), 1e-300)))
    w = np.asarray(w, np.float64).reshape(1, -1)
    return float(np.sqrt((w * d * d).sum() / max((w * r * r).sum(), 1e-300)))


def cmd_requant_one(a) -> int:
    """requantise every D2 IQ2 expert part of one layer to ggml IQ2 and report the relative error vs the D2
    dequant (plain Frobenius and S5-imatrix-weighted), for three quantizers:
      py      d2_ref.quantize_iq2 at ggml levels, no imatrix (ggml's x^2 default weighting)
      py+imat d2_ref.quantize_iq2 at ggml levels with the S5 importance of the expert's teacher id
      ggml    ggml_quantize_chunk (C, existing libggml-base.so) with the same S5 importance
    plus, as scale, the D2 build's own error vs the teacher MXFP4 master and each requant's error vs the master.
    The ggml-arm blocks are also decoded with the fork's gguf-py dequantizer as an independent decode check."""
    import time
    import numpy as np
    W, O = Path(a.work), Path(a.overlay)
    plan, meta, _ = build_plan(W, O)
    R = _d2()
    grids = R.load_grids()
    gq = None
    gp = REPO / "llamacpp" / "fork-pub" / "gguf-py"
    try:
        if str(gp) not in sys.path:
            sys.path.insert(0, str(gp))
        from gguf import quants as gq  # type: ignore
    except Exception as e:  # noqa: BLE001
        print(f"gguf-py decode check unavailable: {e}")
    imp = None if a.no_imatrix else s5_importance(a.layer)
    pools = meta["pools"][str(a.layer)]["pools"]
    rows = []
    for t in plan:
        if not (t.src == "pool" and t.name.startswith(f"blk.{a.layer}.") and not t.args["exact"]):
            continue
        if a.proj and t.args["w"] != a.proj:
            continue
        info = meta["tensors"][t.args["t"]]
        n_e, out, inn = info["shape"]
        fmt = t.args["q"][3:].lower()
        proj = t.args["w"]
        pool = next(p for p in pools if p["src"][proj]["t"] == t.args["t"])
        for j in range(n_e if a.all_experts else 1):
            tid = pool["teacher"][j]
            t0 = time.time()
            buf = read_st_rows(W / info["file"], t.args["t"], j, 1).reshape(-1)
            ref = R.dequant_codes(R.d2_unpack(np.ascontiguousarray(buf), fmt, out, inn),
                                  meta["d2"]["levels"][fmt], grids).astype(np.float32)
            A = None if imp is None else (imp["mid"] if proj == "w2" else imp["in"])[tid].astype(np.float32)
            res = {"tensor": t.name, "slot": pool["lo"] + j, "teacher": tid, "fmt": fmt, "shape": [out, inn]}
            arms = [(k, None if k == "py" else A) for k in a.arms.split(",") if k == "py" or A is not None]
            master = None
            if a.master:
                if str(REPO) not in sys.path:
                    sys.path.insert(0, str(REPO))
                from ops.s5 import quant as Q  # type: ignore
                master = Q.master_f32(a.layer, tid, proj).astype(np.float32)
                res["d2_vs_master"] = (_rel(ref, master), _rel(ref, master, A) if A is not None else None)
            for arm, im in arms:
                if arm == "ggml+imat":
                    blk = ggml_iq2_blocks(fmt, ref, im).reshape(-1)
                else:
                    blk = R.to_ggml_blocks(R.quantize_iq2(ref, fmt, GGML_IQ2_LEVELS, grids, nsig=a.nsig, imat=im)).reshape(-1)
                got = R.dequant_codes(R.from_ggml_blocks(blk, fmt, out, inn), GGML_IQ2_LEVELS, grids)
                e = (_rel(got, ref), _rel(got, ref, A) if A is not None else None)
                res[arm] = e
                if master is not None:
                    res[arm + "_vs_master"] = (_rel(got, master), _rel(got, master, A) if A is not None else None)
                if gq is not None and arm == "ggml+imat":
                    gd = gq.dequantize(blk.reshape(out, -1), getattr(gq.GGMLQuantizationType, fmt.upper()))
                    res["ggufpy_decode_maxabs"] = float(np.abs(gd.reshape(out, inn) - got).max())
                    res["ggufpy_decode_rel"] = _rel(gd.reshape(out, inn), got)
            res["sec"] = round(time.time() - t0, 1)
            rows.append(res)
            f = lambda v: "-" if v is None else f"{v:.5f}"
            line = (f"{t.name} slot {res['slot']} (teacher {tid}, D2_{fmt.upper()} -> {fmt.upper()}, {out}x{inn}): "
                    + "  ".join(f"{k} rel {f(res[k][0])} / imat-w {f(res[k][1])}" for k, _ in arms))
            if master is not None:
                line += ("  | vs master: D2 " + f"{f(res['d2_vs_master'][0])}/{f(res['d2_vs_master'][1])}  "
                         + "  ".join(f"{k} {f(res[k + '_vs_master'][0])}/{f(res[k + '_vs_master'][1])}"
                                     for k, _ in arms))
            if "ggufpy_decode_maxabs" in res:
                line += f"  | gguf-py decode max|d| {res['ggufpy_decode_maxabs']:.3g}"
            print(line + f"  [{res['sec']} s]", flush=True)
            if a.json:
                Path(a.json).write_text(json.dumps(rows, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    if not rows:
        print(f"layer {a.layer}: no D2 IQ2 pools")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "write", "dryrun", "requant1", "kvtest"):
        s = sub.add_parser(name)
        s.add_argument("--work", default=str(DEF_W))
        s.add_argument("--overlay", default=str(DEF_O))
    p = sub.choices["plan"]
    p.add_argument("--json")
    p.add_argument("-v", "--verbose", action="store_true")
    wp = sub.choices["write"]
    wp.add_argument("--out", required=True)
    wp.add_argument("--allow-issues", action="store_true")
    dp = sub.choices["dryrun"]
    dp.add_argument("--layer", type=int, required=True)
    dp.add_argument("--out", required=True)
    dp.add_argument("--max-experts", type=int)
    dp.add_argument("--skip-inexact", action="store_true", help="omit D2 IQ2 requant pools")
    dp.add_argument("--master", action="store_true", help="Q3_K: also decode vs the teacher MXFP4 master")
    sub.choices["kvtest"].add_argument("--out", required=True)
    rq = sub.choices["requant1"]
    rq.add_argument("--layer", type=int, required=True)
    rq.add_argument("--proj", default=None, help="w1|w3|w2 (default: all three)")
    rq.add_argument("--all-experts", action="store_true", help="every slot of the IQ2 pools (default: first)")
    rq.add_argument("--no-imatrix", action="store_true", help="skip the S5-importance arms")
    rq.add_argument("--master", action="store_true", help="also score vs the teacher MXFP4 master (read only)")
    rq.add_argument("--json")
    rq.add_argument("--nsig", type=int, default=15, help="py quantizer scale-sweep points (S5 used 5)")
    rq.add_argument("--arms", default="py,py+imat,ggml+imat")
    a = ap.parse_args()
    return {"plan": cmd_plan, "write": cmd_write, "dryrun": cmd_dryrun, "requant1": cmd_requant_one,
            "kvtest": cmd_kvtest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
