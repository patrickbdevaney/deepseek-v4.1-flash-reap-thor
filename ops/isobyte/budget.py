#!/usr/bin/env python3
"""Iso-byte sweep: the byte calculator, from real safetensors / GGUF headers (CPU only, reads headers only).

Pruning an expert = 0 bits. Every design point of the iso-byte sweep (pipeline-plan/ISOBYTE_SWEEP.md) is a
per-(layer, expert) choice of an expert LEVEL (0 = pruned, ..., MXFP4 = the lossless 4.25-bit master truth),
plus a FIXED remainder (dense path, router rows, globals, vision, optional DSpark drafter, KV at 1M, runtime
reserve) that must all fit the Thor envelope. This module measures every one of those terms from headers:

  teacher    $V41_TEACHER/model.safetensors.index.json + shard headers (the MXFP4 master truth)
  thor       $V41_WORK/thor/A192/*.safetensors headers (the shipped CUDA-server build: what the dense path,
             globals, vision and drafter actually cost resident) + thor/overlay_nvfp4 (NVFP4 dense overlay)
  gguf       a GGUF split set (s09 L3): what the llama.cpp route's dense path costs

Expert level byte sizes are exact block arithmetic (ggml block layouts, ops/lib/ggml_quants.TYPES and
ops/lib/kt.py), checked against the A192 header (Q2_K/Q3_K) and the GGUF header (IQ types) by --verify.

    python3 ops/isobyte/budget.py measure  [--out ops/isobyte/out/budget.json]
    python3 ops/isobyte/budget.py points   [--budget-json ops/isobyte/out/budget.json] [--runtime cuda|gguf]

Nothing here loads weights; every number comes from a header or from block arithmetic.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

GiB = 1 << 30
REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
TEACHER = Path(os.environ.get("V41_TEACHER", Path.home() / "models" / "DeepSeek-V4.1-Flash-1017"))
GGUF_L3 = WORK / "s09" / "L3"

# ----------------------------------------------------------------------------- model spec (model-agnostic)
# Every shape below is read from the checkpoint's config.json (text_config if present) and, by `measure`, checked
# against the shard headers. The defaults are DeepSeek-V4.1-Flash-1017 so the module imports without a checkpoint.
# The same tools serve GLM-5.3-Flash (288 experts, FP8 source: levels may go above 4 bits there) via
# V41_TEACHER=<glm dir> (or --teacher), because the level ceiling is the SOURCE precision, not a constant.
N_LAYERS, N_EXPERTS, TOPK = 40, 384, 6
DIM, INTER = 5120, 2304
SOURCE = "MXFP4"                              # the expert format of the master truth (never quantize upward)
MODEL_NAME = "DeepSeek-V4.1-Flash-1017"


def _params() -> int:
    return 3 * DIM * INTER                    # gate, up [INTER, DIM] + down [DIM, INTER]


def spec_from_config(teacher: Path) -> dict:
    """shapes + source expert format from config.json; no shard is opened."""
    cfg = json.loads((Path(teacher) / "config.json").read_text())
    t = cfg.get("text_config", cfg)
    q = cfg.get("quantization_config") or t.get("quantization_config") or {}
    if str(q.get("expert_dtype", "")).lower() in ("fp4", "mxfp4"):
        src = "MXFP4"
    elif q.get("quant_method") == "fp8" or "fp8" in str(q.get("fmt", "")).lower():
        src = "FP8"
    else:
        src = "BF16"
    n_layers = t["num_hidden_layers"]
    return {"name": Path(teacher).name, "n_layers": n_layers,
            "n_experts": t.get("n_routed_experts") or t.get("num_experts") or t.get("num_local_experts"),
            "topk": t.get("num_experts_per_tok") or t.get("moe_topk"),
            "dim": t["hidden_size"], "inter": t.get("moe_intermediate_size") or t["intermediate_size"],
            "first_dense": t.get("first_k_dense_replace", 0), "source": src}


def configure(spec: dict) -> None:
    """point the module at a model. MoE layers are assumed contiguous after `first_dense` dense layers."""
    global N_LAYERS, N_EXPERTS, TOPK, DIM, INTER, SOURCE, MODEL_NAME, PARAMS_PER_EXPERT
    N_LAYERS = spec["n_layers"] - spec.get("first_dense", 0)
    N_EXPERTS, TOPK, DIM, INTER = spec["n_experts"], spec["topk"], spec["dim"], spec["inter"]
    SOURCE, MODEL_NAME = spec["source"], spec.get("name", MODEL_NAME)
    PARAMS_PER_EXPERT = _params()


if (TEACHER / "config.json").exists() and not os.environ.get("ISOBYTE_NO_AUTOCONFIG"):
    configure(spec_from_config(TEACHER))
PARAMS_PER_EXPERT = _params()                 # 35,389,440 for V4.1

# ----------------------------------------------------------------------------- expert formats
# name -> (block elements, block bytes, extra bytes per ROW, runtimes that can serve it today)
# "cuda" = our V4.1 CUDA server loader (cuda/src/v41_model.cu:120-125: MXFP4, Q2_K, Q3_K, Q4_K, KT2/3; Q4_K and
# KT/MXFP4 only on the generic kernels), "gguf" = the llama.cpp fork. Runtimes for another model's server must be
# re-declared (the GLM server serves NVFP4 experts).
FORMATS = {
    "IQ1_S":   (256, 50, 0, ("gguf",)),
    "IQ1_M":   (256, 56, 0, ("gguf",)),
    "IQ2_XXS": (256, 66, 0, ("gguf",)),
    "KT2":     (128, 32, 0, ("cuda",)),      # 2 bits x 128 = 32 B codes + fp16 scale per 128 (side tensor)
    "IQ2_XS":  (256, 74, 0, ("gguf",)),
    "IQ2_S":   (256, 82, 0, ("gguf",)),
    "Q2_K":    (256, 84, 0, ("cuda", "gguf")),
    "IQ3_XXS": (256, 98, 0, ("gguf",)),
    "KT3":     (128, 48, 0, ("cuda",)),
    "IQ3_S":   (256, 110, 0, ("gguf",)),
    "Q3_K":    (256, 110, 0, ("cuda", "gguf")),
    "MXFP4":   (32, 17, 0, ("cuda", "gguf")),  # V4.1: lossless repack of the source = the ceiling
    "IQ4_XS":  (256, 136, 0, ("gguf",)),
    "Q4_K":    (256, 144, 0, ("cuda", "gguf")),
    "NVFP4":   (16, 9, 0, ("glm_cuda",)),
    "Q5_K":    (256, 176, 0, ("gguf",)),
    "Q6_K":    (256, 210, 0, ("gguf",)),
    "Q8_0":    (32, 34, 0, ("gguf",)),
    "FP8":     (128, 128, 0, ("glm_cuda", "gguf")),  # e4m3 codes; + fp32 scale per 128x128 block (expert_bytes)
}
KT_SCALE_PER = 128
# MEASURED M=1 decode GEMV bandwidth of OUR CUDA server per format, (gate|up GB/s, down GB/s):
#   Q2_K / Q3_K  fp8 tensor-core k_kqm (ops/logs/q2/gate_kq_fast.log, 2026-10-29)
#   MXFP4 (hw cvt), Q4_K, KT2, KT3: generic k_experts (results/logs/s08_gemv_bench.log, 2026-10-24; no fast path)
# A format missing here has no CUDA kernel; the GGUF route has no per-format Thor measurement (None = per-byte).
KERNEL_GBPS = {"cuda": {"Q2_K": (220.7, 211.1), "Q3_K": (220.7, 203.1), "MXFP4": (176.1, 152.5),
                        "Q4_K": (147.0, 114.2), "KT3": (88.0, 70.4), "KT2": (60.5, 48.4)}}


def level_read_seconds(level: str, runtime: str) -> float:
    """seconds to stream ONE expert at batch 1 (gate|up then down) on a runtime's measured kernels;
    runtimes without a table fall back to bytes / 200 GB/s (a per-byte model, EXTRAPOLATED)."""
    p = ALL_LEVELS[level]
    if p is None:
        return 0.0
    gu, d = p
    b_gu, b_d = 2 * INTER * row_bytes(gu, DIM), DIM * row_bytes(d, INTER)
    tab = KERNEL_GBPS.get(runtime)
    if tab is None:
        return (b_gu + b_d) / 200e9
    return b_gu / (tab[gu][0] * 1e9) + b_d / (tab[d][1] * 1e9)


SOURCE_BPW = {"MXFP4": 4.25, "FP8": 8.0 + 32 / 16384, "BF16": 16.0}


def forbidden(fmt: str) -> bool:
    """never quantize upward: a format at or above the source precision is refused unless it IS the source."""
    if fmt == SOURCE:
        return False
    n, b, _, _ = FORMATS[fmt]
    return 8.0 * b / n >= SOURCE_BPW[SOURCE] - 1e-9


GGML_TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
                   10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
                   17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
                   23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
                   30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4"}
GGML_BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "I32": (1, 4), **{k: v[:2] for k, v in FORMATS.items()}}


def row_bytes(fmt: str, n_cols: int) -> int:
    if forbidden(fmt):
        raise ValueError(f"{fmt}: at or above the {SOURCE} source precision (never quantize upward)")
    n, b, _, _ = FORMATS[fmt]
    if n_cols % n:
        raise ValueError((fmt, n_cols))
    rb = n_cols // n * b
    if fmt.startswith("KT"):
        rb += n_cols // KT_SCALE_PER * 2
    return rb


def expert_bytes(fmt_gu: str, fmt_d: str | None = None) -> int:
    """bytes of ONE routed expert: w1 + w3 (gate|up, [2304, 5120]) in fmt_gu, w2 (down, [5120, 2304]) in fmt_d."""
    fmt_d = fmt_d or fmt_gu
    b = 2 * INTER * row_bytes(fmt_gu, DIM) + DIM * row_bytes(fmt_d, INTER)
    for f, n in ((fmt_gu, 2), (fmt_d, 1)):
        if f == "FP8":                       # block-scaled FP8 (DeepSeek/GLM layout): one fp32 per 128x128
            b += n * (-(-INTER // 128)) * (-(-DIM // 128)) * 4
    return b


def bpw(fmt_gu: str, fmt_d: str | None = None) -> float:
    return 8.0 * expert_bytes(fmt_gu, fmt_d) / PARAMS_PER_EXPERT


# A LEVEL is what one expert is stored at. (gate|up, down) pairs follow the shipped ladders: down is the more
# sensitive projection (s07 errors, s09 L2/L3 rules), so the half-steps promote down first. Levels at or above the
# source precision (other than the source itself) are dropped by `levels()`.
ALL_LEVELS = {
    "PRUNED":        None,
    "IQ1_S":         ("IQ1_S", "IQ1_S"),
    "IQ1_M":         ("IQ1_M", "IQ1_M"),
    "IQ2_XXS":       ("IQ2_XXS", "IQ2_XXS"),
    "KT2":           ("KT2", "KT2"),
    "IQ2_XS":        ("IQ2_XS", "IQ2_XS"),
    "IQ2_S":         ("IQ2_S", "IQ2_S"),
    "Q2_K":          ("Q2_K", "Q2_K"),
    "Q2_K/Q3_K":     ("Q2_K", "Q3_K"),        # shipped A192 layers 28, 29, 36
    "IQ3_XXS":       ("IQ3_XXS", "IQ3_XXS"),
    "KT3":           ("KT3", "KT3"),
    "Q3_K":          ("Q3_K", "Q3_K"),
    "IQ3_S":         ("IQ3_S", "IQ3_S"),
    "MXFP4":         ("MXFP4", "MXFP4"),
    "IQ4_XS":        ("IQ4_XS", "IQ4_XS"),
    "Q4_K":          ("Q4_K", "Q4_K"),
    "NVFP4":         ("NVFP4", "NVFP4"),
    "Q5_K":          ("Q5_K", "Q5_K"),
    "Q6_K":          ("Q6_K", "Q6_K"),
    "Q8_0":          ("Q8_0", "Q8_0"),
    "FP8":           ("FP8", "FP8"),
}


def levels() -> dict:
    """the levels legal for the configured model: nothing quantized upward from the source."""
    return {k: v for k, v in ALL_LEVELS.items()
            if v is None or not any(forbidden(f) for f in v) and SOURCE_BPW[SOURCE] >= 8.0 * FORMATS[v[1]][1] / FORMATS[v[1]][0] - 1e-9}


class _Levels(dict):
    """LEVELS view that follows configure()."""
    def _d(self):
        return levels()

    def __getitem__(self, k):
        return ALL_LEVELS[k]

    def __iter__(self):
        return iter(self._d())

    def __len__(self):
        return len(self._d())

    def __contains__(self, k):
        return k in self._d()

    def keys(self):
        return self._d().keys()

    def items(self):
        return self._d().items()


LEVELS = _Levels()


def level_bytes(level: str) -> int:
    p = ALL_LEVELS[level]
    return 0 if p is None else expert_bytes(*p)


def level_runtimes(level: str) -> tuple[str, ...]:
    p = ALL_LEVELS[level]
    if p is None:
        return ("cuda", "gguf", "glm_cuda")
    a, b = (set(FORMATS[f][3]) for f in p)
    return tuple(sorted(a & b))


def ladder(runtime: str) -> list[str]:
    """levels servable by a runtime for the configured model, ascending in bytes (PRUNED first)."""
    lv = [k for k in LEVELS if runtime in level_runtimes(k)]
    return sorted(lv, key=level_bytes)


# ----------------------------------------------------------------------------- header readers
def st_header(path: Path) -> dict:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return h


def _nbytes(e: dict) -> int:
    a, b = e["data_offsets"]
    return b - a


def category(name: str) -> str:
    """bucket a tensor name (reference inference/model.py names, as in the teacher and thor-v1)."""
    if name.startswith("__pad."):
        return "pad"
    if re.match(r"(?:model\.)?layers\.\d+\.(?:ffn|mlp)\.experts\.", name):
        return "routed_experts"
    if name.startswith("mtp."):
        return "dspark_drafter"
    if name.startswith(("vision.", "aligner.", "image_")):
        return "vision"
    if re.match(r"layers\.\d+\.engram\.embed\.", name):
        return "engram_table"          # NVMe row store, never resident, never pruned
    if ".engram." in name:
        return "engram_small"          # q/k weights, wkv: resident, read every token
    if re.match(r"layers\.\d+\.ffn\.shared_experts\.", name):
        return "shared_expert"
    if re.match(r"layers\.\d+\.ffn\.gate\.", name):
        return "router"
    if re.match(r"layers\.\d+\.attn\.", name):
        return "attention"             # MLA q/kv/o, compressor, indexer, sinks
    if re.match(r"layers\.\d+\.hc_", name):
        return "hyper_connections"
    if name in ("embed.weight",):
        return "embed"
    if name in ("head.weight",):
        return "head"
    return "norms_misc"


# reference names (V4.1 inference/model.py) and HF names (GLM / most MoEs)
EXPERT_RE = re.compile(r"(?:model\.)?layers\.(\d+)\.(?:ffn|mlp)\.experts\.(\d+)\."
                       r"(w[123]|gate_proj|up_proj|down_proj)\.(weight|scale|weight_scale_inv|weight_scale)$")


def teacher_inventory(teacher: Path = TEACHER) -> dict:
    ix = json.loads((teacher / "model.safetensors.index.json").read_text())
    shards = sorted(set(ix["weight_map"].values()))
    cat = defaultdict(int)
    per_expert = defaultdict(int)               # (layer, expert) -> bytes
    proj_shapes = {}
    for s in shards:
        h = st_header(teacher / s)
        for k, e in h.items():
            c = category(k)
            nb = _nbytes(e)
            cat[c] += nb
            m = EXPERT_RE.match(k)
            if m:
                per_expert[(int(m[1]), int(m[2]))] += nb
                proj_shapes[(m[3], m[4])] = (e["dtype"], tuple(e["shape"]))
    sizes = sorted(set(per_expert.values()))
    return {"total_bytes": sum(cat.values()), "index_total_size": ix["metadata"]["total_size"],
            "by_category": dict(sorted(cat.items())), "n_routed_experts_found": len(per_expert),
            "source_bytes_per_expert": sizes, "spec": spec_from_config(teacher), "expert_tensor_shapes": {f"{a}.{b}": v for (a, b), v in sorted(proj_shapes.items())}}


def thor_inventory(build: Path) -> dict:
    cat = defaultdict(int)
    experts_by_layer = {}
    n_keep = None
    for f in sorted(build.glob("*.safetensors")):
        h = st_header(f)
        for k, e in h.items():
            c = category(k)
            cat[c] += _nbytes(e)
            m = re.match(r"layers\.(\d+)\.ffn\.experts\.(w[123])\.qweight", k)
            if m:
                experts_by_layer.setdefault(int(m[1]), {})[m[2]] = (tuple(e["shape"]), _nbytes(e))
                n_keep = e["shape"][0]
    cat.pop("pad", None)
    return {"by_category": dict(sorted(cat.items())), "n_keep": n_keep,
            "experts_by_layer": {str(k): v for k, v in sorted(experts_by_layer.items())}}


def overlay_inventory(overlay: Path, build: Path) -> dict:
    """NVFP4 dense overlay (thor/overlay_nvfp4/L<NN>.safetensors, names without the `layers.L.` prefix): the
    FP8 tensors it replaces are never loaded (cuda/src/v41_model.cu:301-318), so the resident change is
    overlay bytes - replaced FP8 weight+scale bytes. The engine also builds an NVFP4 copy of the bf16 head
    for the two-stage greedy head (v41_model.cu:717): VOCAB x DIM x 0.5625 B, counted here as head4."""
    ov, bases = 0, set()
    n_t = 0
    for f in sorted(overlay.glob("L*.safetensors")):
        L = int(f.stem[1:])
        for k, e in st_header(f).items():
            if k.startswith("__pad."):
                continue
            ov += _nbytes(e)
            n_t += 1
            bases.add(f"layers.{L}." + re.sub(r"\.(weight|weight_scale|weight_scale_2|input_scale)$", "", k))
    replaced = 0
    for f in sorted(build.glob("layer-*.safetensors")):
        for k, e in st_header(f).items():
            if not k.startswith("__pad.") and re.sub(r"\.(weight|scale)$", "", k) in bases:
                replaced += _nbytes(e)
    head4 = 129280 * DIM * 9 // 16
    return {"overlay_bytes": ov, "replaced_fp8_bytes": replaced, "head4_bytes": head4,
            "net_delta_bytes": ov - replaced + head4, "n_tensors": n_t, "n_bases": len(bases)}


# GGUF: minimal reader (header + tensor infos only)
_GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _rd(fh, fmt):
    return struct.unpack(fmt, fh.read(struct.calcsize(fmt)))[0]


def _rd_str(fh):
    return fh.read(_rd(fh, "<Q")).decode("utf-8", "replace")


def _rd_val(fh, t):
    if t in _GGUF_SCALAR:
        return _rd(fh, _GGUF_SCALAR[t])
    if t == 8:
        return _rd_str(fh)
    if t == 9:
        et, n = _rd(fh, "<I"), _rd(fh, "<Q")
        return [_rd_val(fh, et) for _ in range(n)]
    raise ValueError(f"gguf value type {t}")


def gguf_tensors(path: Path) -> list[tuple[str, str, tuple[int, ...], int]]:
    """[(name, ggml type name, ne, nbytes)] from one GGUF file's header."""
    with open(path, "rb") as fh:
        if fh.read(4) != b"GGUF":
            raise ValueError(f"{path}: not GGUF")
        _rd(fh, "<I")
        n_t, n_kv = _rd(fh, "<Q"), _rd(fh, "<Q")
        for _ in range(n_kv):
            _rd_str(fh)
            _rd_val(fh, _rd(fh, "<I"))
        out = []
        for _ in range(n_t):
            name = _rd_str(fh)
            nd = _rd(fh, "<I")
            ne = tuple(_rd(fh, "<Q") for _ in range(nd))
            t = GGML_TYPE_NAMES[_rd(fh, "<I")]
            _rd(fh, "<Q")
            n, b = GGML_BLOCK[t]
            nel = 1
            for x in ne:
                nel *= x
            out.append((name, t, ne, nel // n * b))
    return out


def gguf_category(name: str) -> str:
    if re.search(r"ffn_(gate|up|down)_exps", name):
        return "routed_experts"
    if "shexp" in name:
        return "shared_expert"
    if "ffn_gate_inp" in name or "exp_probs_b" in name:
        return "router"
    if name.startswith("token_embd"):
        return "embed"
    if name.startswith("output.") or name == "output.weight":
        return "head"
    if re.search(r"\.hc_", name):
        return "hyper_connections"
    if "engram" in name:
        return "engram_small"
    if re.search(r"attn|indexer|compress|kv_|q_a|q_b|wkv|wo_", name):
        return "attention"
    return "norms_misc"


def gguf_inventory(level_dir: Path) -> dict:
    cat = defaultdict(int)
    types = defaultdict(int)
    exp = {}
    for f in sorted(level_dir.glob("*.gguf")):
        for name, t, ne, nb in gguf_tensors(f):
            c = gguf_category(name)
            cat[c] += nb
            types[(c, t)] += nb
            m = re.match(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", name)
            if m:
                exp[(int(m[1]), m[2])] = (t, ne, nb)
    return {"by_category": dict(sorted(cat.items())),
            "by_category_type": {f"{c}:{t}": v for (c, t), v in sorted(types.items())},
            "experts": {f"{L}.{p}": v for (L, p), v in sorted(exp.items())}}


# ----------------------------------------------------------------------------- verification
def verify(teacher: dict | None, thor: dict | None, gguf: dict | None) -> list[str]:
    """the block arithmetic must reproduce the headers exactly; returns the list of checks done."""
    done = []
    if teacher:
        assert teacher["source_bytes_per_expert"] == [level_bytes(SOURCE)], (teacher["source_bytes_per_expert"], SOURCE)
        assert teacher["n_routed_experts_found"] == N_LAYERS * N_EXPERTS
        assert teacher["total_bytes"] == teacher["index_total_size"], "index total_size != sum of header tensors"
        done.append(f"teacher: every one of {N_LAYERS * N_EXPERTS:,} experts = {SOURCE} level bytes; index total == headers")
    if thor:
        alloc = json.loads((WORK / "thor" / "A192" / "thor.json").read_text())["alloc"]
        for L, d in thor["experts_by_layer"].items():
            a = alloc[L]
            for p, t in (("w1", a["w13"]), ("w3", a["w13"]), ("w2", a["w2"])):
                shape, nb = d[p]
                rows = INTER if p != "w2" else DIM
                cols = DIM if p != "w2" else INTER
                assert nb == thor["n_keep"] * rows * row_bytes(t, cols), (L, p, t, nb)
        done.append("thor A192: every layer/projection qweight == n_keep x rows x row_bytes(alloc type)")
    if gguf:
        for k, (t, ne, nb) in gguf["experts"].items():
            n_e = ne[2]
            cols, rows = ne[0], ne[1]
            assert nb == n_e * rows * row_bytes(t, cols), (k, t, ne, nb)
        done.append("gguf L3: every ffn_*_exps tensor == n_e x rows x row_bytes(type)")
    return done


# ----------------------------------------------------------------------------- the fixed remainder
# KV / engine state at 1M context. "measured" = the CUDA engine's own state line at seqmax 1048576, chunk 128
# (results/logs/s08_ctx1m_A192.log: "state 1.66 GiB"): KV + indexer keys + work buffers, PROVEN. The others are
# the packed-format estimates of the notes (exact FP4 KV 0.87 GiB; V4-style FP8 2.0 GiB; llama.cpp F16 ~5 GiB).
KV_STATE = {"measured": int(1.66 * GiB), "fp4": int(0.87 * GiB), "fp8": int(2.0 * GiB), "f16_gguf": int(5.0 * GiB)}
# A192 (shipped CUDA build): every design point of the sweep is ISO-BYTE to it by default.
A192_EXPERT_BYTES = 96_082_329_600       # s07/alloc.json "bytes", re-verified from the headers by --verify
A192_N_KEEP = 192


def fixed_terms(meas: dict, runtime: str, *, overlay: bool, drafter: bool, vision: bool,
                kv: str, reserve_gib: float) -> dict:
    """resident bytes that do not depend on the expert allocation (router rows are per kept expert and are
    counted with the experts). runtime 'cuda' = the thor-v1 A192 build; 'gguf' = the s09 L3 dense types."""
    if runtime == "cuda":
        c = meas["thor"]["by_category"]
        dense = sum(v for k, v in c.items() if k not in ("routed_experts", "router", "dspark_drafter", "vision"))
        if overlay:
            dense += meas["overlay"]["net_delta_bytes"]
        drafter_b = c.get("dspark_drafter", 0)
        vision_b = c.get("vision", 0)
    elif runtime == "gguf":
        c = meas["gguf"]["by_category"]
        dense = sum(v for k, v in c.items() if k not in ("routed_experts", "router"))
        drafter_b = meas.get("gguf_dspark_bytes", 0)
        vision_b = meas.get("gguf_mmproj_bytes", 0)
    else:   # "source": any model without a served build yet (e.g. GLM): the dense path at source precision
        c = meas["teacher"]["by_category"]
        dense = sum(v for k, v in c.items() if k not in ("routed_experts", "router", "engram_table", "dspark_drafter", "vision"))
        drafter_b, vision_b = c.get("dspark_drafter", 0), c.get("vision", 0)
    t = {"dense_path": dense, "dspark_drafter": drafter_b if drafter else 0, "vision": vision_b if vision else 0,
         "kv_state_1m": KV_STATE[kv], "runtime_reserve": int(reserve_gib * GiB)}
    t["total"] = sum(t.values())
    return t


def router_bytes_per_expert() -> int:
    # gate.weight row BF16 [5120] + bias F32 + bias_vl F32 (thor-v1; the GGUF keeps the same BF16/F32 row)
    return DIM * 2 + 4 + 4


def iso_budget_a192() -> int:
    """experts + router rows of the shipped A192 build: the iso-byte line every design point sits on."""
    return A192_EXPERT_BYTES + N_LAYERS * A192_N_KEEP * router_bytes_per_expert()


def uniform_point(n_keep: int, budget: int, runtime: str) -> dict:
    """the best UNIFORM point for n_keep experts per layer: every kept expert of a layer at one level, two
    adjacent levels mixed across LAYERS (the s07/s09 per-layer granularity, servable today) so the bytes land
    on the budget. `budget` covers experts + router rows."""
    per_layer_router = n_keep * router_bytes_per_expert()
    avail = budget - N_LAYERS * per_layer_router
    lv = [x for x in ladder(runtime) if x != "PRUNED"]
    per_expert_max = avail / (N_LAYERS * n_keep)
    fit = [x for x in lv if level_bytes(x) <= per_expert_max]
    out = {"n_keep": n_keep, "runtime": runtime, "max_bpw_continuous": 8 * per_expert_max / PARAMS_PER_EXPERT,
           "budget_bytes": budget}
    if not fit:
        out.update(fits=False, lo=None)
        return out
    lo = fit[-1]
    hi = next((x for x in lv if level_bytes(x) > level_bytes(lo)), None)
    n_hi = 0
    if hi:   # number of LAYERS that can be promoted lo -> hi
        d = (level_bytes(hi) - level_bytes(lo)) * n_keep
        n_hi = int(min(N_LAYERS, (avail - N_LAYERS * n_keep * level_bytes(lo)) // d))
    exp_b = n_keep * ((n_hi * level_bytes(hi)) if hi else 0) + n_keep * (N_LAYERS - n_hi) * level_bytes(lo)
    used = N_LAYERS * per_layer_router + exp_b
    # decode: top-6 slots per layer read one expert each at that layer's level (uniform => usage-independent)
    dec = TOPK * ((n_hi * level_bytes(hi)) if hi else 0) + TOPK * (N_LAYERS - n_hi) * level_bytes(lo)
    out.update(fits=True, lo=lo, hi=hi, layers_hi=n_hi, expert_bytes=exp_b, used_bytes=used,
               slack_bytes=budget - used, avg_bpw=8 * exp_b / (N_LAYERS * n_keep * PARAMS_PER_EXPERT),
               decode_expert_bytes_per_token=dec)
    return out


def envelope_check(fixed: dict, used: int, envelope_gib: float) -> dict:
    tot = fixed["total"] + used
    return {"resident_total": tot, "envelope": int(envelope_gib * GiB), "margin": int(envelope_gib * GiB) - tot}


# ----------------------------------------------------------------------------- CLI
def cmd_measure(a) -> dict:
    meas = {"teacher": teacher_inventory(Path(a.teacher)),
            "thor": thor_inventory(WORK / "thor" / "A192"),
            "overlay": overlay_inventory(WORK / "thor" / "overlay_nvfp4", WORK / "thor" / "A192"),
            "gguf": gguf_inventory(Path(a.gguf))}
    for k, sub in (("gguf_dspark_bytes", WORK / "s09" / "dspark2"), ("gguf_mmproj_bytes", WORK / "s09" / "mmproj")):
        fs = sorted(sub.glob("*.gguf"))
        meas[k] = sum(f.stat().st_size for f in fs)
    meas["verified"] = verify(meas["teacher"], meas["thor"], meas["gguf"])
    assert meas["thor"]["by_category"]["routed_experts"] == A192_EXPERT_BYTES
    meas["verified"].append("thor A192: routed expert bytes == A192_EXPERT_BYTES (the iso-byte line)")
    meas["levels"] = {k: {"bytes_per_expert": level_bytes(k), "bpw": round(8 * level_bytes(k) / PARAMS_PER_EXPERT, 4),
                          "runtimes": list(level_runtimes(k)), "pair": LEVELS[k]} for k in LEVELS}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(meas, indent=1, default=list))
    print(json.dumps({k: meas[k] for k in ("verified",)}, indent=1))
    return meas


def design_points(meas: dict, *, runtime: str, budget: str, envelope_gib: float, reserve_gib: float,
                  overlay: bool, drafter: bool, vision: bool, kv: str,
                  counts=(384, 320, 288, 256, 224, 192)) -> dict:
    fixed = fixed_terms(meas, runtime, overlay=overlay, drafter=drafter, vision=vision, kv=kv,
                        reserve_gib=reserve_gib)
    B = iso_budget_a192() if budget == "a192" else int(envelope_gib * GiB) - fixed["total"]
    pts = []
    for n in counts:
        u = uniform_point(n, B, runtime)
        if u["fits"]:
            u["envelope"] = envelope_check(fixed, u["used_bytes"], envelope_gib)
        pts.append(u)
    return {"config": {"runtime": runtime, "budget": budget, "envelope_gib": envelope_gib, "reserve_gib": reserve_gib,
                       "overlay": overlay, "drafter": drafter, "vision": vision, "kv": kv},
            "fixed": fixed, "budget_bytes": B, "uniform": pts}


def cmd_points(a) -> None:
    meas = json.loads(Path(a.budget_json).read_text())
    res = design_points(meas, runtime=a.runtime, budget=a.budget, envelope_gib=a.envelope_gib,
                        reserve_gib=a.reserve_gib, overlay=a.overlay, drafter=a.drafter, vision=a.vision, kv=a.kv)
    f = res["fixed"]
    print(f"runtime {a.runtime}  budget {a.budget} = {res['budget_bytes']:,} B ({res['budget_bytes']/GiB:.3f} GiB experts+router)"
          f"  fixed {f['total']/GiB:.2f} GiB (dense {f['dense_path']/GiB:.2f}, drafter {f['dspark_drafter']/GiB:.2f}, "
          f"vision {f['vision']/GiB:.2f}, kv/state {f['kv_state_1m']/GiB:.2f}, reserve {f['runtime_reserve']/GiB:.2f})")
    for u in res["uniform"]:
        if not u["fits"]:
            print(f"  {u['n_keep']:3d}E  max {u['max_bpw_continuous']:.3f} bpw: no {a.runtime} level fits")
            continue
        e = u["envelope"]
        print(f"  {u['n_keep']:3d}E  max {u['max_bpw_continuous']:.3f} -> {u['layers_hi']:2d}L {u['hi']} + "
              f"{N_LAYERS - u['layers_hi']:2d}L {u['lo']} = {u['avg_bpw']:.3f} bpw  experts {u['expert_bytes']:,} B "
              f"({u['expert_bytes']/GiB:.2f} GiB)  decode-exp {u['decode_expert_bytes_per_token']/1e9:.3f} GB/tok  "
              f"resident {e['resident_total']/GiB:.2f} / {a.envelope_gib} GiB (margin {e['margin']/GiB:+.2f})")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("measure")
    m.add_argument("--teacher", default=str(TEACHER))
    m.add_argument("--gguf", default=str(GGUF_L3))
    m.add_argument("--out", default=str(REPO / "ops" / "isobyte" / "out" / "budget.json"))
    p = sp.add_parser("points")
    p.add_argument("--budget-json", default=str(REPO / "ops" / "isobyte" / "out" / "budget.json"))
    p.add_argument("--runtime", choices=("cuda", "gguf"), default="cuda")
    p.add_argument("--budget", choices=("a192", "envelope"), default="a192",
                   help="a192: iso-byte to the shipped A192 experts+router; envelope: everything the envelope allows")
    p.add_argument("--envelope-gib", type=float, default=117.0, help="idle MemAvailable on this Thor (115-118 measured)")
    p.add_argument("--reserve-gib", type=float, default=8.0)
    p.add_argument("--overlay", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--drafter", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--vision", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--kv", choices=tuple(KV_STATE), default="measured")
    p.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    {"measure": cmd_measure, "points": cmd_points}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
