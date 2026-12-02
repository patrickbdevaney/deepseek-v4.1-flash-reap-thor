"""F-phase arithmetic: parameter counts, training memory and throughput on one Jetson AGX Thor.

Every number in docs/domain/F_FINETUNE_DESIGN.md sections 2-4 is printed by this script. It reads
only small JSON files (the thor-v1 manifest and the teacher config), never weights.

    .venv/bin/python -m ops.ft.arith            # markdown tables
    .venv/bin/python -m ops.ft.arith --json     # the same numbers as JSON

Inputs that are MEASURED elsewhere and quoted here (change them if they move):
  PREFILL_TOK_S   580.7  v41_decode, 8,192-token prompt, NVFP4 overlay (cuda/README.md, P8)
  S03_LAYER_TOK_S 1416   s03 teacher layer-streamed torch forward, tokens/s PER LAYER (ops/logs/s03.log)
  USABLE_GIB      117    Thor envelope used by every plan in this repo
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

GIB = 2 ** 30
WORK = Path(os.environ.get("V41_WORK", Path.home() / "models/v41-work"))
BUILD = WORK / "thor/A192/thor.json"
CONFIG = Path.home() / "models/DeepSeek-V4.1-Flash-1017/config.json"

PREFILL_TOK_S = 580.7
S03_LAYER_TOK_S = 1416.0
USABLE_GIB = 117.0
RESERVE_GIB = 6.0          # kept free under memfence; serving runs with ~9 GiB left, training must not go lower
CTX_WORKSPACE_GIB = 2.5    # CUDA context, cuBLAS/CUTLASS workspaces, Engram arena, graph pools

DT = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "U8": 1, "I8": 1, "F16": 2}


def family(n: str) -> str:
    if n.startswith(("vision", "aligner", "image")):
        return "vision"
    if n.startswith("mtp"):
        return "drafter (mtp.*)"
    if ".ffn.experts." in n:
        return "routed experts (K-quant)"
    if "shared_experts" in n:
        return "shared expert"
    if ".attn." in n:
        return "attention (+indexer, compressor)"
    if "engram" in n:
        return "engram dense (gate, wkv)"
    if "ffn.gate" in n:
        return "router (gate.weight/bias/bias_vl)"
    if ".hc_" in n:
        return "hyper-connections"
    if n in ("embed.weight", "head.weight"):
        return n
    return "norms/other"


def build_families() -> dict:
    d = json.load(open(BUILD))
    fam: dict[str, dict] = {}
    for n, t in d["tensors"].items():
        p = 1
        for s in t["shape"]:
            p *= s
        b = 1
        for s in t["stored_shape"]:
            b *= s
        b *= DT[t["dtype"]]
        f = fam.setdefault(family(n), {"params": 0, "bytes": 0})
        f["bytes"] += b
        # quantized expert tensors list `shape` as the logical [E, out, in]; scales count as bytes only
        if not n.endswith((".scale", "_scale", "_scale_2")):
            f["params"] += p
    return {"families": fam, "expert_bytes": d["expert_bytes"], "expert_bpw": d["expert_bpw"],
            "n_routed": d["n_routed_experts"], "alloc": d["alloc"]}


def overlay_replaced_gib() -> tuple[float, float]:
    """(overlay GiB, GiB of thor-v1 FP8 tensors it replaces), from safetensors headers only."""
    import struct
    od = WORK / "thor/overlay_nvfp4"
    T = json.load(open(BUILD))["tensors"]
    ov = rep = 0
    for f in sorted(od.glob("L*.safetensors")):
        L = int(f.stem[1:])
        ov += f.stat().st_size
        with open(f, "rb") as fh:
            h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        for n in h:
            if n.endswith(".weight") and not n.startswith("__"):
                for suf in ("weight", "scale"):
                    t = T.get(f"layers.{L}.{n[:-len('weight')]}{suf}")
                    if t:
                        b = DT[t["dtype"]]
                        for s in t["stored_shape"]:
                            b *= s
                        rep += b
    return ov / GIB, rep / GIB


# --------------------------------------------------------------------------- trainable parameter sets
def lora_targets(cfg: dict) -> dict[str, list[tuple[int, int, int]]]:
    """name -> [(out, in, groups)] per layer. wo_a is block-diagonal over o_groups (one adapter per group)."""
    t = cfg["text_config"]
    D, QL, H, HD = t["hidden_size"], t["q_lora_rank"], t["num_attention_heads"], t["head_dim"]
    OG, OL = t["o_groups"], t["o_lora_rank"]
    I = t["moe_intermediate_size"]
    return {
        "attn.wq_a": [(QL, D, 1)],
        "attn.wq_b": [(H * HD, QL, 1)],
        "attn.wkv": [(HD, D, 1)],
        "attn.wo_a": [(OL, H * HD // OG, OG)],
        "attn.wo_b": [(D, OG * OL, 1)],
        "shared.w1": [(I, D, 1)],
        "shared.w3": [(I, D, 1)],
        "shared.w2": [(D, I, 1)],
    }


def lora_params(r: int, names: list[str], cfg: dict) -> int:
    L = cfg["text_config"]["num_hidden_layers"]
    T = lora_targets(cfg)
    return L * sum(g * r * (o + i) for n in names for (o, i, g) in T[n])


def dense_params(names: list[str], cfg: dict) -> int:
    L = cfg["text_config"]["num_hidden_layers"]
    T = lora_targets(cfg)
    return L * sum(g * o * i for n in names for (o, i, g) in T[n])


ATTN = ["attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b"]
ATTN_NO_KV = ["attn.wq_a", "attn.wq_b", "attn.wo_a", "attn.wo_b"]
SHARED = ["shared.w1", "shared.w3", "shared.w2"]


def trainable_sets(cfg: dict, n_keep: int) -> dict[str, int]:
    t = cfg["text_config"]
    L, D, V = t["num_hidden_layers"], t["hidden_size"], t["vocab_size"]
    router = L * n_keep * D
    norms = L * (2 * D + t["q_lora_rank"] + t["head_dim"])
    return {
        "routers (gate.weight, 40 x 192 x 5120)": router,
        "norms (attn/ffn/q/kv RMSNorm gains)": norms,
        "attention LoRA r=16 (wq_a,wq_b,wkv,wo_a[8 groups],wo_b)": lora_params(16, ATTN, cfg),
        "attention LoRA r=64": lora_params(64, ATTN, cfg),
        "shared-expert LoRA r=16 (w1,w3,w2)": lora_params(16, SHARED, cfg),
        "shared-expert LoRA r=64": lora_params(64, SHARED, cfg),
        "shared expert FULL (w1,w3,w2)": dense_params(SHARED, cfg),
        "attention FULL (5 projections)": dense_params(ATTN, cfg),
        "lm_head LoRA r=16": 16 * (V + D),
        "lm_head FULL": V * D,
        "embed FULL": V * D,
    }


# Bytes per trainable parameter: bf16 weight + bf16 grad + fp32 master + Adam m, v (fp32).
BYTES_PER_TRAINABLE = 2 + 2 + 4 + 4 + 4


# --------------------------------------------------------------------------- activations
def act_per_token(cfg: dict) -> dict[str, float]:
    """Bytes per TRAINED token (the window that gets a gradient), by component.

    The residual of V4.1 is a hyper-connection stream: hc_mult (4) copies of hidden 5120. A layer
    boundary checkpoint is therefore 4 x 5120 bf16 = 40 KiB/token, not 10 KiB as on a plain
    transformer -- the single largest activation term (the s04/s10 replay keeps exactly this per arm:
    replay.bytes_per_arm = T * (4*5120*2 + 4*4)).
    """
    t = cfg["text_config"]
    L, D, HC = t["num_hidden_layers"], t["hidden_size"], t["hc_mult"]
    H, HD = t["num_attention_heads"], t["head_dim"]
    ckpt = (HC * D * 2 + HC * 4)                       # one boundary: hc stream bf16 + pre_mix f32
    # One layer under recompute, the full-window tensors the sparse-attention backward needs at once:
    # q (after rope), o, dO -- each H*HD bf16. Everything token-local (projections, MoE, HC mixes) is
    # streamed in 1,024-token chunks and is a fixed buffer, counted in CTX_WORKSPACE.
    attn_live = 3 * H * HD * 2
    # Discrete routing decisions kept from the forward (non-differentiable, reused in recompute so the
    # recompute is bit-identical): indexer top-512 (int32) on every layer that reads a compressed cache.
    n_idx_layers = sum(1 for r in t["compress_ratios"][:L] if r)
    topk = n_idx_layers * t["index_topk"] * 4
    # Cross-layer KV sharing: layers reuse the compressed caches of sources {2,8,14,20}, so dKV for a source
    # accumulates over its readers until the source's own backward. Latent + accumulator, fp32, per source.
    srcs = t["kv_source_layer_ids"]
    ratio = {s: t["compress_ratios"][s] for s in srcs}
    dkv = sum(2 * HD * 4 / max(1, ratio[s]) for s in srcs)
    engram = 48 * 256                                  # gathered Engram rows (or re-read from NVMe)
    return {"layer-boundary checkpoints (40 x hc stream)": L * ckpt, "recompute live set (q, o, dO of one layer)": attn_live,
            "kept routing/indexer decisions": topk, "cross-layer dKV accumulators": dkv, "Engram rows": engram}


def prefix_state_per_token() -> float:
    """No-grad prefix: only the KV/indexer/compressor state the engine keeps. cuda/README: a 1M-token
    state is 1.66 GiB -> ~1.7 KB/token. This is what makes long agent contexts affordable."""
    return 1.66 * GIB / 2 ** 20


# --------------------------------------------------------------------------- budget
def memory_table(cfg: dict, fams: dict) -> dict:
    F = fams["families"]
    g = lambda k: F[k]["bytes"] / GIB
    frozen_fp8 = sum(g(k) for k in F if k not in ("vision", "drafter (mtp.*)"))
    # the overlay replaces exactly the FP8 tensors (and their scales) whose stems it carries
    ov, replaced = overlay_replaced_gib()
    frozen_ov = frozen_fp8 - replaced + ov
    out = {"frozen_fp8_gib": frozen_fp8, "frozen_overlay_gib": frozen_ov, "overlay_gib": ov, "overlay_replaces_gib": replaced}
    tr = trainable_sets(cfg, fams["n_routed"])
    rec = tr["routers (gate.weight, 40 x 192 x 5120)"] + tr["norms (attn/ffn/q/kv RMSNorm gains)"] + \
        tr["attention LoRA r=16 (wq_a,wq_b,wkv,wo_a[8 groups],wo_b)"] + tr["shared-expert LoRA r=16 (w1,w3,w2)"] + \
        tr["lm_head LoRA r=16"]
    out["recommended_trainable_params"] = rec
    out["recommended_trainable_gib"] = rec * BYTES_PER_TRAINABLE / GIB
    a = act_per_token(cfg)
    per_tok = sum(a.values())
    out["act_bytes_per_trained_token"] = per_tok
    out["act_components"] = a
    loss_chunk = 2 * 1024 * cfg["text_config"]["vocab_size"] * 4 / GIB       # logits + dlogits, 1,024-row chunks
    out["loss_chunk_gib"] = loss_chunk
    rows = []
    for W in (2048, 4096, 8192, 16384):
        for mode, frozen in (("FP8 dense", frozen_fp8), ("NVFP4 overlay", frozen_ov)):
            for ck in ("every layer, RAM", "sqrt (7 outer + 6 inner), RAM", "every layer, NVMe offload"):
                if ck.startswith("every layer, RAM"):
                    act = per_tok * W
                elif ck.startswith("sqrt"):
                    ckpt = a["layer-boundary checkpoints (40 x hc stream)"]
                    act = (per_tok - ckpt + ckpt * 13 / 40) * W
                else:  # boundaries streamed to NVMe, one layer's boundary + prefetch of the next in RAM
                    ckpt = a["layer-boundary checkpoints (40 x hc stream)"]
                    act = (per_tok - ckpt + ckpt * 3 / 40) * W
                total = frozen + CTX_WORKSPACE_GIB + out["recommended_trainable_gib"] + loss_chunk + act / GIB
                rows.append({"window": W, "dense": mode, "checkpointing": ck, "act_gib": act / GIB,
                             "total_gib": total, "free_gib": USABLE_GIB - total,
                             "fits": USABLE_GIB - total >= RESERVE_GIB})
    out["rows"] = rows
    return out


# --------------------------------------------------------------------------- throughput
def throughput() -> dict:
    """Training tokens/s per option from the measured forward rates.

    Frozen-base LoRA step = forward (1) + recompute (1, or 2 under sqrt checkpointing) + backward. The
    backward needs only dX = dY . W^T through every frozen matrix (no dW for frozen weights) plus tiny LoRA
    dW, so at EQUAL kernel efficiency it costs ~1.1 forwards (sparse-attention backward ~2x its forward,
    but attention is a small share of FLOPs). New backward kernels will not start at the forward's
    efficiency: the K-quant tiles are blocked along `in`, so dX contracts across the quant blocks and needs
    an MN-major (transposed) operand path. We carry a backward-efficiency factor e in {1.0, 0.5, 0.33}."""
    fwd = PREFILL_TOK_S
    torch_fwd = S03_LAYER_TOK_S / 40.0
    res = {}
    for name, f, recompute in (("(b) CUDA engine, every-layer ckpt", fwd, 1), ("(b) CUDA engine, sqrt ckpt", fwd, 2),
                               ("(a) PyTorch layer-streamed, dequant on the fly", torch_fwd, 1)):
        for e in (1.0, 0.5, 0.33):
            cost = 1 + recompute + 1.1 / e
            tps = f / cost
            res[f"{name}, backward eff {e}"] = {"tok_s": tps, "tok_48h": tps * 48 * 3600}
    # forward-only objectives (layer-local router fitting, logit banking): 1 forward + a tiny optimizer step
    res["(d-local) layer-local router fit, forward only"] = {"tok_s": fwd, "tok_48h": fwd * 48 * 3600}
    return res


def prefix_cost(prefix: int, window: int, train_tok_s: float) -> dict:
    """Wall time of one agent-turn sample: no-grad prefix at prefill speed + trained window."""
    t = prefix / PREFILL_TOK_S + window / train_tok_s
    return {"prefix": prefix, "window": window, "s_per_sample": t, "trained_tok_s": window / t}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(CONFIG))
    fams = build_families()
    mem = memory_table(cfg, fams)
    tr = trainable_sets(cfg, fams["n_routed"])
    thr = throughput()
    pre = [prefix_cost(p, w, s) for p in (0, 16384, 32768) for w in (2048, 4096) for s in (138.3, 69.1)]
    if a.json:
        print(json.dumps({"families": fams["families"], "trainable": tr, "memory": mem, "throughput": thr,
                          "prefix": pre}, indent=1, default=float))
        return
    print("## Families (A192 thor-v1 manifest)\n\n| family | params | GiB stored |\n|---|---:|---:|")
    for k, v in sorted(fams["families"].items(), key=lambda kv: -kv[1]["bytes"]):
        print(f"| {k} | {v['params'] / 1e9:.3f} B | {v['bytes'] / GIB:.3f} |")
    print(f"\nexpert bpw {fams['expert_bpw']}, overlay {mem['overlay_gib']:.2f} GiB")
    print("\n## Trainable sets\n\n| set | params | GiB with Adam (16 B/param) |\n|---|---:|---:|")
    for k, v in tr.items():
        print(f"| {k} | {v / 1e6:.1f} M | {v * BYTES_PER_TRAINABLE / GIB:.2f} |")
    print(f"\nrecommended set: {mem['recommended_trainable_params'] / 1e6:.1f} M params, "
          f"{mem['recommended_trainable_gib']:.2f} GiB")
    print(f"frozen resident: FP8 dense {mem['frozen_fp8_gib']:.2f} GiB, NVFP4 overlay {mem['frozen_overlay_gib']:.2f} GiB")
    print("\n## Activations per trained token\n")
    for k, v in mem["act_components"].items():
        print(f"- {k}: {v / 1024:.1f} KiB")
    print(f"- total {mem['act_bytes_per_trained_token'] / 2 ** 20:.3f} MiB/token; loss chunk {mem['loss_chunk_gib']:.2f} GiB; "
          f"no-grad prefix {prefix_state_per_token() / 1024:.2f} KiB/token")
    print("\n## Budget\n\n| window | dense | checkpointing | act GiB | total GiB | free of 117 | fits (>= 6 free) |\n"
          "|---:|---|---|---:|---:|---:|---|")
    for r in mem["rows"]:
        print(f"| {r['window']} | {r['dense']} | {r['checkpointing']} | {r['act_gib']:.1f} | {r['total_gib']:.1f} | "
              f"{r['free_gib']:.1f} | {'yes' if r['fits'] else 'NO'} |")
    print("\n## Throughput\n\n| option | trained tok/s | tokens / 48 h |\n|---|---:|---:|")
    for k, v in thr.items():
        print(f"| {k} | {v['tok_s']:.1f} | {v['tok_48h'] / 1e6:.1f} M |")
    print("\n## Agent-turn samples (no-grad prefix at prefill speed + trained window)\n\n"
          "| prefix | window | train tok/s | s/sample | trained tok/s effective |\n|---:|---:|---:|---:|---:|")
    for p, (pp, w, s) in zip(pre, [(p, w, s) for p in (0, 16384, 32768) for w in (2048, 4096) for s in (138.3, 69.1)]):
        print(f"| {pp} | {w} | {s} | {p['s_per_sample']:.1f} | {p['trained_tok_s']:.1f} |")


if __name__ == "__main__":
    main()
