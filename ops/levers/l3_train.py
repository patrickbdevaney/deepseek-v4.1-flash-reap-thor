#!/usr/bin/env python3
"""Lever 3 option A trainer (FP-3 DRAFT, nothing registered): RMSNorm gains only, every weight frozen.

STUDENT  U312 exactly as l3_fidelity serves it: routed experts from the KU312 thor_pools via
         l3_thor_d2.layer_experts (D2 dequant on cuda), dense Linears from the GPTQ NVFP4 overlay
         $W/thor/overlay_nvfp4_gptq (replay.Overlay), fake-quantized activations. Trainable: every RMSNorm
         gain the engine already serves (attn_norm, ffn_norm, q/kv norms inside attn, ... = every module whose
         class name ends in "RMSNorm", per layer) + the final norm. Nothing else gets grad.
LOSS     forward KL(p_T || p_S) with p_T = teacher top-32 RENORMALISED over its 32 ids (cached, no teacher at
         train time) and log p_S = the student's FULL log-softmax gathered at those ids:
             KL = sum_k p_T,k (log p_T,k - log p_S,k),  p_T,k = exp(lp_k - logsumexp(lp_1..32))
         (replay.unit_head's kl32 uses the un-renormalised top-32 mass; the gate metric stays kl32 as defined
         there, the training loss is the renormalised one: it is a proper KL on the 32-id support.)
STEP     64k tokens (--step-tokens), held-in L3 stream rows; one optimizer step (Adam on the gains) per step.

LAYER-MAJOR TWO-PASS BACKWARD (why and how)
  With frozen weights and per-layer streaming only one layer's dequantized weights live at a time, so a
  monolithic autograd graph over 40 layers is impossible. d loss / d gain_L needs the backward through layers
  L+1..N (the residual stream AND the cross-layer attention state: s03.sources_for -- a layer can read the
  compressed KV / index keys published by an earlier layer). The chain rule is applied layer by layer:

  pass 1 (forward, no grad)  for L = 0..N-1: dequantize layer L (experts + overlay), push the whole step's
            rows through it, keep the boundary input x_L (h [T,HC,dim] bf16 + pre_mix [T,HC] f32) for every
            L in the checkpoint set K = {0, k, 2k, ...}, and every published state (kv/ik: differentiable,
            topk/cand: integer, no grad) until its last consumer. Free the layer.
  head      x_N -> final hc_pre + final norm (gain g_f trainable) + head -> loss; autograd gives
            gbar_N = dL/dx_N and dL/dg_f.
  pass 2 (reverse, segment by segment)  for each segment [s, e) of K in reverse:
            recompute x_{s+1..e-1} from the saved x_s (dequantize each layer again, no grad; the k-1 layers
            of one segment are held at once), then for L = e-1 .. s:
               dequantize layer L again; x = x_L.detach().requires_grad_(); consumed differentiable states
               likewise as leaves; out, published = layer_L(x, consumed) WITH grad (norm gains are the only
               params with requires_grad); torch.autograd.backward([out, *published], [gbar_{L+1}, *gs_L])
               where gs_L = gradient accumulated into layer L's published states by its consumers (all of
               which are > L, so already processed); gbar_L = x.grad; consumed_state.grad is ADDED to its
               producer's gs buffer. Gain grads accumulate in .grad. Free the layer.
  Exactness: this is the chain rule with the same forward arithmetic recomputed, so it equals a monolithic
  backward up to recompute determinism (selftest `twopass` asserts equality on a toy 3-layer model with a
  cross-layer state, k in {1, 2, 3}). Weight reads per step: 1 (pass 1) + (k-1)/k (recompute) + 1 (backward).
  Activation storage: |K| + k boundaries of T*(HC*dim*2 + HC*4) bytes + states; printed by `plan`, and k is
  the smallest value whose storage fits --act-budget-gib (64k tok: 2.68 GB per boundary; k=1 would be 110 GB).

NON-DIFFERENTIABLE PIECES (handled here, not in ops/lib): the fp8 activation fake-quant is a rounding op, so the
trainer installs a straight-through version (forward value identical, gradient identity) into its own process;
tilelang kernels have no backward, so the grad pass uses kernels="torch" (OPEN: torch-vs-tilelang forward
agreement must be checked on 1 layer in the first GPU slot, as l3_fidelity check 2 did for tilelang).

EARLY STOP  held-in KL (fixed held-in eval rows, disjoint from the training rows) is evaluated every
--eval-every steps; stop when it fails to improve (by > --min-delta) for --patience consecutive evaluations
(default 2) or when --budget-tokens (default 300k) are consumed or the 24 h cap is hit; the gains kept are
the BEST evaluation's. CHECKPOINTS  $W/lever3/train/step<NNNN>.safetensors after every step + best.safetensors,
tensor names = the KU312 build names of the norm gains (layers.<L>.<module path>.weight, norm.weight) so
they can be swapped into the engine checkpoint and the GGUF (name map verified by `names` against the build).

usage: l3_train.py selftest            CPU only, synthetic tensors
       l3_train.py plan  [--step-tokens N] [--act-budget-gib G]     prints storage sizes, chooses k
       l3_train.py train [...]          GPU (gpuq lane, no engine resident) -- DRAFT, never run
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

REPO = Path(__file__).resolve().parents[2]
HC, DIM, N_LAYERS = 4, 5120, 40          # ops/s03_saliency CFG (hc_mult, dim, n_layers); asserted in train
BYTES_PER_TOK_BOUNDARY = HC * DIM * 2 + HC * 4


# ============================================================================ loss
def kl_top32(student_logits, t_lp, t_id):
    """forward KL(p_T renormalised top-32 || p_S) per token. student_logits [n,V] (any float), t_lp [n,32]
    teacher log-probs (full-vocab, as cached), t_id [n,32] int64. Returns [n] in >= float32."""
    import torch
    dt = torch.promote_types(student_logits.dtype, torch.float32)       # >= fp32 (fp64 in the selftest)
    lt = t_lp.to(dt) - torch.logsumexp(t_lp.to(dt), -1, keepdim=True)
    ls = student_logits.to(dt).log_softmax(-1).gather(1, t_id)
    return (lt.exp() * (lt - ls)).sum(-1)


# ============================================================================ STE fake-quant
def ste(fq):
    """wrap a fake-quant fn so forward is fq(x) exactly and backward is identity"""
    def f(x):
        y = fq(x.detach())
        return x + (y - x).detach() if x.requires_grad else y
    return f


# ============================================================================ generic two-pass engine
class Store:
    """boundary activations on 'cuda' | 'host' (pinned) | 'cpu' (selftest). Bytes are counted.
    codec (optional): object with enc(t) -> tuple of tensors and dec(parts) -> t, applied on put/get (XCodec keeps
    the packed f32 x as h bf16 + pre_mix f32, so a boundary costs BYTES_PER_TOK_BOUNDARY, not 2x)."""

    def __init__(self, where: str, codec=None):
        self.where, self.d, self.nbytes, self.codec = where, {}, 0, codec

    def put(self, key, t):
        parts = self.codec.enc(t.detach()) if self.codec is not None else (t,)
        if self.where == "host":
            parts = tuple(q.detach().to("cpu").pin_memory() for q in parts)
        else:
            parts = tuple(q.detach().clone() for q in parts)
        self.d[key] = parts
        self.nbytes += sum(q.numel() * q.element_size() for q in parts)

    def get(self, key, device):
        parts = tuple(q.to(device, non_blocking=True) for q in self.d[key])
        return self.codec.dec(parts) if self.codec is not None else parts[0]

    def drop(self, key):
        parts = self.d.pop(key, None)
        if parts is not None:
            self.nbytes -= sum(q.numel() * q.element_size() for q in parts)


# ============================================================================ flatten helpers (U312 adapter <-> engine)
# The engine moves ONE tensor x and ONE tensor per (state kind, producer layer). The replay layer works on
# x = (h [1,T,HC,dim] bf16, pre_mix [1,T,HC] f32) and per-ROW states of different lengths (kv/ik: n_r // ratio rows,
# topk: n_r rows, cand: tensor or None). Both are flattened here; all ops are views/cat/casts, so gradients pass.
def pack_x(h, pm):
    """(h [...,HC,dim] bf16, pm [...,HC] f32) -> [...,HC,dim+1] f32 (bf16 -> f32 is exact)"""
    import torch
    return torch.cat([h.float(), pm.float().unsqueeze(-1)], -1)


def unpack_x(x, h_dtype):
    """inverse of pack_x; exact when h came from h_dtype (it always does: the block emits bf16 h)"""
    return x[..., :-1].to(h_dtype), x[..., -1]


class XCodec:
    """Store codec for pack_x tensors: keep h in its native dtype (exact) and pre_mix in f32."""

    def __init__(self, h_dtype):
        self.h_dtype = h_dtype

    def enc(self, x):
        h, pm = unpack_x(x, self.h_dtype)
        return h.contiguous(), pm.contiguous()

    def dec(self, parts):
        return pack_x(*parts)


def pack_rows(ts):
    """list of per-row tensors (same dtype) or None -> (flat 1-D tensor, meta = per-row shape or None)"""
    import torch
    meta = [None if t is None else tuple(t.shape) for t in ts]
    live = [t.reshape(-1) for t in ts if t is not None]
    flat = torch.cat(live) if live else torch.zeros(0, dtype=torch.uint8)
    return flat, meta


def unpack_rows(flat, meta):
    """inverse of pack_rows: views into flat (gradients flow back into flat)"""
    out, o = [], 0
    for shp in meta:
        if shp is None:
            out.append(None)
            continue
        n = math.prod(shp)
        out.append(flat[o:o + n].view(shp))
        o += n
    assert o == flat.numel(), f"pack_rows meta covers {o} of {flat.numel()} elements"
    return out


def ste_inplace(fn, inplace_pos: int):
    """wrap a reference in-place fake-quant (kernel.act_quant: inplace is positional arg 4 -> pos 3 after x;
    kernel.fp4_act_quant: positional arg 2 -> pos 1). With grad on, the rounding is applied to x's VALUES under
    no_grad (exact same numbers as the reference), so autograd sees an identity: straight-through. Without grad
    (pass 1, recompute) it is the reference call unchanged. If an op saved x for backward, the version-counter
    bump makes backward raise instead of silently using rounded values."""
    def f(x, *a, **kw):
        import torch
        inplace = kw.get("inplace", a[inplace_pos] if len(a) > inplace_pos else False)
        if not (inplace and torch.is_grad_enabled() and x.requires_grad):
            return fn(x, *a, **kw)
        y = x.detach().clone()
        fn(y, *a, **kw)
        with torch.no_grad():
            x.copy_(y)
        return x
    return f


def two_pass_backward(model, x0, head_loss, k: int, store: Store, device="cpu"):
    """model: .n_layers; .layer(L) -> context manager yielding fn(x, consumed: dict) -> (y, published: dict)
    (weights dequantized on enter, freed on exit; only norm gains require grad);
    .sources(L) -> {kind: src layer} consumed; .published(L) -> [kind] (differentiable kinds only are given
    grads; integer tensors are passed through). head_loss(xN) -> scalar loss (may hold trainable params).
    Accumulates .grad on all trainable params, returns (loss value, stats)."""
    import torch
    N = model.n_layers
    K = list(range(0, N, k))
    states, last_use = {}, {}
    for L in range(N):
        for kind, src in model.sources(L).items():
            last_use[(kind, src)] = max(L, last_use.get((kind, src), -1))
    peak = 0
    # ---- pass 1
    x = x0
    with torch.no_grad():
        for L in range(N):
            if L in K:
                store.put(("x", L), x)
            with model.layer(L) as f:
                x, pub = f(x, {kd: states[(kd, s)] for kd, s in model.sources(L).items()})
            for kd, t in pub.items():
                if (kd, L) in last_use:
                    states[(kd, L)] = t
            peak = max(peak, store.nbytes)
    # ---- head
    xN = x.detach().requires_grad_(True)
    loss = head_loss(xN)
    loss.backward()
    gbar = xN.grad
    gs = {}                                                     # (kind, src) -> accumulated grad
    # ---- pass 2
    for si in range(len(K) - 1, -1, -1):
        s, e = K[si], (K[si + 1] if si + 1 < len(K) else N)
        xs = {s: store.get(("x", s), device)}
        with torch.no_grad():
            for L in range(s, e - 1):
                with model.layer(L) as f:
                    xs[L + 1], _ = f(xs[L], {kd: states[(kd, sr)] for kd, sr in model.sources(L).items()})
        seg_bytes = sum(t.numel() * t.element_size() for t in xs.values())
        peak = max(peak, store.nbytes + seg_bytes)
        for L in range(e - 1, s - 1, -1):
            with model.layer(L) as f:
                xi = xs.pop(L).detach().requires_grad_(True)
                cons = {}
                for kd, sr in model.sources(L).items():
                    t = states[(kd, sr)]
                    cons[kd] = t.detach().requires_grad_(True) if t.is_floating_point() else t
                with torch.enable_grad():
                    y, pub = f(xi, cons)
                outs, grads = [y], [gbar]
                for kd, t in pub.items():
                    g = gs.pop((kd, L), None)
                    if g is not None and t.is_floating_point():
                        outs.append(t); grads.append(g)
                torch.autograd.backward(outs, grads)
                gbar = xi.grad
                for kd, sr in model.sources(L).items():
                    if cons[kd].is_floating_point() and cons[kd].grad is not None:
                        gs[(kd, sr)] = gs[(kd, sr)] + cons[kd].grad if (kd, sr) in gs else cons[kd].grad
            for kd in model.published(L):
                if last_use.get((kd, L), N) >= L:
                    states.pop((kd, L), None)
        store.drop(("x", s))
    assert not gs, f"unconsumed state grads {list(gs)}"
    return float(loss.detach()), {"peak_act_bytes": peak, "K": K}


def choose_k(T: int, budget_bytes: int, n_layers: int = N_LAYERS, state_bytes: int = 0) -> tuple[int, int]:
    """smallest k with (ceil(N/k) + k) boundaries + states <= budget -> (k, bytes)"""
    b = T * BYTES_PER_TOK_BOUNDARY
    best = None
    for k in range(1, n_layers + 1):
        need = (math.ceil(n_layers / k) + k) * b + state_bytes
        if need <= budget_bytes:
            return k, need
        if best is None or need < best[1]:
            best = (k, need)
    return best


# ============================================================================ early stop
class EarlyStop:
    """stop when held-in KL fails to improve by > min_delta for `patience` consecutive evaluations"""

    def __init__(self, patience: int = 2, min_delta: float = 0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.best_step, self.bad, self.history = math.inf, None, 0, []

    def update(self, step: int, kl: float) -> bool:
        """returns True when training must stop"""
        self.history.append((step, kl))
        if kl < self.best - self.min_delta:
            self.best, self.best_step, self.bad = kl, step, 0
        else:
            self.bad += 1
        return self.bad >= self.patience


# ============================================================================ checkpoint names
def norm_param_names(blk_named_params, L: int) -> dict:
    """{param tensor in block: KU312 build name}. Every *RMSNorm module's weight inside layer L."""
    return {p: f"layers.{L}.{n}" for n, p in blk_named_params}


def save_gains(path: Path, gains: dict) -> None:
    """gains: {build tensor name: torch tensor} -> safetensors (fp32, the engine's norm dtype is checked at swap)"""
    from safetensors.torch import save_file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file({k: v.detach().float().cpu().contiguous() for k, v in gains.items()}, str(tmp))
    os.replace(tmp, path)


# ============================================================================ real model adapter (GPU, DRAFT)
class U312Layers:
    """Adapter of the generic engine to the replay machinery (l3_fidelity's student). DRAFT: GPU-untested.
    One step = the concatenated rows of the step (local offsets as replay.Run); engine x = pack_x(h [1,T,HC,dim],
    pre_mix) and engine states = pack_rows over the step's rows (row order = run.rows). Pair with
    Store(where, XCodec(torch.bfloat16)) and a head_loss that calls unpack_x first.
    Uses kernels='torch' so the attention has a backward; activation fake-quant is replaced by ste() (Linears)
    and ste_inplace() (the reference's in-place act_quant / fp4_act_quant on q, k, kv, latent, o)."""

    CACHE_BUFFERS = ("compress_kv_cache", "window_kv_cache", "k_cache", "kv_state", "score_state")

    def __init__(self, run, build: Path, overlay: Path, gains: dict, token_chunk: int = 8192):
        import torch
        from ops.lib import replay
        sys.path.insert(1, str(REPO / "ops" / "levers"))
        import l3_fidelity
        l3_fidelity.install()                                   # thor_pools arm
        replay.fake_act_quant = ste(replay.fake_act_quant)      # this process only
        self.R, self.run, self.build, self.overlay, self.gains = replay, run, build, overlay, gains
        self.M = replay.load_reference("torch", token_chunk)
        replay.install_fq_linear(self.M)
        # model.py bound these names at import (`from kernel import ...`): patch the module globals
        self.M.act_quant = ste_inplace(self.M.act_quant, 3)
        self.M.fp4_act_quant = ste_inplace(self.M.fp4_act_quant, 1)
        self.s03 = replay.s03mod()
        # Engram rows (layers 1/14) and the teacher top-32 are read by GLOBAL row offset from s03.D, which is fixed at
        # import by V41_S1: every row of a step must come from that one S1 stream (on- and off-policy rows packed
        # into the same corpus by l3_onpolicy pack; mixing s03 dirs in one process would read the wrong rows).
        assert self.s03.S1, "set V41_S1=<lever-3 stream tag> before import (Engram rows / teacher by row offset)"
        assert run.C is not None and self.s03.D == Path(self.s03.env.WORK) / "s1" / f"s03_{self.s03.S1}", self.s03.D
        for L_ in self.s03.ENGRAM_LAYERS:
            for nm in ("vals", "scales"):
                f_ = self.s03.D / "engram" / f"L{L_}_{nm}.npy"
                assert f_.exists(), f"missing {f_}: run the s03 teacher pass (hash + engram units) on the stream"
        self.n_layers = self.s03.N_LAYERS
        self.chunk = token_chunk
        self.meta = {}                                          # (kind, producer L) -> pack_rows meta
        self.torch = torch

    def sources(self, L):
        return self.s03.sources_for(L)

    def published(self, L):
        return self.s03.published_by(L)

    def _set_meta(self, key, meta):
        old = self.meta.get(key)
        assert old is None or old == meta, f"state {key} row shapes changed between passes: {old} vs {meta}"
        self.meta[key] = meta

    def layer(self, L):
        R, torch, outer = self.R, self.torch, self

        class Ctx:
            def __enter__(self):
                self.blk, args = R.build_layer(outer.M, L, outer.run.C.max_len, skip_routed=True)
                arm = outer.run.arms[0]
                al = R.arm_layer_for(outer.M, args, outer.run, arm, L)
                R.configure(self.blk, al)
                self.ov = R.Overlay(self.blk, outer.overlay, L)
                for n, p in self.blk.named_parameters():
                    p.requires_grad_(False)
                for n, mod in self.blk.named_modules():
                    if type(mod).__name__.endswith("RMSNorm"):
                        key = f"layers.{L}.{n}.weight"
                        mod.weight.data.copy_(outer.gains[key].to(mod.weight.dtype))
                        mod.weight.requires_grad_(True)
                        self.names = getattr(self, "names", {}) | {key: mod.weight}
                return self.fwd

            def fwd(self, x, cons):
                # replay.unit_layer sets torch's default device to cuda after build_layer; the reference's
                # index helpers (get_window_topk_idxs, torch.arange in the indexer) build tensors on the
                # default device, so without this they land on the CPU and the topk cat fails (FD check
                # crash 12-07 01:36). Scoped here so the head / pack code keeps its explicit devices.
                with torch.device("cuda"):
                    return self._fwd(x, cons)

            def _fwd(self, x, cons):
                h, pm = unpack_x(x, torch.bfloat16)
                rows = outer.run.rows
                src = outer.sources(L)
                per = {kd: unpack_rows(t, outer.meta[(kd, src[kd])]) for kd, t in cons.items()}
                ys, pms, grabbed = [], [], {kd: [] for kd in outer.published(L)}
                for i, r in enumerate(rows):
                    s = outer.run.loc[r]
                    outer._reset_caches(self.blk)
                    for kd in cons:
                        outer._install(kd, per[kd][i])
                    im = R.image_mask(outer.run, r)
                    hi = h[:, s]
                    if self.blk.engram is not None:                      # as replay.forward_row (layers 1, 14)
                        hi = outer.s03.run_engram(self.blk, hi, L, outer.run.gsl(r), im, outer.chunk)
                    y, fp = self.blk(hi, 0, pm[:, s], im)
                    ys.append(y); pms.append(fp)
                    for kd in grabbed:
                        grabbed[kd].append(outer._grab(self.blk, kd, s.stop - s.start))
                pubs = {}
                for kd, lst in grabbed.items():
                    flat, meta = pack_rows(lst)
                    outer._set_meta((kd, L), meta)
                    pubs[kd] = flat.to(h.device)
                return pack_x(torch.cat(ys, 1), torch.cat(pms, 1)), pubs

            def __exit__(self, *e):
                for key, w in getattr(self, "names", {}).items():     # grads -> master gains
                    g = outer.gains[key]
                    if w.grad is not None:
                        g.grad = w.grad.float() if g.grad is None else g.grad + w.grad.float()
                self.ov.restore()
                del self.blk
                torch.cuda.empty_cache()
        return Ctx()

    def _reset_caches(self, blk):
        """fresh storage (same VALUES) for every per-forward cache buffer before each row: the reference writes
        compressed KV / index keys / window KV in place into module buffers, so with grad on, row r+1 would
        overwrite tensors row r's graph saved (version-counter error) and alias the published states."""
        for mod in blk.modules():
            for name in self.CACHE_BUFFERS:
                b = mod._buffers.get(name)
                if b is not None:
                    mod._buffers[name] = b.detach().clone()

    def _install(self, kd, t):
        """live-tensor version of replay.install_states for ONE row (t: [n//r, D] bf16 for kv/ik, [n, topk] int
        for topk, tensor or None for cand); kv/ik keep their autograd link to the engine's leaf"""
        sa = self.M.shared_attn
        if kd == "kv":
            sa.compress_kv = t[None]
        elif kd == "ik":
            sa.index_k = t[None]
        elif kd == "topk":
            sa.topk_idxs = t[None]
        elif kd == "cand":
            sa.candidate_bits = None if t is None else t[None]
        else:
            raise KeyError(kd)

    def _grab(self, blk, kd, n):
        """live-tensor version of s03.grab_state: same slices, .clone() instead of .cpu().numpy() (clone keeps the
        graph and detaches the storage from the buffer the next row overwrites)"""
        r = self.s03.CFG["compress_ratios"][blk.layer_id]
        sa = self.M.shared_attn
        if kd == "kv":
            return blk.attn.compress_kv_cache[0, : n // r].clone()
        if kd == "ik":
            return blk.attn.indexer.k_cache[0, : n // r].clone()
        if kd == "topk":
            return sa.topk_idxs[0].clone()
        if kd == "cand":
            return None if sa.candidate_bits is None else sa.candidate_bits[0].clone()
        raise KeyError(kd)


class U312Head:
    """head_loss for U312Layers: unpack_x -> pre_mix hc merge -> final RMSNorm (trainable gain) -> head -> top-32 KL.
    Numerics mirror replay.unit_head (the gate's kl32): h = sum(pm * x) rounded to bf16, hn = (g * rmsnorm(h))
    rounded to bf16, logits = hn.float() @ W.T in fp32. Loss = mean over the step's tokens of kl_top32 (teacher top-32
    renormalised; the GATE metric stays unit_head's raw kl32). Chunks of `chunk` tokens under torch checkpoint, so only
    one chunk's [chunk, V] logits are alive in forward or backward. t_lp/t_id: [N_global, 32] arrays indexed by
    run.gsl(r); x rows are in run.rows order at run.loc[r] (as U312Layers). Tokens with mask False are skipped
    (e.g. prompt tokens of an on-policy row)."""

    def __init__(self, gains: dict, W, t_lp, t_id, rows, loc, gsl, eps: float, chunk: int = 1024, mask=None):
        self.g, self.W, self.t_lp, self.t_id = gains["norm.weight"], W, t_lp, t_id
        self.rows, self.loc, self.gsl, self.eps, self.chunk, self.mask = rows, loc, gsl, eps, chunk, mask

    def _chunk_loss(self, x, g, tl, ti, keep):
        import torch
        h, pm = unpack_x(x, torch.bfloat16)                    # x [n, HC, dim+1] -> h [n,HC,dim] bf16, pm [n,HC]
        hm = torch.sum(pm.unsqueeze(-1) * h.float(), dim=1).to(torch.bfloat16)
        hf = hm.float()
        hn = (g.float() * (hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + self.eps))).to(torch.bfloat16)
        logits = torch.nn.functional.linear(hn.float(), self.W)
        return (kl_top32(logits, tl, ti) * keep).sum()

    def __call__(self, xN):
        import numpy as np
        import torch
        from torch.utils.checkpoint import checkpoint
        dev = xN.device
        tot, cnt = xN.new_zeros((), dtype=torch.float32), 0
        for r in self.rows:
            s, gs = self.loc[r], self.gsl(r)
            n = s.stop - s.start
            for c0 in range(0, n, self.chunk):
                c1 = min(n, c0 + self.chunk)
                keep = (torch.ones(c1 - c0, device=dev, dtype=torch.float32) if self.mask is None else
                        torch.from_numpy(np.ascontiguousarray(self.mask[gs.start + c0:gs.start + c1])).to(dev).float())
                k = int(keep.sum())
                if k == 0:
                    continue
                ti = torch.from_numpy(np.ascontiguousarray(self.t_id[gs.start + c0:gs.start + c1]).astype(np.int64)).to(dev)
                tl = torch.from_numpy(np.ascontiguousarray(self.t_lp[gs.start + c0:gs.start + c1])).to(dev).float()
                xc = xN[0, s.start + c0:s.start + c1]
                tot = tot + checkpoint(self._chunk_loss, xc, self.g, tl, ti, keep, use_reentrant=False)
                cnt += k
        return tot / max(cnt, 1)


# ============================================================================ commands
def cmd_plan(a):
    T = a.step_tokens
    k, need = choose_k(T, int(a.act_budget_gib * 2**30))
    b = T * BYTES_PER_TOK_BOUNDARY
    out = {"step_tokens": T, "boundary_gib": b / 2**30, "all_boundaries_gib": (N_LAYERS + 1) * b / 2**30,
           "k": k, "stored_boundaries": math.ceil(N_LAYERS / k), "segment_boundaries": k, "act_gib": need / 2**30,
           "weight_passes_per_step": 2 + (k - 1) / k, "budget_gib": a.act_budget_gib}
    print(json.dumps(out, indent=1))


def cmd_train(a):
    raise SystemExit("tick 168: the training driver is ops/levers/l3_train_run.py train (via ops/levers/l3_train.sh); "
                     "lever 3 REGISTERED SPRINT_LOG 2026-12-07 tick 168")


# ============================================================================ selftest (CPU, synthetic)
def selftest(a) -> bool:
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(2)
    ok = True

    # 1. KL gradient vs finite differences (float64)
    n, V = 5, 50
    z = torch.randn(n, V, dtype=torch.float64, requires_grad=True)
    tl = torch.randn(n, V, dtype=torch.float64).log_softmax(-1)
    tv, ti = tl.topk(32, -1)
    def lossf(zz):
        lt = tv - torch.logsumexp(tv, -1, keepdim=True)
        ls = zz.log_softmax(-1).gather(1, ti)
        return (lt.exp() * (lt - ls)).sum(-1).sum()
    lossf(z).backward()
    eps, maxerr = 1e-6, 0.0
    for _ in range(40):
        i, j = int(torch.randint(n, ())), int(torch.randint(V, ()))
        zp, zm = z.detach().clone(), z.detach().clone()
        zp[i, j] += eps; zm[i, j] -= eps
        fd = (lossf(zp) - lossf(zm)) / (2 * eps)
        maxerr = max(maxerr, abs(float(fd) - float(z.grad[i, j])))
    same = torch.allclose(kl_top32(z.detach(), tv, ti).sum(), lossf(z.detach()))
    nonneg = bool((kl_top32(z.detach(), tv, ti) >= -1e-12).all())
    r = maxerr < 1e-7 and same and nonneg
    print(f"[l3-train] selftest kl_grad {'PASS' if r else 'FAIL'} max|fd-autograd|={maxerr:.2e} "
          f"kl_top32==ref {same} kl>=0 {nonneg}", flush=True)
    ok &= r

    # 2. two-pass layer-major backward == monolithic autograd on a toy 3-layer model with a cross-layer state
    D, T, NL = 8, 6, 3
    class Toy:
        n_layers = NL
        def __init__(self):
            g = torch.Generator().manual_seed(1)
            self.W = [torch.randn(D, D, dtype=torch.float64, generator=g) / D ** .5 for _ in range(NL)]
            self.P = torch.randn(D, D, dtype=torch.float64, generator=g) / D ** .5
            self.gain = [torch.nn.Parameter(1 + 0.1 * torch.randn(D, dtype=torch.float64, generator=g))
                         for _ in range(NL)]
            self.loads = 0
        def sources(self, L):
            return {"kv": 0, "topk": 0} if L == 2 else {}
        def published(self, L):
            return ["kv", "topk"] if L == 0 else []
        def f(self, L, x, cons):
            n = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.gain[L]   # RMSNorm, trainable gain
            q = ste(lambda t: torch.round(t * 8) / 8)(n)                                      # STE fake-quant
            y = x + torch.tanh(q @ self.W[L])
            pub = {}
            if L == 0:
                pub = {"kv": n @ self.P, "topk": torch.argsort(n[:, 0])}
            if L == 2:
                y = y + 0.5 * torch.sigmoid(cons["kv"][cons["topk"]])                      # uses gathered state
            return y, pub
        def layer(self, L):
            toy = self
            class C:
                def __enter__(s):
                    toy.loads += 1
                    return lambda x, c: toy.f(L, x, c)
                def __exit__(s, *e):
                    pass
            return C()
    toy = Toy()
    x0 = torch.randn(T, D, dtype=torch.float64)
    Wh = torch.randn(D, 11, dtype=torch.float64)
    gf = torch.nn.Parameter(torch.ones(D, dtype=torch.float64))
    tlp = torch.randn(T, 11, dtype=torch.float64).log_softmax(-1)
    tv2, ti2 = tlp.topk(5, -1)
    def head(xN):
        hn = xN * torch.rsqrt(xN.square().mean(-1, keepdim=True) + 1e-6) * gf
        return kl_top32(hn @ Wh, tv2, ti2).double().mean()
    params = toy.gain + [gf]
    # monolithic
    x, st = x0, {}
    for L in range(NL):
        x, pub = toy.f(L, x, {kd: st[(kd, s)] for kd, s in toy.sources(L).items()})
        st.update({(kd, L): t for kd, t in pub.items()})
    lm = head(x); lm.backward()
    ref = [p.grad.clone() for p in params]
    res = []
    for k in (1, 2, 3):
        for p in params:
            p.grad = None
        toy.loads = 0
        st_ = Store("cpu")
        lt, info = two_pass_backward(toy, x0, head, k, st_)
        err = max(float((p.grad - g).abs().max()) for p, g in zip(params, ref))
        res.append((k, err, abs(lt - float(lm)), toy.loads, st_.nbytes))
    r = all(e < 1e-12 and dl < 1e-12 and nb == 0 for _, e, dl, _, nb in res)
    nz = all(float(g.abs().sum()) > 0 for g in ref[:1])   # layer-0 gain gets grad via the residual AND the state
    print(f"[l3-train] selftest twopass {'PASS' if r and nz else 'FAIL'} "
          + " ".join(f"k={k}:max|dg|={e:.1e},layer_loads={ld}" for k, e, _, ld, _ in res), flush=True)
    ok &= r and nz

    # 3. early stop
    es = EarlyStop(patience=2)
    seq = [1.0, 0.9, 0.95, 0.85, 0.86, 0.87]
    stops = [es.update(i, v) for i, v in enumerate(seq)]
    want = [False, False, False, False, False, True]
    r1 = stops == want and es.best == 0.85 and es.best_step == 3
    es2 = EarlyStop(patience=2, min_delta=0.01)
    r2 = [es2.update(i, v) for i, v in enumerate([1.0, 0.995, 0.993])] == [False, False, True]
    r = r1 and r2
    print(f"[l3-train] selftest early_stop {'PASS' if r else 'FAIL'} stops={stops[:6]} best={es.best}@{es.best_step}",
          flush=True)
    ok &= r

    # 4. activation planner + checkpoint names round trip
    k64, need = choose_k(65536, 40 * 2**30)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        gains = {"layers.0.attn_norm.weight": torch.ones(D), "norm.weight": torch.full((D,), 2.0)}
        save_gains(Path(td) / "s.safetensors", gains)
        from safetensors.torch import load_file
        back = load_file(str(Path(td) / "s.safetensors"))
        rt = set(back) == set(gains) and all(torch.equal(back[n], gains[n]) for n in gains)
    r = rt and k64 > 1 and need <= 40 * 2**30
    print(f"[l3-train] selftest plan_ckpt {'PASS' if r else 'FAIL'} 64k-step k={k64} act={need / 2**30:.1f} GiB "
          f"(all 41 boundaries {(41 * 65536 * BYTES_PER_TOK_BOUNDARY) / 2**30:.1f} GiB) safetensors_roundtrip={rt}",
          flush=True)
    ok &= r
    # 5. adapter flatten/unflatten: (h, pre_mix) <-> x, per-row states <-> flat, Store codec, in-place STE
    g = torch.Generator().manual_seed(2)
    Tn, hc, dm = 7, 2, 6
    h = torch.randn(1, Tn, hc, dm, generator=g).to(torch.bfloat16)
    pm = torch.randn(1, Tn, hc, generator=g)
    xp = pack_x(h, pm)
    h2, pm2 = unpack_x(xp, torch.bfloat16)
    rt_x = torch.equal(h2, h) and torch.equal(pm2, pm) and xp.dtype == torch.float32 and xp.shape == (1, Tn, hc, dm + 1)
    # gradient through unpack(pack(.)) is the identity on both parts
    hl = h.float().requires_grad_(True); pml = pm.clone().requires_grad_(True)
    wh, wp = torch.randn(1, Tn, hc, dm, generator=g), torch.randn(1, Tn, hc, generator=g)
    a_, b_ = unpack_x(pack_x(hl, pml), torch.float32)
    ((a_ * wh).sum() + (b_ * wp).sum()).backward()
    gr_x = torch.equal(hl.grad, wh) and torch.equal(pml.grad, wp)
    # store codec: exact round trip at bf16 + f32 bytes
    stc = Store("cpu", XCodec(torch.bfloat16))
    stc.put(("x", 0), xp)
    rt_store = torch.equal(stc.get(("x", 0), "cpu"), xp) and stc.nbytes == Tn * hc * (dm * 2 + 4)
    stc.drop(("x", 0))
    rt_store &= stc.nbytes == 0
    # per-row states: ragged float rows (kv-like, n_r // ratio rows), int rows (topk-like), None rows (cand)
    lens = [5, 0, 3]
    fl = [torch.randn(n_, 4, generator=g).to(torch.bfloat16) for n_ in lens]
    ints = [torch.randint(0, 9, (n_ * 2, 3), generator=g) for n_ in lens]
    cand = [None, torch.tensor([1, 0, 1], dtype=torch.uint8), None]
    ok_rows = True
    for rows_ in (fl, ints, cand, [None, None]):
        flat, meta = pack_rows(rows_)
        back = unpack_rows(flat, meta)
        ok_rows &= flat.dim() == 1 and len(back) == len(rows_) and all(
            (b is None and t is None) or (t is not None and torch.equal(b, t)) for b, t in zip(back, rows_))
    # grads into the flat leaf land on the right rows (what the engine's consumed-state leaf receives)
    flat, meta = pack_rows([t.float() for t in fl])
    leaf = flat.detach().requires_grad_(True)
    ws = [torch.randn(n_, 4, generator=g) for n_ in lens]
    sum((v * w).sum() for v, w in zip(unpack_rows(leaf, meta), ws)).backward()
    gr_rows = torch.equal(leaf.grad, torch.cat([w.reshape(-1) for w in ws]))
    # in-place fake-quant STE: values == reference in-place call, gradient == identity; no-grad path unchanged
    def fq_inplace(t, blk=2, inplace=False):
        assert inplace
        t.copy_(torch.round(t * 4) / 4)
        return t
    sq = ste_inplace(fq_inplace, 1)
    base = torch.randn(3, 5, dtype=torch.float64, generator=g)
    lf = base.clone().requires_grad_(True)
    k_ = lf * 1.7
    ref_v = torch.round(k_.detach() * 4) / 4
    out = sq(k_, 2, True)
    w5 = torch.randn(3, 5, dtype=torch.float64, generator=g)
    (out * w5).sum().backward()
    ste_ok = torch.equal(out.detach(), ref_v) and torch.allclose(lf.grad, 1.7 * w5)
    with torch.no_grad():
        k2 = base * 1.7
        ste_ok &= torch.equal(sq(k2, 2, inplace=True), ref_v)
    r = rt_x and gr_x and rt_store and ok_rows and gr_rows and ste_ok
    print(f"[l3-train] selftest flatten {'PASS' if r else 'FAIL'} pack_x_roundtrip={rt_x} pack_x_grad={gr_x} "
          f"store_codec={rt_store} rows_roundtrip={ok_rows} rows_grad={gr_rows} ste_inplace={ste_ok}", flush=True)
    ok &= r
    # 6. U312Head: chunked+checkpointed loss/grads == one-shot reference (unit_head numerics), mask honoured
    import numpy as np
    hc6, dm6, V6, rows6, lens6 = 2, 8, 37, [4, 9], {4: 5, 9: 7}
    loc6, gsl6, off, goff = {}, {}, 0, 3
    for r_ in rows6:
        loc6[r_] = slice(off, off + lens6[r_]); gsl6[r_] = slice(goff, goff + lens6[r_])
        off += lens6[r_]; goff += lens6[r_] + 2
    Ng = goff
    W6 = torch.randn(V6, dm6, generator=g)
    tl6 = torch.randn(Ng, V6, generator=g).log_softmax(-1)
    tv6, ti6 = tl6.topk(5, -1)
    mask6 = np.ones(Ng, bool); mask6[gsl6[9].start + 1] = False; mask6[gsl6[4].start:gsl6[4].start + 2] = False
    gain6 = {"norm.weight": torch.nn.Parameter(1 + 0.1 * torch.randn(dm6, generator=g))}
    h6 = torch.randn(1, off, hc6, dm6, generator=g).to(torch.bfloat16)
    pm6 = torch.randn(1, off, hc6, generator=g)
    xN6 = pack_x(h6, pm6).requires_grad_(True)
    head6 = U312Head(gain6, W6, tv6.numpy(), ti6.numpy(), rows6, loc6, lambda r_: gsl6[r_], 1e-6, chunk=3,
                     mask=mask6)
    l6 = head6(xN6); l6.backward()
    ga, gx = gain6["norm.weight"].grad.clone(), xN6.grad.clone()
    gref = gain6["norm.weight"].detach().clone().requires_grad_(True)
    xr = pack_x(h6, pm6).requires_grad_(True)
    parts, cnt6 = [], 0
    for r_ in rows6:
        s_, gs_ = loc6[r_], gsl6[r_]
        hh, pp = unpack_x(xr[0, s_], torch.bfloat16)
        hm = torch.sum(pp.unsqueeze(-1) * hh.float(), dim=1).to(torch.bfloat16).float()
        hn = (gref * (hm * torch.rsqrt(hm.square().mean(-1, keepdim=True) + 1e-6))).to(torch.bfloat16)
        kk = torch.from_numpy(mask6[gs_]).float()
        parts.append((kl_top32(hn.float() @ W6.T, tv6[gs_], ti6[gs_]) * kk).sum()); cnt6 += int(kk.sum())
    lr6 = sum(parts) / cnt6; lr6.backward()
    r = (abs(float(l6) - float(lr6)) < 1e-5 and torch.allclose(ga, gref.grad, atol=1e-5)
         and torch.allclose(gx, xr.grad, atol=1e-6) and float(ga.abs().sum()) > 0
         and float(gx[0, loc6[4].start].abs().sum()) == 0.0)
    print(f"[l3-train] selftest head {'PASS' if r else 'FAIL'} loss {float(l6):.6f} vs ref {float(lr6):.6f} "
          f"max|dg| {float((ga - gref.grad).abs().max()):.1e} max|dx| {float((gx - xr.grad).abs().max()):.1e} "
          f"masked_token_grad0 {float(gx[0, loc6[4].start].abs().sum()) == 0.0}", flush=True)
    ok &= r
    print(f"[l3-train] selftest {'PASS' if ok else 'FAIL'}", flush=True)
    return bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "plan", "train"])
    ap.add_argument("--step-tokens", type=int, default=65536)
    ap.add_argument("--act-budget-gib", type=float, default=40.0)
    ap.add_argument("--act-store", choices=["cuda", "host"], default="cuda")
    ap.add_argument("--budget-tokens", type=int, default=300_000)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--min-delta", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--cap-hours", type=float, default=24.0)
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest(a) else 1)
    {"plan": cmd_plan, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
