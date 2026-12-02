"""F-phase objectives and the frozen-base building blocks, in PyTorch (CPU-testable, GPU-agnostic).

This is the semantic reference the F2 CUDA trainer is held to (the same role ops/lib/replay.py and
cuda/ref play for the forward). Nothing here loads model weights.

Contents
  route()                   the V4.1 router exactly as served (sqrtsoftplus; bias SELECTS, unbiased
                            scores WEIGHT; renormalise over the top-6; x1.5) over the 192 kept experts
  route_kd_loss()           F1a: student routing vs the teacher's banked routing restricted to the
                            keep-set (bank.Bank.route_target). Layer-local; a diagnostic/regulariser.
  topk_kd_loss()            F1b/F2: next-token KD against the banked teacher top-32. `kl32` is the
                            metric's exact definition (replay.unit_head); `tail=True` adds the
                            residual-bucket term so the student is also told how much mass lies
                            outside the 32 (top-k KD without it over-sharpens the student).
  FrozenQLinear             a frozen quantized linear whose backward returns ONLY dX = dY . W^T
                            (no dW, nothing stored but the packed bytes) -- the op the CUDA trainer
                            needs for every routed expert, shared expert and dense projection.
  LoRALinear                frozen base (any callable) + trainable low-rank B.A, PEFT init (B = 0).

Why the router gradient needs care: with noaux_tc the bias only selects, so it has ZERO gradient
(noaux-tc-router-formula), and gate.weight only gets gradient through the SELECTED experts' scores.
A global KD loss therefore cannot directly tell the router "pick expert j instead" -- it can only
re-weight the chosen six. route_kd_loss supplies the missing signal over all 192 experts (a soft
surrogate of the selection), and the bias is moved by the model's own load-balance rule, not by SGD.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

TOPK, ROUTE_SCALE = 6, 1.5


def _f32(t: torch.Tensor) -> torch.Tensor:
    """at least fp32 (bf16/fp16 -> fp32, fp64 stays fp64 so gradcheck is meaningful)"""
    return t.to(torch.promote_types(t.dtype, torch.float32))


# --------------------------------------------------------------------------- router
def route_scores(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """unbiased sqrtsoftplus scores [T, E] (fp32, as the reference Gate)."""
    return F.softplus(_f32(x) @ _f32(weight).t()).sqrt()


def route(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, topk: int = TOPK, scale: float = ROUTE_SCALE):
    """-> (weights [T, k], indices [T, k]) exactly as deepseek_v4_ref.Gate.forward for score_func sqrtsoftplus."""
    s = route_scores(x, weight)
    idx = (s + bias).topk(topk, dim=-1)[1]
    w = s.gather(1, idx)
    w = w / w.sum(-1, keepdim=True)
    return w * scale, idx


def route_kd_loss(x: torch.Tensor, weight: torch.Tensor, local_ids: torch.Tensor, q: torch.Tensor,
                  kept_mass: torch.Tensor, tau: float = 1.0, min_mass: float = 0.25) -> torch.Tensor:
    """Cross-entropy of the teacher's kept routing (q over local ids, sparse [T, 6]) under the student's
    soft routing distribution p = softmax(log s / tau) over all kept experts.

    tau = 1 makes p proportional to the sqrtsoftplus scores (the served weights are these scores
    renormalised over the chosen six). Tokens whose teacher routing kept < min_mass of its weight are
    skipped: there the teacher gives no usable target (its choice was pruned), which is exactly the
    case only the GLOBAL loss can resolve. Weighted by kept_mass."""
    logp = F.log_softmax(torch.log(route_scores(x, weight).clamp_min(1e-12)) / tau, dim=-1)
    ok = (kept_mass >= min_mass) & (local_ids >= 0).any(-1)
    li = local_ids.clamp_min(0)
    ce = -(q * logp.gather(1, li) * (local_ids >= 0)).sum(-1)
    wt = kept_mass * ok
    return (ce * wt).sum() / wt.sum().clamp_min(1e-9)


# --------------------------------------------------------------------------- next-token KD
def topk_kd_terms(logits: torch.Tensor, t_ids: torch.Tensor, t_lp: torch.Tensor):
    """Per-token (kl32, tail_term) for student logits [T, V] (any dtype; computed in fp32)."""
    lg = _f32(logits)
    lse = torch.logsumexp(lg, -1, keepdim=True)
    s_lp = lg.gather(1, t_ids) - lse
    p_t = t_lp.exp()
    kl32 = (p_t * (t_lp - s_lp)).sum(-1)
    t_tail = (1 - p_t.sum(-1)).clamp(1e-8, 1.0)
    s_tail = (1 - s_lp.exp().sum(-1)).clamp(1e-8, 1.0)
    tail = t_tail * (t_tail.log() - s_tail.log())
    return kl32, tail


def topk_kd_loss(logits: torch.Tensor, t_ids: torch.Tensor, t_lp: torch.Tensor, mask: torch.Tensor | None = None,
                 tail: bool = True) -> torch.Tensor:
    kl32, tl = topk_kd_terms(logits, t_ids, t_lp)
    per = kl32 + (tl if tail else 0)
    if mask is None:
        return per.mean()
    m = mask.float()
    return (per * m).sum() / m.sum().clamp_min(1)


def chunked_head_kd(h: torch.Tensor, head_w: torch.Tensor, t_ids, t_lp, mask=None, chunk: int = 1024, tail: bool = True):
    """The loss without materialising [T, V] logits: per-chunk logits with checkpoint-style recompute, so
    peak is 2 x chunk x V x 4 B (~1 GiB at 1,024 rows) instead of T x V x 4 (4.2 GB at 8k)."""
    from torch.utils.checkpoint import checkpoint
    T = h.shape[0]
    m = torch.ones(T, device=h.device) if mask is None else mask.float()
    tot = h.new_zeros((), dtype=torch.float32)

    def part(hc, ic, lc, mc):
        kl, tl = topk_kd_terms(_f32(hc) @ _f32(head_w).t(), ic, lc)
        return ((kl + (tl if tail else 0)) * mc).sum()

    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        tot = tot + checkpoint(part, h[a:b], t_ids[a:b], t_lp[a:b], m[a:b], use_reentrant=False)
    return tot / m.sum().clamp_min(1)


# --------------------------------------------------------------------------- frozen quantized linear
class _FrozenQMatmul(torch.autograd.Function):
    """y = x . deq(Wq)^T. Saves only the packed weight handle; backward = dY . deq(Wq) (no dW).

    `deq` is any callable returning the dense [out, in] weight (on GPU: a tile-wise dequant inside the
    GEMM, never a materialised matrix). The point of the CPU test is the contract: grad wrt x matches
    dense autograd, the quantized weight receives no gradient and no activation of size [T, out] is kept."""

    @staticmethod
    def forward(ctx, x, deq_fn):
        ctx.deq_fn = deq_fn
        return x @ deq_fn().t()

    @staticmethod
    def backward(ctx, gy):
        return gy @ ctx.deq_fn(), None


class FrozenQLinear(torch.nn.Module):
    def __init__(self, deq_fn):
        super().__init__()
        self.deq_fn = deq_fn

    def forward(self, x):
        return _FrozenQMatmul.apply(x, self.deq_fn)


class LoRALinear(torch.nn.Module):
    """y = base(x) + (alpha / r) * (x A^T) B^T, groups > 1 = block-diagonal (wo_a's 8 groups)."""

    def __init__(self, base, d_in: int, d_out: int, r: int = 16, alpha: float = 32.0, groups: int = 1,
                 dtype=torch.float32):
        super().__init__()
        self.base, self.r, self.g, self.scale = base, r, groups, alpha / r
        self.A = torch.nn.Parameter(torch.empty(groups, r, d_in // groups, dtype=dtype))
        self.B = torch.nn.Parameter(torch.zeros(groups, d_out // groups, r, dtype=dtype))
        torch.nn.init.kaiming_uniform_(self.A.view(-1, d_in // groups), a=5 ** 0.5)

    def delta(self, x):
        xs = x.reshape(*x.shape[:-1], self.g, -1)
        u = torch.einsum("...gi,gri->...gr", xs, self.A)
        return torch.einsum("...gr,gor->...go", u, self.B).reshape(*x.shape[:-1], -1) * self.scale

    def forward(self, x):
        return self.base(x) + self.delta(x)

    def merged_delta(self) -> torch.Tensor:
        """dense dW [out, in] (block-diagonal for groups > 1), for merge-vs-runtime studies."""
        blocks = [self.B[g] @ self.A[g] * self.scale for g in range(self.g)]
        return torch.block_diag(*blocks)
