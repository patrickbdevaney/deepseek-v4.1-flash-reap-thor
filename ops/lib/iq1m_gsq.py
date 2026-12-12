"""GSQ-style learned rounding (arXiv 2604.18556, IST-DASLab/GSQ) adapted to the ggml IQ1_M vector grid.

The public GSQ has scalar grids only (1/2-bit, ternary, K-quant index shifts). This is the adaptation the gsq_pilot
measures (docs/research/LEVER_PROGRAM.md "GSQ on Thor"), with every departure from the paper stated:

  candidates   per 8-weight group, the GPTQ-IQ1M codeword and its kc - 1 nearest codewords among the 4096 IQ1_M unit
               codewords (2048 ternary grid entries x delta +-1/8), L2 in unit-code space, ties by codeword index.
               (GSQ b > 2: 5 local index shifts per scalar weight; here the local neighbourhood is a vector one.)
  soft weight  p = softmax((kappa * logits + g) / tau), g ~ Gumbel(0, 1) resampled every step (paper Alg. 1, soft
               weights in the forward pass, no straight-through); w = s * sum_k p_k v_k.
  init         logits = sigma_init * (eps + alpha * prior), prior_k = -||v_k - v_gptq||^2 / 2 minus its mean,
               eps ~ N(0, 1), sigma_init 0.01, alpha 6 (paper Tables 8-10, 2/3-bit Kimi/Qwen rows; App. A prior with
               mu = the GPTQ solution).
  schedule     tau linear 2 -> 0.05, kappa linear 100 -> 500, Lion (betas 0.9, 0.95, weight decay 1.0), logits lr
               1e-4 (paper Tables 8-10). Scales are NOT learned: d and ls stay at the GPTQ-IQ1M values (fp16 d and 3-bit
               ls are part of the format; the paper's Qwen Q3-Q5_K rows also use scales lr 0).
  loss         layer-output reconstruction on the calibration activations, written through their second moments so a
               step costs one [rows, C] x [C, C] product instead of a pass over tokens:
                 w1|w3 (stage 1, the paper's per-linear loss):  ||(W^ - W) X||^2 = tr((W^ - W) H (W^ - W)^T)
                 w2 (stage 2, the expert-output target of the paper's MLP stage): ||W^ Mq - W Mf||^2 with Mq the mid
                 activations through the already-hardened w1|w3 and Mf through the source weights:
                 tr(W^ Hqq W^T) - 2 tr(W^ Hqf W^T) + const,  Hqq = Mq^T Mq, Hqf = Mq^T Mf.
  steps        `steps` full-batch steps per stage (the paper's 10 epochs x 64 batches = 640 is the default); with the
               second-moment loss there is no minibatch noise, only the Gumbel noise.
  hard         argmax of the learned logits (paper Sec 3), packed to the same IQ1_M bytes as GPTQ-IQ1M.
"""
from __future__ import annotations

import numpy as np

from . import iq1m_gptq as I


class Neighbours:
    """the 4096 IQ1_M unit codewords (index c: grid c & 2047, dneg c >> 11) and their kc nearest codewords"""

    def __init__(self, tab: I.Tables, kc: int = 16):
        import torch
        tern = tab.tern.cpu().numpy().astype(np.float64)
        V = np.concatenate([tern + I.DELTA, tern - I.DELTA], 0)                  # (4096, 8)
        d2 = ((V[:, None, :] - V[None]) ** 2).sum(-1)
        order = np.argsort(d2 + np.arange(4096)[None] * 1e-9, axis=1, kind="stable")[:, :kc]
        assert (order[:, 0] == np.arange(4096)).all()
        self.kc = kc
        self.V = torch.from_numpy(V.astype(np.float32)).to(tab.device)
        self.nb = torch.from_numpy(order.astype(np.int64)).to(tab.device)        # (4096, kc), self first
        self.d2 = torch.from_numpy(np.take_along_axis(d2, order, 1).astype(np.float32)).to(tab.device)


def lion_step(p, g, m, lr: float, wd: float, b1: float = 0.9, b2: float = 0.95):
    c = m * b1 + g * (1 - b1)
    p.mul_(1 - lr * wd).add_(c.sign(), alpha=-lr)
    m.mul_(b2).add_(g, alpha=1 - b2)


def learn(codes: dict, W, Hqq, Hqf, nb: Neighbours, *, steps: int = 640, lr: float = 1e-4, wd: float = 1.0,
          alpha: float = 6.0, sigma_init: float = 0.01, tau=(2.0, 0.05), kappa=(100.0, 500.0), seed: int = 0,
          mm_dtype=None, log=None):
    """One projection batch. codes: GPTQ-IQ1M codes (torch, [B, R, ...]); W [B, R, C] source weights (target);
    Hqq [B, C, C]; Hqf [B, C, C] (Hqq for a linear stage). mm_dtype: dtype of the per-step [R, C] x [C, C] product
    (default bf16: Lion only uses the sign of the momentum; the reported errors are recomputed in float32 by the caller).
    -> (hard codes dict, W^ hard [B, R, C], stats)"""
    import torch
    B, R, C = W.shape
    G = C // 8
    s16 = codes["d"].repeat_interleave(16, -1) * (2.0 * codes["ls"] + 1.0)
    s8 = s16.repeat_interleave(2, -1)                                            # [B, R, G] fixed scales
    c0 = codes["grid"] + 2048 * codes["dneg"].long()                             # GPTQ codeword [B, R, G]
    cand = nb.nb[c0]                                                             # [B, R, G, kc]
    vals = nb.V[cand]                                                            # [B, R, G, kc, 8]
    gen = torch.Generator(device=W.device).manual_seed(seed)
    prior = -nb.d2[c0] / 2
    prior = prior - prior.mean(-1, keepdim=True)
    eps = torch.randn(prior.shape, generator=gen, device=W.device)
    logits = (sigma_init * (eps + alpha * prior)).requires_grad_(True)
    mom = torch.zeros_like(logits)
    mm = torch.bfloat16 if mm_dtype is None else mm_dtype
    Hm = Hqq.to(mm)
    WHf = torch.bmm(W, Hqf.transpose(1, 2))                                     # W Hqf^T: the cross term's fixed side
    norm = torch.einsum("brc,brc->b", torch.bmm(W, Hqq), W).clamp_min(1e-30)    # scale for logging only
    hist = []
    for t in range(steps):
        f = t / max(steps - 1, 1)
        tt = tau[0] + (tau[1] - tau[0]) * f
        kk = kappa[0] + (kappa[1] - kappa[0]) * f
        u = torch.rand(logits.shape, generator=gen, device=W.device).clamp_(1e-20, 1.0)
        g = -torch.log(-torch.log(u))
        p = torch.softmax((kk * logits + g) / tt, -1)
        Wh = (torch.einsum("brgk,brgkj->brgj", p, vals) * s8[..., None]).reshape(B, R, C)
        loss = (torch.einsum("brc,brc->b", torch.bmm(Wh.to(mm), Hm).float(), Wh) - 2 * torch.einsum("brc,brc->b", Wh, WHf)).sum()
        gr, = torch.autograd.grad(loss, logits)
        with torch.no_grad():
            lion_step(logits, gr, mom, lr, wd)
        if log is not None and (t % max(1, steps // 8) == 0 or t == steps - 1):
            with torch.no_grad():
                rel = ((loss.detach() / B + norm.mean()) / norm.mean()).item()
            hist.append((t, tt, kk, rel))
            log(f"  step {t}/{steps} tau {tt:.3f} kappa {kk:.0f} soft rel loss {rel:.5f}")
    with torch.no_grad():
        best = logits.argmax(-1, keepdim=True)
        ch = cand.gather(-1, best)[..., 0]
        out = {"d": codes["d"], "ls": codes["ls"], "grid": ch & 2047, "dneg": (ch >> 11).bool()}
        Wh = I.dequant(out, I_tab_of(nb))
        changed = float((ch != c0).float().mean())
    return out, Wh, {"changed_frac": changed, "hist": hist}



def I_tab_of(nb: Neighbours):
    """a Tables-like view whose values(idx, dneg) uses nb.V (same numbers as Tables.values)"""
    class _T:
        def values(self, idx, dneg):
            return nb.V[idx + 2048 * dneg.long()]
    return _T()
