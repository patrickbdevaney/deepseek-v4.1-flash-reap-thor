#!/usr/bin/env python3
"""CPU self-tests for the F-phase prototype (ops/ft). No model load, no GPU; < 1 GiB RSS.

    .venv/bin/python -m ops.ft.test_ft_cpu            # synthetic + real-bank checks
    .venv/bin/python -m ops.ft.test_ft_cpu --no-bank  # synthetic only (no ~/models access)

What each check pins down for the F2 CUDA trainer:
  router_matches_reference   route() == deepseek_v4_ref.Gate on 384 experts with pruned bias = -inf
  kl32_matches_metric        topk_kd_terms' kl32 == replay.unit_head's numpy definition
  chunked_head_equal         chunked head+loss == unchunked (value and grads), no [T, V] tensor
  gradcheck_losses           float64 gradcheck of route_kd_loss and topk_kd_loss
  frozen_kquant_backward     dX through a REAL Q2_K/Q3_K-packed weight == dense autograd; no dW
  lora_grouped_delta         grouped LoRA delta == x . merged_delta^T; B = 0 => output == base
  bank_teacher_as_student    real s03 rows: logits built from the teacher's own top-32 give kl32 = 0
  bank_route_target          real s03 rows: kept routing renormalises to 1, pruned slots flagged
  toy_distill_loop           tiny MoE (frozen Q2_K experts, 2x-expert teacher pruned to half):
                             routers + LoRA trained by top-32 KD; loss falls, frozen bytes unchanged
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""   # CPU-only by construction: never touch the GPU a server may hold
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ops.ft import kd  # noqa: E402
from ops.lib import ggml_quants as gq  # noqa: E402

torch.manual_seed(0)
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def ref_gate(x, weight, bias, topk=6, scale=1.5):
    """Verbatim logic of cuda/ref/deepseek_v4_ref.Gate.forward (sqrtsoftplus branch)."""
    scores = torch.nn.functional.linear(x.float(), weight.float())
    scores = torch.nn.functional.softplus(scores).sqrt()
    original = scores
    scores = scores + bias
    idx = scores.topk(topk, dim=-1)[1]
    w = original.gather(1, idx)
    w /= w.sum(dim=-1, keepdim=True)
    return w * scale, idx


def t_router():
    T, D, E = 257, 64, 384
    x = torch.randn(T, D)
    W = torch.randn(E, D) * 0.05
    b = torch.randn(E) * 0.01
    keep = torch.sort(torch.randperm(E)[:192])[0]
    bias384 = torch.full((E,), float("-inf"))
    bias384[keep] = b[keep]
    w_ref, i_ref = ref_gate(x, W, bias384)
    w, i = kd.route(x, W[keep], b[keep])
    ok = torch.equal(keep[i], i_ref) and torch.allclose(w, w_ref, atol=0, rtol=0)
    check("router_matches_reference", ok, f"max|dw|={float((w - w_ref).abs().max()):.2e}")


def t_kl32():
    T, V = 64, 1000
    lg = torch.randn(T, V) * 3
    tl = torch.randn(T, V) * 3
    t_lp_full = torch.log_softmax(tl, -1)
    t_lp, t_ids = t_lp_full.topk(32, -1)
    kl, _ = kd.topk_kd_terms(lg, t_ids, t_lp)
    # numpy replica of replay.unit_head
    L = lg.double().numpy()
    lse = np.log(np.exp(L - L.max(1, keepdims=True)).sum(1)) + L.max(1)
    sl = np.take_along_axis(L, t_ids.numpy(), 1) - lse[:, None]
    tln = t_lp.double().numpy()
    ref = (np.exp(tln) * (tln - sl)).sum(-1)
    check("kl32_matches_metric", np.allclose(kl.double().numpy(), ref, atol=1e-4), f"max|d|={np.abs(kl.numpy() - ref).max():.2e}")


def t_chunked():
    T, D, V = 300, 32, 777
    h = torch.randn(T, D, requires_grad=True)
    W = torch.randn(V, D, requires_grad=True)
    tl = torch.log_softmax(torch.randn(T, V) * 2, -1)
    t_lp, t_ids = tl.topk(32, -1)
    l1 = kd.chunked_head_kd(h, W, t_ids, t_lp, chunk=64)
    g1 = torch.autograd.grad(l1, (h, W))
    l2 = kd.topk_kd_loss(h @ W.t(), t_ids, t_lp)
    g2 = torch.autograd.grad(l2, (h, W))
    ok = torch.allclose(l1, l2, atol=1e-5) and all(torch.allclose(a, b, atol=1e-5) for a, b in zip(g1, g2))
    check("chunked_head_equal", ok, f"loss {float(l1):.5f} vs {float(l2):.5f}")


def t_gradcheck():
    T, D, E, V = 12, 8, 16, 50
    x = torch.randn(T, D, dtype=torch.float64)
    W = (torch.randn(E, D, dtype=torch.float64) * 0.3).requires_grad_()
    li = torch.randint(-1, E, (T, 6))
    q = torch.rand(T, 6, dtype=torch.float64) * (li >= 0)
    q = q / q.sum(-1, keepdim=True).clamp_min(1e-9)
    km = torch.rand(T, dtype=torch.float64)
    ok1 = torch.autograd.gradcheck(lambda w: kd.route_kd_loss(x, w, li, q, km), (W,))
    lg = torch.randn(T, V, dtype=torch.float64, requires_grad=True)
    tl = torch.log_softmax(torch.randn(T, V, dtype=torch.float64), -1)
    t_lp, t_ids = tl.topk(8, -1)
    ok2 = torch.autograd.gradcheck(lambda z: kd.topk_kd_loss(z, t_ids, t_lp), (lg,))
    check("gradcheck_losses", ok1 and ok2)


def t_frozen_kquant():
    rng = np.random.default_rng(1)
    R, C = 48, 512
    W = (rng.standard_normal((R, C)) * 0.02).astype(np.float32)
    ok_all, det = True, []
    for qt in ("Q2_K", "Q3_K"):
        packed = gq.quantize_rtn(qt, W)
        dense = torch.from_numpy(gq.dequant(qt, packed).reshape(R, C))
        lin = kd.FrozenQLinear(lambda: dense)
        x = torch.randn(7, C, requires_grad=True)
        gy = torch.randn(7, R)
        (lin(x) * gy).sum().backward()
        gx = x.grad.clone()
        x2 = x.detach().clone().requires_grad_()
        Wd = dense.clone().requires_grad_()
        (x2 @ Wd.t() * gy).sum().backward()
        ok = torch.allclose(gx, x2.grad, atol=1e-6) and len(list(lin.parameters())) == 0
        rel = float(np.linalg.norm(dense.numpy() - W) / np.linalg.norm(W))
        det.append(f"{qt} rel-err {rel:.3f}")
        ok_all &= ok
    check("frozen_kquant_backward", ok_all, ", ".join(det))


def t_lora():
    d_in, d_out, g = 64, 32, 4
    base = torch.nn.Linear(d_in, d_out, bias=False)
    lo = kd.LoRALinear(base, d_in, d_out, r=4, alpha=8, groups=g)
    x = torch.randn(5, d_in)
    ok0 = torch.allclose(lo(x), base(x))
    with torch.no_grad():
        lo.B.normal_()
    ok1 = torch.allclose(lo.delta(x), x @ lo.merged_delta().t(), atol=1e-5)
    check("lora_grouped_delta", ok0 and ok1)


def t_bank():
    from ops.ft import bank
    B = bank.Bank()
    sl = B.row_slice(3)
    sl = slice(sl.start, sl.start + 512)
    t = B.kd_target(sl)
    V = 129280
    T = t["ids"].shape[0]
    # student = teacher: put the teacher's log-probs on its top-32 and spread the tail over the rest
    logits = torch.full((T, V), 0.0)
    tail = torch.from_numpy(t["tail"]).double().clamp_min(1e-12)
    rest = torch.log(tail / (V - 32)).float()
    logits[:] = rest[:, None]
    logits.scatter_(1, torch.from_numpy(t["ids"]), torch.from_numpy(t["lp"]))
    kl, tl = kd.topk_kd_terms(logits, torch.from_numpy(t["ids"]), torch.from_numpy(t["lp"]))
    ok = float(kl.abs().max()) < 2e-3 and float(tl.abs().max()) < 2e-3
    check("bank_teacher_as_student", ok, f"max kl32 {float(kl.abs().max()):.1e}, tail {float(tl.abs().max()):.1e}, "
                                         f"mean teacher tail mass {float(t['tail'].mean()):.4f}")
    rt = B.route_target(20, sl)
    s = rt["q"].sum(1)
    has = (rt["local_ids"] >= 0).any(1)
    ok2 = np.allclose(s[has], 1, atol=1e-4) and np.all(s[~has] == 0) and rt["kept_mass"].max() <= 1.0005
    check("bank_route_target", ok2, f"L20 rows: kept mass mean {rt['kept_mass'].mean():.3f}, "
                                    f"tokens with a pruned slot {(rt['local_ids'] < 0).any(1).mean():.3f}")


def t_toy_loop():
    """Wiring test of the whole F1/F2 loop at toy scale. Teacher: 2 MoE layers of 16 experts (bf16-ish
    fp32). Student: the same layers pruned to 8 experts, experts frozen as packed Q2_K, routers trainable,
    LoRA on an 'attention' linear. Trained 150 Adam steps on the teacher's top-32 KD (tail on)."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    D, I, E, K, V, T = 256, 256, 16, 2, 300, 256
    emb = torch.randn(V, D) * 0.5
    head = torch.randn(V, D) * 0.1
    layers = []
    for _ in range(2):
        layers.append({"attn": torch.randn(D, D) / D ** 0.5, "gate": torch.randn(E, D) * 0.1, "bias": torch.zeros(E),
                       "w1": torch.randn(E, I, D) / D ** 0.5, "w2": torch.randn(E, D, I) / I ** 0.5})

    def moe(x, Lw, w1, w2, gate, bias):
        w, idx = kd.route(x, gate, bias, topk=K, scale=1.0)
        y = torch.zeros_like(x)
        for k in range(K):
            for e in idx[:, k].unique().tolist():
                m = idx[:, k] == e
                h = torch.nn.functional.silu(w1[e](x[m]))
                y[m] = y[m] + w[m, k:k + 1] * w2[e](h)
        return y

    def fwd(ids, net):
        x = emb[ids]
        for L, Lw in enumerate(layers):
            x = x + net["attn"][L](x)
            x = x + moe(x, Lw, net["w1"][L], net["w2"][L], net["gate"][L], net["bias"][L])
        return x @ head.t()

    lin = lambda W: (lambda z: z @ W.t())
    teacher = {"attn": [lin(l["attn"]) for l in layers], "w1": [[lin(l["w1"][e]) for e in range(E)] for l in layers],
               "w2": [[lin(l["w2"][e]) for e in range(E)] for l in layers], "gate": [l["gate"] for l in layers],
               "bias": [l["bias"] for l in layers]}
    ids = torch.from_numpy(rng.integers(0, V, T))
    with torch.no_grad():
        t_lp, t_ids = torch.log_softmax(fwd(ids, teacher), -1).topk(32, -1)
    keep = [sorted(rng.choice(E, E // 2, replace=False).tolist()) for _ in layers]
    packed = []

    def frozen(W):
        p = gq.quantize_rtn("Q2_K", W.numpy())
        packed.append(p)
        d = torch.from_numpy(gq.dequant("Q2_K", p).reshape(W.shape))
        return kd.FrozenQLinear(lambda d=d: d)

    gates = [torch.nn.Parameter(l["gate"][k].clone()) for l, k in zip(layers, keep)]
    loras = [kd.LoRALinear(lin(l["attn"]), D, D, r=8, alpha=16) for l in layers]
    student = {"attn": loras, "w1": [[frozen(l["w1"][e]) for e in k] for l, k in zip(layers, keep)],
               "w2": [[frozen(l["w2"][e]) for e in k] for l, k in zip(layers, keep)], "gate": gates,
               "bias": [torch.zeros(len(k)) for k in keep]}
    before = [p.copy() for p in packed]
    params = gates + [p for lo in loras for p in lo.parameters()]
    opt = torch.optim.Adam(params, lr=3e-3)
    hist = []
    for step in range(150):
        loss = kd.topk_kd_loss(fwd(ids, student), t_ids, t_lp, tail=True)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss))
    unchanged = all(np.array_equal(a, b) for a, b in zip(before, packed))
    ok = hist[-1] < 0.7 * hist[0] and unchanged
    check("toy_distill_loop", ok, f"KD loss {hist[0]:.3f} -> {hist[-1]:.3f}, frozen Q2_K bytes unchanged={unchanged} "
                                  f"(toy fits its own training rows; shows wiring, not generalisation)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-bank", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    t_router(); t_kl32(); t_chunked(); t_gradcheck(); t_frozen_kquant(); t_lora()
    if not a.no_bank:
        t_bank()
    t_toy_loop()
    bad = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed" + (f"; FAILED: {bad}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
