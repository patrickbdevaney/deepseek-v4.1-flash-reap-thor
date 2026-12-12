#!/usr/bin/env python3
"""Lever 3 DIAGNOSTIC (not a gate; tick 174, 2026-12-07, after the frozen-selection FD arm FAILED on
layers.20.attn.compressor.norm.weight with an ~2x fd). Localises the defect with single-layer finite differences, so the
cross-layer two-pass chaining and 20 layers of bf16 forward noise are out of the picture.

Same setup as l3_fdcheck.py arm off + frozen selections (cov_d row 0, KU312 + GPTQ overlay, kernels torch, activation
fake-quants identity, topk replayed from the recording forward). Functional per test: J = sum(y * Ry) + sum_k pub_k * Rk
(fp32/fp64, fixed seeded Gaussian R), y = the layer's packed output, pub_k = its floating published states.

  A  layer 20 (kv source) alone: dJ/d gain for every RMSNorm gain of layer 20 (incl. attn.compressor.norm.weight),
     relative +-1 direction as l3_fdcheck, eps {0.01, 0.03, 0.1}.
  B  first consumer C of (kv, 20) alone: dJ_C/d consumed kv state (the cross-layer path), relative +-1 direction on the
     state, eps {0.01, 0.03, 0.1}; plus C's own gains as in A.
Readings (fixed before data): A fails on the compressor gain -> defect inside the layer backward (compressor / torch
kernels); A passes and B fails -> consumer-side state gradient; both pass -> the defect is in two_pass_backward's
chaining (state grad bookkeeping) or is accumulated bf16 noise, next diagnostic = 2-layer span. Output
$W/lever3/fdlayer.json, log [l3-fdl]. Run via ops/levers/l3_fdlayer.sh (gpuq).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "ops" / "levers"))
os.environ["L3_FD_QUANT"] = "off"
os.environ["L3_FD_FREEZE"] = "1"
import numpy as np  # noqa: E402

import l3_fdcheck as FC  # noqa: E402  (asserts V41_S1=cov_d)

W = FC.W
# L3_FDL_J=attn (tick 174 v2): J on the attention sub-module's OUTPUT (+ published states) instead of the block's
# bf16 residual-stream output, whose rounding (ulp set by the large residual) swamped the small attention-branch signals
# in v1 (ffn_norm / k_norm, large signals, agreed to 1-1.5%; attention probes were noise-limited).
JMODE = os.environ.get("L3_FDL_J", "attn")
OUT = W / "lever3" / ("fdlayer.json" if JMODE == "y" else f"fdlayer_{JMODE}.json")
EPS = (1e-2, 3e-2, 1e-1)
LA = 20


def log(m):
    print(f"[l3-fdl] {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {m}", flush=True)


def main():
    t0 = time.time()
    rc = subprocess.run([sys.executable, "-I", str(Path(FC.__file__).resolve()), "embed"]).returncode
    if rc:
        raise SystemExit(f"embed subprocess rc={rc}")
    import torch
    from ops.lib import replay, shards
    import l3_fidelity
    import l3_train as T
    l3_fidelity.install()
    run = FC.prep()
    idx = shards.ShardIndex()

    class Gains(dict):
        def __missing__(self, k):
            t = idx.get(k).float().cuda()
            self[k] = t
            return t

    gains = Gains()
    model = T.U312Layers(run, FC.BUILD, FC.OVERLAY, gains, token_chunk=8192)
    replay.fake_act_quant = lambda x: x

    def off(fn, pos):
        def f(x, *a, **kw):
            if kw.get("inplace", a[pos] if len(a) > pos else False):
                return x
            return fn(x, *a, **kw)
        return f
    model.M.act_quant = off(model.M.act_quant, 3)
    model.M.fp4_act_quant = off(model.M.fp4_act_quant, 1)
    s03 = model.s03
    consumers = [L for L in range(model.n_layers) if model.sources(L).get("kv") == LA]
    assert consumers, f"no consumer of (kv, {LA})"
    C = consumers[0]
    log(f"embed+load {time.time() - t0:.0f}s; T={run.T}; consumers of (kv,{LA}): {consumers}; B tests C={C}")
    H, PM = run.files("_embed")
    h0 = torch.from_numpy(np.ascontiguousarray(H[:])).view(torch.bfloat16).cuda()[None]
    pm0 = torch.from_numpy(np.ascontiguousarray(PM[:])).cuda()[None]
    x = T.pack_x(h0, pm0)
    del h0, pm0
    FZ = FC.Freeze()
    states, bound = {}, {}
    t0 = time.time()
    with torch.no_grad():
        for L in range(C + 1):
            bound[L] = x
            FZ.at("record", L)
            with model.layer(L) as f:
                x, pub = f(x, {kd: states[(kd, s)] for kd, s in model.sources(L).items()})
            FZ.at(None, None)
            for kd, t in pub.items():
                states[(kd, L)] = t
            for k in [k for k in bound if k not in (LA, C)]:
                bound.pop(k)
    log(f"forward L0..L{C} {time.time() - t0:.0f}s")

    def Rfor(t, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn(t.shape, generator=g, device="cuda", dtype=torch.float32) / max(t.numel(), 1) ** 0.5

    R = {}

    def J(L, y, pub):
        tot = (y.float() * R.setdefault((L, "y"), Rfor(y, 1000 + L))).double().sum()
        for i, (kd, t) in enumerate(sorted(pub.items())):
            if t.is_floating_point():
                tot = tot + (t.float() * R.setdefault((L, kd), Rfor(t, 2000 + 10 * L + i))).double().sum()
        return tot

    def run_layer(L, cons, grad):
        FZ.at("replay", L)
        FZ.flips = FZ.calls = 0
        with model.layer(L) as f:
            names = None
            cap = {}
            hk = f.__self__.blk.attn.register_forward_hook(lambda m, i, o: cap.__setitem__("a", o))
            with torch.set_grad_enabled(grad):
                y, pub = f(bound[L], cons)
                hk.remove()
                j = J(L, cap["a"] if JMODE == "attn" else y, pub)
                if grad:
                    j.backward()
        FZ.at(None, None)
        return float(j), [FZ.flips, FZ.calls], names

    def cons_of(L, override=None):
        c = {kd: states[(kd, s)] for kd, s in model.sources(L).items()}
        if override:
            c.update(override)
        return c

    out = {"J": JMODE, "T": run.T, "layer_A": LA, "consumer_C": C, "consumers": consumers, "eps": list(EPS), "tests": []}
    for L in (LA, C):
        for k in list(gains):
            gains[k].grad = None
        leaf = None
        cons = cons_of(L)
        if L == C:
            leaf = cons["kv"].detach().clone().requires_grad_(True)
            cons = cons_of(L, {"kv": leaf})
        j0, fl0, _ = run_layer(L, cons, True)
        probes = sorted(k for k in gains if k.startswith(f"layers.{L}.") and gains[k].grad is not None)
        nog = sorted(k for k in gains if k.startswith(f"layers.{L}.") and gains[k].grad is None)
        log(f"L{L} analytic J {j0:.9e} flips {fl0}; gains with grad {probes}; without grad {nog}")
        grads = {p: gains[p].grad.detach().clone() for p in probes}
        kv_grad = None if leaf is None else leaf.grad.detach().clone()
        for k in list(gains):
            gains[k].grad = None
        items = [(p, "gain") for p in probes] + ([("kv_state", "state")] if kv_grad is not None else [])
        for pi, (p, kind) in enumerate(items):
            if kind == "gain":
                g = gains[p].detach().clone()
                gr = grads[p]
            else:
                g = cons_of(L)["kv"].detach().float()
                gr = kv_grad.float()
            gen = torch.Generator(device="cpu").manual_seed(pi)
            v = (torch.randint(0, 2, g.shape, generator=gen) * 2 - 1).float().cuda()
            rec = {"layer": L, "probe": p, "numel": g.numel(), "grad_norm": float(gr.norm()), "eps": []}
            for eps in EPS:
                gp = (g + eps * g * v).to(torch.bfloat16).float()
                gm = (g - eps * g * v).to(torch.bfloat16).float()
                an = float((gr * (gp - gm) / 2).sum())
                vals, flips = [], []
                for gx in (gp, gm):
                    if kind == "gain":
                        gains[p] = gx
                        jv, fl, _ = run_layer(L, cons_of(L), False)
                    else:
                        jv, fl, _ = run_layer(L, cons_of(L, {"kv": gx.to(states[("kv", LA)].dtype)}), False)
                    vals.append(jv); flips.append(fl)
                if kind == "gain":
                    gains[p] = g
                fd = (vals[0] - vals[1]) / 2
                rel = abs(fd - an) / max(abs(fd), abs(an), 1e-30)
                rec["eps"].append({"eps": eps, "fd": fd, "an": an, "rel_err": rel, "ratio_fd_an": fd / an if an else None,
                                   "J_plus": vals[0], "J_minus": vals[1], "flips": flips})
                log(f"L{L} {p} eps {eps:g}: fd {fd:+.6e} an {an:+.6e} rel_err {rel:.4f} fd/an "
                    f"{(fd / an if an else float('nan')):.3f} flips {flips}")
            out["tests"].append(rec)
            OUT.write_text(json.dumps(out, indent=1))
    out["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    OUT.write_text(json.dumps(out, indent=1))
    log(f"done -> {OUT}")


if __name__ == "__main__":
    main()
