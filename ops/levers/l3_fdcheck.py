#!/usr/bin/env python3
"""Lever 3 training precondition (registered SPRINT_LOG 2026-12-07 tick 168, before it runs): finite-difference check of
the trainer's two-pass layer-major backward on the REAL U312 student (ops/levers/l3_train.U312Layers + U312Head,
kernels="torch", skip_routed, KU312 thor_pools + GPTQ overlay), one coverage row (cov_d row 0, V41_S1=cov_d).

  analytic  two_pass_backward(k=4, Store cuda XCodec) -> grad of the training loss (U312Head: mean renormalised
            top-32 KL) w.r.t. every RMSNorm gain.
  FD        central difference of the same loss along a seeded +-1 direction v (seed 0), relative step
            delta = eps * g * v, eps in {1e-2, 3e-2}; the applied perturbation is what the forward really sees
            (layer gains rounded to bf16, the final norm in fp32), and the analytic directional derivative uses the
            same applied step: an = <grad, (g+ - g-)/2>, fd = (L(g+) - L(g-))/2. Forward-only re-evaluation starts at
            the probed layer from a cached base boundary + the base run's states of earlier producers.
  probes    norm.weight (final), layers.38.ffn_norm.weight (late layer), layers.20.attn.compressor.norm.weight
            (kv-source layer: its gradient reaches it through the cross-layer compressed-KV state of later layers).
  arms      L3_FD_QUANT=off (GOVERNING): the activation fake-quants the trainer wraps in STE (replay.fake_act_quant and
            the reference's in-place act_quant / fp4_act_quant) are identity, so the analytic gradient must equal the
            derivative of the computed function. L3_FD_QUANT=ste: as trained (STE bias), reported only.
  verdict   PASS iff (off arm) for EVERY probe there is an eps in {1e-2, 3e-2} with rel_err <= 0.05 and
            sign(fd) == sign(an), rel_err = |fd - an| / max(|fd|, |an|).
            -> $W/lever3/fdcheck_<arm>.json; log lines prefixed [l3-fd].
Run inside gpuq (ops/levers/l3_fdcheck.sh). Reported, not gating: |two-pass loss - base forward loss| (recompute
determinism), wall times, peak alloc.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "ops" / "levers"))
assert os.environ.get("V41_S1") == "cov_d", "run via l3_fdcheck.sh (V41_S1=cov_d before any s03 import)"
import numpy as np  # noqa: E402

from ops.lib import env, keepset  # noqa: E402

W = env.WORK
QUANT = os.environ.get("L3_FD_QUANT", "off")
# L3_FD_FREEZE=1 (diagnostic arm, amendment SPRINT_LOG 2026-12-07 tick 173, after the tick-172 FAIL): every
# torch.Tensor.topk inside a layer forward (MoE gate, indexer top-k, candidate blocks) replays the BASE forward's
# indices (values re-gathered at them, so gate weights / masks still move smoothly). The analytic gradient treats these
# selections as constants, so this is the function it is the derivative of. Flips (rows whose selected set would have
# changed) are counted and reported per eps. eps 0.1 is added, reported only (not in the verdict).
FREEZE = os.environ.get("L3_FD_FREEZE", "0") == "1"
assert QUANT in ("off", "ste"), QUANT
BUILD = W / "thor" / "KU312"
OVERLAY = W / "thor" / "overlay_nvfp4_gptq"
ROOT = W / "lever3" / "fdcheck_run"
OUT = W / "lever3" / f"fdcheck_{QUANT}{'_frozen' if FREEZE else ''}.json"
ROWS = [0]
REG_EPS = (1e-2, 3e-2)                       # the registered eps set: the only ones the verdict reads
EPS = REG_EPS + ((1e-1,) if FREEZE else ())
TOL = 0.05
K = 4
PROBES = ["norm.weight", "layers.38.ffn_norm.weight", "layers.20.attn.compressor.norm.weight"]


def log(m):
    print(f"[l3-fd] {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {m}", flush=True)


def probe_layer(name):
    return None if name == "norm.weight" else int(name.split(".")[1])


def verdict(res):
    """registered rule (pure, CPU-selftested)"""
    ok = True
    for p in res:
        ok &= any(e.get("eps", REG_EPS[0]) in REG_EPS and e["rel_err"] <= TOL and np.sign(e["fd"]) == np.sign(e["an"]) and e["an"] != 0 for e in p["eps"])
    return bool(ok)


class Freeze:
    """record/replay of torch.Tensor.topk selections, keyed (layer, call# within the layer forward)"""

    def __init__(self):
        import torch
        self.torch, self.orig = torch, torch.Tensor.topk
        self.mode, self.L, self.n, self.rec, self.flips, self.calls = None, None, 0, {}, 0, 0
        fz = self

        def topk(t, k, dim=-1, largest=True, sorted=True, **kw):
            r = fz.orig(t, k, dim, largest, sorted, **kw)
            if fz.mode is None:
                return r
            key = (fz.L, fz.n)
            fz.n += 1
            if fz.mode == "record":
                fz.rec[key] = (r.indices.detach().clone(), dim)
                return r
            idx, d0 = fz.rec[key]
            assert d0 == dim and idx.shape == r.indices.shape, (key, idx.shape, r.indices.shape)
            S = fz.torch.sort
            fz.flips += int((S(idx, dim=dim).values != S(r.indices, dim=dim).values).any(dim=dim).sum())
            fz.calls += 1
            return fz.torch.return_types.topk((t.gather(dim, idx), idx))
        torch.Tensor.topk = topk

    def at(self, mode, L):
        self.mode, self.L, self.n = mode, L, 0


def prep():
    from ops.lib import replay
    keep, fp = keepset.load(BUILD / "keepset.json")
    if json.load(open(BUILD / "thor.json"))["keepset_sha256"] != fp:
        raise SystemExit("KU312 thor.json keepset sha != keepset.json")
    man = json.load(open(W / "s1" / "corpus_cov_d" / "manifest.json"))
    arm = {"name": "U312g", "keep": keep, "thor_pools": str(BUILD), "overlay": str(OVERLAY)}
    ROOT.mkdir(parents=True, exist_ok=True)
    return replay.prepare(ROOT, ROWS, [arm], man.get("spec_hash") or man["tokens_sha256"])


def embed():
    from ops.lib import replay
    import l3_fidelity
    l3_fidelity.install()
    run = prep()
    replay.unit_embed(run, "torch")


def main():
    import subprocess
    t0 = time.time()
    rc = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "embed"]).returncode
    if rc:
        raise SystemExit(f"embed subprocess rc={rc}")
    import torch
    from ops.lib import replay, shards
    import l3_fidelity
    import l3_train as T
    l3_fidelity.install()
    run = prep()
    log(f"embed done {time.time() - t0:.0f}s, T={run.T}")
    idx = shards.ShardIndex()

    class Gains(dict):
        def __missing__(self, k):
            t = idx.get(k).float().cuda()
            self[k] = t
            return t

    gains = Gains()
    model = T.U312Layers(run, BUILD, OVERLAY, gains, token_chunk=8192)
    if QUANT == "off":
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
    H, PM = run.files("_embed")
    h0 = torch.from_numpy(np.ascontiguousarray(H[:])).view(torch.bfloat16).cuda()[None]
    pm0 = torch.from_numpy(np.ascontiguousarray(PM[:])).cuda()[None]
    x0 = T.pack_x(h0, pm0)
    del h0, pm0
    t_lp = np.load(s03.D / "teacher" / "top32_logprob.npy", mmap_mode="r")
    t_id = np.load(s03.D / "teacher" / "top32_ids.npy", mmap_mode="r")
    Wh = idx.get("head.weight").float().cuda()
    gains["norm.weight"].requires_grad_(True)
    head = T.U312Head(gains, Wh, t_lp, t_id, run.rows, run.loc, run.gsl, s03.CFG["norm_eps"])
    N = model.n_layers
    torch.cuda.reset_peak_memory_stats()

    # ---- analytic (the trainer's path)
    t0 = time.time()
    loss0, st = T.two_pass_backward(model, x0, head, K, T.Store("cuda", T.XCodec(torch.bfloat16)), device="cuda")
    missing = [p for p in PROBES if p not in gains or gains[p].grad is None]
    if missing:
        raise SystemExit(f"no analytic grad for {missing}: the backward never reached these gains")
    grads = {p: gains[p].grad.detach().clone() for p in PROBES}
    log(f"two-pass done {time.time() - t0:.0f}s loss {loss0:.6f} peak_act {st['peak_act_bytes'] / 2**30:.2f} GiB "
        f"|grad| " + " ".join(f"{p}={float(grads[p].norm()):.3e}" for p in PROBES))
    for k in list(gains):
        gains[k].grad = None

    # ---- base forward, caching the probe layers' input boundaries
    FZ = Freeze() if FREEZE else None
    keep_at = {probe_layer(p) for p in PROBES} - {None}
    bound, states = {}, {}
    t0 = time.time()
    with torch.no_grad():
        x = x0
        for L in range(N):
            if L in keep_at:
                bound[L] = x
            if FZ:
                FZ.at("record", L)
            with model.layer(L) as f:
                x, pub = f(x, {kd: states[(kd, s)] for kd, s in model.sources(L).items()})
            if FZ:
                FZ.at(None, None)
            for kd, t in pub.items():
                states[(kd, L)] = t
        xN = x
        base = float(head(xN))
    log(f"base forward {time.time() - t0:.0f}s loss {base:.6f} (two-pass {loss0:.6f}, diff {base - loss0:+.3e})")

    def loss_from(L0):
        if L0 is None:
            with torch.no_grad():
                return float(head(xN))
        st_ = {k: v for k, v in states.items() if k[1] < L0}
        with torch.no_grad():
            x = bound[L0]
            for L in range(L0, N):
                if FZ:
                    FZ.at("replay", L)
                with model.layer(L) as f:
                    x, pub = f(x, {kd: st_[(kd, s)] for kd, s in model.sources(L).items()})
                if FZ:
                    FZ.at(None, None)
                for kd, t in pub.items():
                    st_[(kd, L)] = t
            return float(head(x))

    res = []
    for pi, p in enumerate(PROBES):
        L0 = probe_layer(p)
        g = gains[p].detach().clone()
        gen = torch.Generator(device="cpu").manual_seed(pi)
        v = (torch.randint(0, 2, g.shape, generator=gen) * 2 - 1).float().cuda()
        rnd = (lambda t: t) if L0 is None else (lambda t: t.to(torch.bfloat16).float())
        rec = {"probe": p, "layer": L0, "numel": g.numel(), "eps": []}
        for eps in EPS:
            gp, gm = rnd(g + eps * g * v), rnd(g - eps * g * v)
            an = float((grads[p] * (gp - gm) / 2).sum())
            out, flips = [], []
            for gx in (gp, gm):
                if FZ:
                    FZ.flips = FZ.calls = 0
                t0 = time.time()
                if L0 is None:
                    head.g = gx
                else:
                    gains[p] = gx
                out.append(loss_from(L0))
                if FZ:
                    flips.append([FZ.flips, FZ.calls])
            if L0 is None:
                head.g = gains[p]
            else:
                gains[p] = g
            fd = (out[0] - out[1]) / 2
            rel = abs(fd - an) / max(abs(fd), abs(an), 1e-30)
            e = {"eps": eps, "fd": fd, "an": an, "rel_err": rel, "L_plus": out[0], "L_minus": out[1],
                 "applied_step_rms": float(((gp - gm) / 2).square().mean().sqrt()), "in_verdict": eps in REG_EPS}
            if FZ:
                e["flipped_rows_calls_plus_minus"] = flips
            rec["eps"].append(e)
            log(f"{p} eps {eps:g}: fd {fd:+.6e} an {an:+.6e} rel_err {rel:.4f}" + (f" flips {flips}" if FZ else ""))
        res.append(rec)
    out = {"arm": QUANT + ("_frozen" if FREEZE else ""), "governing": QUANT == "off", "frozen_selections": FREEZE, "rule": f"every probe: some eps in {list(EPS)} with rel_err <= {TOL} "
           f"and sign(fd) == sign(an)", "pass": verdict(res), "probes": res, "loss_two_pass": loss0, "loss_base": base,
           "recompute_diff": base - loss0, "k": K, "rows": ROWS, "T": run.T, "panel": "cov_d",
           "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30, "build": str(BUILD), "overlay": str(OVERLAY),
           "ts": env.now()}
    env.atomic_json(OUT, out)
    log(f"verdict arm {QUANT}: {'PASS' if out['pass'] else 'FAIL'} -> {OUT}")
    sys.exit(0 if out["pass"] or QUANT != "off" else 3)


def selftest_freeze():
    """CPU: replayed topk returns the recorded indices with re-gathered values; flips are counted; off = identity"""
    import torch
    fz = Freeze()
    try:
        a = torch.tensor([[3.0, 1.0, 2.0, 0.0]])
        fz.at("record", 5); r0 = a.topk(2, dim=-1)
        b = torch.tensor([[0.5, 1.0, 2.0, 9.0]])
        fz.at("replay", 5); r1 = b.topk(2, dim=-1)
        ok1 = r1.indices.tolist() == r0.indices.tolist() and r1.values[0].tolist() == [b[0, i].item() for i in r0.indices[0]]
        ok2 = fz.flips == 1 and fz.calls == 1
        fz.at(None, None); r2 = b.topk(2, dim=-1)
        ok3 = sorted(r2.indices[0].tolist()) == [2, 3] and r2[1].shape == (1, 2)
        fz.at("replay", 5); r3 = a.topk(2, dim=-1, sorted=False)
        ok4 = fz.flips == 1 and sorted(r3.indices[0].tolist()) == [0, 2]
    finally:
        torch.Tensor.topk = fz.orig
    ok5 = verdict([{"eps": [{"eps": 0.1, "fd": 1.0, "an": 1.0, "rel_err": 0.0}, {"eps": 0.03, "fd": 1.0, "an": 2.0, "rel_err": 0.5}]}]) is False
    r = ok1 and ok2 and ok3 and ok4 and ok5
    print(f"[l3-fd] selftest freeze {'PASS' if r else 'FAIL'} ({ok1}, {ok2}, {ok3}, {ok4}, {ok5})")
    return r


def selftest():
    mk = lambda fd, an: {"fd": fd, "an": an, "rel_err": abs(fd - an) / max(abs(fd), abs(an), 1e-30)}
    ok = verdict([{"eps": [mk(1.0, 1.04), mk(1.0, 1.2)]}, {"eps": [mk(1.0, 0.5), mk(2.0, 1.95)]}])
    bad1 = not verdict([{"eps": [mk(1.0, 1.04)]}, {"eps": [mk(1.0, 0.9), mk(1.0, 1.1)]}])
    bad2 = not verdict([{"eps": [mk(-1e-3, 1e-3)]}])
    bad3 = not verdict([{"eps": [mk(0.0, 0.0)]}])
    r = ok and bad1 and bad2 and bad3
    print(f"[l3-fd] selftest verdict {'PASS' if r else 'FAIL'} ({ok}, {bad1}, {bad2}, {bad3})")
    return r


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        sys.exit(0 if selftest() and selftest_freeze() else 1)
    if sys.argv[1:] == ["embed"]:
        embed()
        sys.exit(0)
    main()
