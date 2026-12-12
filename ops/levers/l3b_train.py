#!/usr/bin/env python3
"""Wave B2 lever 3b: router KD (router weight + noaux selection bias) JOINT with the 169 RMSNorm gains.
Extends the lever 3 trainer (ops/levers/l3_train.py two-pass layer-major backward, l3_train_run.py driver pieces) on
the same cached teacher ($W/s1/s03_l3op top-32) and stream (V41_S1=l3op: on-policy + off-policy held-in rows).
REGISTERED in docs/SPRINT_LOG.md (lever 3b registration) before any 3b data.

ROUTER (reference model.py Gate, noaux_tc with score_func sqrtsoftplus, route_scale 1.5, top-6 of 384):
    s = sqrtsoftplus(x W^T / gate_temp);   sel = topk(s + b, 6);   w = s[sel] / (sum s[sel] + 1e-20) * route_scale
  The bias b SELECTS experts and never scales them, so d loss / d b = 0 everywhere under the exact formula (a trainer
  that just sets b.requires_grad gets a silent zero gradient). W gets a gradient through w (the weights path).
  Selection surrogate used here (straight-through on the selection mask, forward EXACT):
    candidates C = topk(z, 6 + c) with z = s + b (c = 2 extra boundary candidates, in grad passes only);
    tau = (z_(6) + z_(7)) / 2 and T_sel = mean over the micro-batch of (z_(6) - z_(7)), both detached;
    sigma_j = sigmoid((z_j - tau) / T_sel);  m_j = hard_j + (sigma_j - sigma_j.detach())   (hard = 1 for the top 6)
    the MoE sums over C with weight m_j * s_j / (sum_{top6} s + 1e-20) * route_scale.
  Forward value: m_j == hard_j exactly (x - x == 0), so the top-6 weights are the reference's bit for bit and the two
  extra candidates add exact zeros: the forward equals the reference (selftest `router_exact`). Backward: d m_j / d z_j =
  sigma'(.) / T_sel, so b (and W through z) receive the first-order effect of swapping a candidate in or out at the
  boundary (selftest `bias_grad`: zero under the exact formula, non-zero under the surrogate, zero on masked rows, and
  equal to an independent re-implementation of the hard-forward / sigmoid-backward estimator).
  The bf16 router weight the engine serves is what the forward uses: W_eff = W + (bf16(W) - W).detach() on an fp32
  master (straight-through rounding), so the exported BF16 tensor equals the trained forward. bias_vl is NOT trained
  (the l3op stream has no image tokens; asserted). Pruned rows keep their -inf keep-set mask and their source values.

LOSS  33-bucket KL per token: teacher top-32 (un-renormalised, full-vocab log-probs as cached) + ONE tail bucket for the
      teacher mass outside its top-32 (tail_T = 1 - sum p_T), student tail = 1 - sum of its probs at those 32 ids:
          kl33 = sum_k p_T,k (log p_T,k - log p_S,k) + tail_T (log tail_T - log tail_S)       (a proper KL on 33 cells)
      Token weight = bucket weight (off-policy src_bucket general or multilingual 2.0, every other token 1.0) x
      divergence selection: a token is selected iff its kl33 under the CURRENT parameters (no-grad head pre-pass on the
      micro-batch's own pass-1 output, no extra layer pass) is in the top quartile of the eligible (loss-mask) tokens of
      its policy group (on / off) within its micro-batch (<= 8192 tokens; whole rows). Step loss = sum(weight x kl33) /
      sum(weight) over the step's selected tokens (micro-batch gradients weighted by their selected weight sums).
EVAL  held-in early stop on the 12 l3op eval rows with lever 3's eval metric (U312Head: renormalised top-32 KL, same
      mask) so 3b and lever 3 numbers are comparable; EarlyStop(patience 2, min_delta 0); best step kept.
INIT  gains = lever 3's $W/lever3/train/best.safetensors (read-only); router = KU312's gate (bit-exact fp32 copy of the
      bf16 weight, f32 bias).
OUT   $W/lever3b/train/{state.json, step<NNNN>.gains.safetensors, step<NNNN>.router.safetensors, best.*, adam.pt,
      result.json}; candidate (CPU): `candidate --out DIR` = KU312 symlinks + a-l3-gains.safetensors (BF16 gains, via
      l3_candidate) + a-l3b-router.safetensors (layers.L.ffn.gate.weight BF16 [384,5120], layers.L.ffn.gate.bias F32
      [384]) with thor.json tensors pointed at them: the engine's Store is first-file-wins over sorted thor.json files
      (the lever 3 mechanism; no engine change) and thor2gguf reads tensors[name]["file"] (no converter change).

usage: l3b_train.py selftest | plan | train [--micro-tokens N] [--c 2] | candidate --out DIR [--step best]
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
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "ops" / "levers"))
import numpy as np  # noqa: E402

W = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
OUT = W / "lever3b" / "train"
L3_BEST = W / "lever3" / "train" / "best.safetensors"
BUILD = W / "thor" / "KU312"
OVERLAY = W / "thor" / "overlay_nvfp4_gptq"
TAG = "l3op"
N_LAYERS, E_ALL, TOPK = 40, 384, 6
ROUTER_FILE = "a-l3b-router.safetensors"
# ---- registered hyper-parameters (SPRINT_LOG lever 3b registration) ----
STEP_TOKENS = 32_768          # loss-eligible tokens per Adam step (before selection)
BUDGET = 300_000              # loss-eligible tokens
CAP_H = 12.0                  # GPU wall cap (training + evals)
LR_GAIN, LR_W, LR_B = 1e-3, 5e-5, 1e-3
C_EXTRA = 2                   # boundary candidates for the selection surrogate
TOP_FRAC = 0.25               # divergence selection: top quartile per policy group per step
BUCKET_W = {"general": 2.0, "multilingual": 2.0}
SEED = 0


def log(m):
    print(f"[l3b] {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {m}", flush=True)


# ============================================================================ loss + selection (pure, selftested)
def kl33(student_logits, t_lp, t_id):
    """per token KL on 33 cells: teacher top-32 (un-renormalised) + one tail bucket. Returns [n] (>= fp32)."""
    import torch
    dt = torch.promote_types(student_logits.dtype, torch.float32)
    lt = t_lp.to(dt)
    ls = student_logits.to(dt).log_softmax(-1).gather(1, t_id)
    pt = lt.exp()
    tail_t = (1.0 - pt.sum(-1)).clamp_min(1e-12)
    tail_s = (1.0 - ls.exp().sum(-1)).clamp_min(1e-12)
    return (pt * (lt - ls)).sum(-1) + tail_t * (tail_t.log() - tail_s.log())


def select_top(vals: np.ndarray, eligible: np.ndarray, group: np.ndarray, frac: float = TOP_FRAC) -> np.ndarray:
    """bool mask: eligible tokens whose value is >= the (1 - frac) quantile of the eligible values of their group"""
    out = np.zeros(vals.shape, bool)
    for g in np.unique(group[eligible]):
        m = eligible & (group == g)
        if not m.any():
            continue
        thr = np.quantile(vals[m], 1.0 - frac)
        out |= m & (vals >= thr)
    return out


def row_weights(rows: list[dict], total: int) -> tuple[np.ndarray, np.ndarray]:
    """per corpus token: bucket weight and policy group (0 on, 1 off)"""
    w = np.ones(total, np.float32)
    g = np.zeros(total, np.int8)
    for R in rows:
        s = slice(R["offset"], R["offset"] + R["length"])
        w[s] = BUCKET_W.get(R.get("src_bucket", R.get("bucket")), 1.0) if R.get("policy") == "off" else 1.0
        g[s] = 1 if R.get("policy") == "off" else 0
    return w, g


# ============================================================================ router: STE-selection MoE forward
def ste_bf16(Wm):
    import torch
    return Wm + (Wm.detach().to(torch.bfloat16).float() - Wm.detach())


def route(x, Wm, b, mask_add, gate_temp: float, route_scale: float, topk: int, c: int, score="sqrtsoftplus"):
    """-> (weights [n, k'], indices [n, k']) with k' = topk + c. c = 0 reproduces the reference Gate exactly
    (bf16-rounded W as the forward weight)."""
    import torch
    import torch.nn.functional as F
    We = ste_bf16(Wm)
    sc = F.linear(x.float(), We) / gate_temp
    if score == "sqrtsoftplus":
        sc = F.softplus(sc).sqrt()
    elif score == "sigmoid":
        sc = sc.sigmoid()
    else:
        sc = sc.softmax(-1)
    z = sc + (b + mask_add)
    if c == 0:
        idx = z.topk(topk, dim=-1)[1]
        w = sc.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
        return w * route_scale, idx
    zv, idx = z.topk(topk + c, dim=-1)
    s_all = sc.gather(1, idx)
    den = s_all[:, :topk].sum(-1, keepdim=True) + 1e-20
    tau = ((zv[:, topk - 1] + zv[:, topk]) / 2).detach()
    t_sel = (zv[:, topk - 1] - zv[:, topk]).mean().detach().clamp_min(1e-6)
    sig = torch.sigmoid((zv - tau[:, None]) / t_sel)
    hard = torch.zeros_like(sig)
    hard[:, :topk] = 1.0
    m = hard + (sig - sig.detach())
    return (s_all / den) * route_scale * m, idx


def install_router_moe(M) -> None:
    """MoE.forward = replay.install_arm_moe's forward (same loop, same accumulation order) with the router computed by
    route() from self._rt when set; untouched (the replay forward) when self._rt is None."""
    import torch
    ref = M.MoE.forward

    def forward(self, x, image_mask=None):
        rt = getattr(self, "_rt", None)
        if rt is None:
            return ref(self, x, image_mask)
        arm = self._arm
        shape = x.size()
        x = x.view(-1, self.dim)
        if image_mask is not None and bool(image_mask.any()):
            raise SystemExit("l3b: image tokens in the stream (bias_vl is not trained)")
        g = self.gate
        assert g.norm_topk_prob and g.topk > 1
        c = rt["c"] if (torch.is_grad_enabled() and rt["train"]) else 0
        weights, indices = route(x, rt["W"], rt["b"], arm.bias_add, g.gate_temp, g.route_scale, g.topk, c, g.score_func)
        y = torch.zeros_like(x, dtype=torch.float32)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        table = arm.experts
        for i in range(self.experts_start_idx, self.experts_end_idx):
            if counts[i] == 0:
                continue
            expert = table[i] if table is not None else self.experts[i]
            idx, top = torch.where(indices == i)
            y[idx] += expert(x[idx], weights[idx, top, None])
        if arm.gain != 1.0:
            y *= arm.gain
        y += self.shared_experts(x)
        return y.type_as(x).view(shape)

    M.MoE.forward = forward


class Router:
    """fp32 masters on cuda: W[L] [384, 5120] (bit-exact fp32 of KU312's bf16 gate), b[L] [384] (f32)"""

    def __init__(self, W_: dict, b_: dict, c: int):
        self.W, self.b, self.c = W_, b_, c

    @staticmethod
    def from_build(build: Path = BUILD, device="cuda", src: dict | None = None):
        import torch
        from ops.lib import st_io
        Wd, bd = {}, {}
        for L in range(N_LAYERS):
            if src is not None:
                w, b = src[f"layers.{L}.ffn.gate.weight"], src[f"layers.{L}.ffn.gate.bias"]
                Wd[L] = w.float().to(device).clone(); bd[L] = b.float().to(device).clone()
                continue
            rd = st_io.Reader(build / f"layer-{L:02d}.safetensors")
            w = np.asarray(rd.get(f"layers.{L}.ffn.gate.weight")).view(np.uint16)
            Wd[L] = torch.from_numpy((w.astype(np.uint32) << 16).view(np.float32).copy()).to(device)
            bd[L] = torch.from_numpy(np.asarray(rd.get(f"layers.{L}.ffn.gate.bias"), np.float32).copy()).to(device)
        return Router(Wd, bd, C_EXTRA)

    def params(self):
        return [self.W[L] for L in range(N_LAYERS)], [self.b[L] for L in range(N_LAYERS)]

    def state(self) -> dict:
        out = {}
        for L in range(N_LAYERS):
            out[f"layers.{L}.ffn.gate.weight"] = self.W[L]
            out[f"layers.{L}.ffn.gate.bias"] = self.b[L]
        return out


def save_st(path: Path, tens: dict) -> None:
    from safetensors.torch import save_file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file({k: v.detach().float().cpu().contiguous() for k, v in tens.items()}, str(tmp))
    os.replace(tmp, path)


# ============================================================================ GPU adapter
def make_layers(T, run, gains, router: Router):
    """U312Layers with the router installed: on layer enter, the block's MoE gets _rt = this layer's masters"""
    class RL(T.U312Layers):
        def __init__(self):
            super().__init__(run, BUILD, OVERLAY, gains, token_chunk=8192)
            install_router_moe(self.M)
            self.router, self.train = router, True
            self.checked = set()

        def layer(self, L):
            inner = super().layer(L)
            outer = self

            class C:
                def __enter__(s):
                    f = inner.__enter__()
                    ffn = inner.blk.ffn
                    if L not in outer.checked:     # the replay block's gate is KU312's gate (router init is bit-exact)
                        import torch
                        g = ffn.gate
                        src_w = g.weight.detach().float()
                        if not torch.equal(src_w, outer.router.W[L].detach()) and outer.step0:
                            raise SystemExit(f"L{L}: replay gate weight != KU312 gate (router init)")
                        if not torch.equal(g._bias0.float() if hasattr(g, "_bias0") else g.bias.detach().float(),
                                           outer.router.b[L].detach()) and outer.step0:
                            raise SystemExit(f"L{L}: replay gate bias != KU312 gate bias")
                        outer.checked.add(L)
                    ffn._rt = {"W": outer.router.W[L], "b": outer.router.b[L], "c": outer.router.c, "train": outer.train}
                    return f

                def __exit__(s, *e):
                    try:
                        inner.blk.ffn._rt = None
                    except AttributeError:
                        pass
                    return inner.__exit__(*e)
            return C()
    return RL()


def make_head(T, gains, Wh, t_lp, t_id, run, eps, mask, wtok, grp, sel_stats: list):
    """U312Head variant: loss = weighted kl33 over the divergence-selected tokens (selection from a no-grad pre-pass of
    the same xN, i.e. the current parameters)."""
    import torch

    class H(T.U312Head):
        def _chunk_loss(self, x, g, tl, ti, keep):
            h, pm = T.unpack_x(x, torch.bfloat16)
            hm = torch.sum(pm.unsqueeze(-1) * h.float(), dim=1).to(torch.bfloat16)
            hf = hm.float()
            hn = (g.float() * (hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + self.eps))).to(torch.bfloat16)
            logits = torch.nn.functional.linear(hn.float(), self.W)
            return (kl33(logits, tl, ti) * keep).sum()

        def __call__(self, xN):
            from torch.utils.checkpoint import checkpoint
            dev = xN.device
            # pre-pass (no grad): per-token kl33 under the current parameters
            vals = {}
            with torch.no_grad():
                for r in self.rows:
                    s, gs = self.loc[r], self.gsl(r)
                    n = s.stop - s.start
                    v = np.zeros(n, np.float32)
                    for c0 in range(0, n, self.chunk):
                        c1 = min(n, c0 + self.chunk)
                        ti = torch.from_numpy(np.ascontiguousarray(self.t_id[gs.start + c0:gs.start + c1]).astype(np.int64)).to(dev)
                        tl = torch.from_numpy(np.ascontiguousarray(self.t_lp[gs.start + c0:gs.start + c1])).to(dev).float()
                        xc = xN[0, s.start + c0:s.start + c1]
                        h, pm = T.unpack_x(xc, torch.bfloat16)
                        hm = torch.sum(pm.unsqueeze(-1) * h.float(), dim=1).to(torch.bfloat16).float()
                        hn = (self.g.float() * (hm * torch.rsqrt(hm.square().mean(-1, keepdim=True) + self.eps))).to(torch.bfloat16)
                        v[c0:c1] = kl33(torch.nn.functional.linear(hn.float(), self.W), tl, ti).cpu().numpy()
                    vals[r] = v
            gidx = np.concatenate([np.arange(self.gsl(r).start, self.gsl(r).stop) for r in self.rows])
            allv = np.concatenate([vals[r] for r in self.rows])
            elig = mask[gidx]
            sel = select_top(allv, elig, grp[gidx])
            wsel = np.where(sel, wtok[gidx], 0.0).astype(np.float32)
            sel_stats.append({"eligible": int(elig.sum()), "selected": int(sel.sum()),
                              "kl33_eligible": float(allv[elig].mean()) if elig.any() else None,
                              "kl33_selected": float(allv[sel].mean()) if sel.any() else None,
                              "weight_sum": float(wsel.sum())})
            wfull = np.zeros(len(mask), np.float32)
            wfull[gidx] = wsel
            tot, den = xN.new_zeros((), dtype=torch.float32), float(wsel.sum())
            for r in self.rows:
                s, gs = self.loc[r], self.gsl(r)
                n = s.stop - s.start
                for c0 in range(0, n, self.chunk):
                    c1 = min(n, c0 + self.chunk)
                    keep = torch.from_numpy(np.ascontiguousarray(wfull[gs.start + c0:gs.start + c1])).to(dev)
                    if float(keep.sum()) == 0.0:
                        continue
                    ti = torch.from_numpy(np.ascontiguousarray(self.t_id[gs.start + c0:gs.start + c1]).astype(np.int64)).to(dev)
                    tl = torch.from_numpy(np.ascontiguousarray(self.t_lp[gs.start + c0:gs.start + c1])).to(dev).float()
                    xc = xN[0, s.start + c0:s.start + c1]
                    tot = tot + checkpoint(self._chunk_loss, xc, self.g, tl, ti, keep, use_reentrant=False)
            return tot / max(den, 1e-12)
    return H(gains, Wh, t_lp, t_id, run.rows, run.loc, run.gsl, eps, mask=None)


# ============================================================================ driver (GPU)
def cmd_train(a):
    import torch
    from ops.lib import env, keepset, replay, shards
    import l3_fidelity
    import l3_train as T
    import l3_train_run as TR
    os.environ.get("V41_S1") == TAG or sys.exit("V41_S1 must be l3op (set by l3b_train.sh)")
    r3 = W / "lever3" / "train" / "result.json"
    if not r3.exists() or not L3_BEST.exists():
        sys.exit("STOP: lever 3 training has not finished ($W/lever3/train/result.json + best.safetensors)")
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    l3_fidelity.install()
    OUT.mkdir(parents=True, exist_ok=True)
    keep, fp = keepset.load(BUILD / "keepset.json")
    cdir = W / "s1" / f"corpus_{TAG}"
    man = json.load(open(cdir / "manifest.json"))
    rows = [json.loads(l) for l in open(cdir / "rows.jsonl")]
    if any(R.get("images") for R in rows):
        sys.exit("l3op has image rows: bias_vl would be needed")
    ev = [R for R in rows if R.get("role") == "eval"]
    tr = [R for R in rows if R.get("role") == "train"]
    mask = TR.build_mask(rows, man["tokens_total"])
    wtok, grp = row_weights(rows, man["tokens_total"])
    arm = {"name": "U312g", "keep": keep, "thor_pools": str(BUILD), "overlay": str(OVERLAY)}
    spec_hash = man.get("spec_hash") or man["tokens_sha256"]

    def make_run(name, rws):
        root = OUT / "runs" / name
        root.mkdir(parents=True, exist_ok=True)
        run = replay.prepare(root, [R["row"] for R in rws], [dict(arm)], spec_hash)
        if not (root / "_embed" / "DONE").exists():
            import subprocess
            rc = subprocess.run([sys.executable, "-I", str(REPO / "ops" / "levers" / "l3_train_run.py"), "_embed", str(root)]).returncode
            if rc:
                sys.exit(f"embed {name} rc={rc}")
            (root / "_embed" / "DONE").write_text(env.now())
        return replay.Run(root)

    from safetensors.torch import load_file
    idx = shards.ShardIndex()
    names = TR.gain_names()
    sp = json.load(open(OUT / "state.json")) if (OUT / "state.json").exists() else None
    if sp:
        g0 = load_file(str(OUT / f"step{sp['step']:04d}.gains.safetensors"))
        router = Router.from_build(src=load_file(str(OUT / f"step{sp['step']:04d}.router.safetensors")))
    else:
        g0 = load_file(str(L3_BEST))
        router = Router.from_build()
    gains = {k: g0[k].float().cuda() for k in names}
    for t in list(gains.values()) + router.params()[0] + router.params()[1]:
        t.requires_grad_(True)
    router.c = a.c
    Wp, bp = router.params()
    W0 = {L: v.detach().clone() for L, v in Router.from_build().W.items()}      # KU312 gate, for the changed-row count
    opt = torch.optim.Adam([{"params": list(gains.values()), "lr": LR_GAIN}, {"params": Wp, "lr": LR_W},
                            {"params": bp, "lr": LR_B}])
    if sp:
        opt.load_state_dict(torch.load(OUT / "adam.pt"))
    stop = T.EarlyStop(2, 0.0)
    if sp:
        stop.best, stop.best_step, stop.bad, stop.history = sp["best"], sp["best_step"], sp["bad"], [tuple(x) for x in sp["history"]]
    t_lp = np.load(W / "s1" / f"s03_{TAG}" / "teacher" / "top32_logprob.npy", mmap_mode="r")
    t_id = np.load(W / "s1" / f"s03_{TAG}" / "teacher" / "top32_ids.npy", mmap_mode="r")
    Wh = idx.get("head.weight").float().cuda()
    model = None

    def x0_of(run):
        H, PM = run.files("_embed")
        h = torch.from_numpy(np.ascontiguousarray(H[:])).view(torch.bfloat16).cuda()[None]
        pm = torch.from_numpy(np.ascontiguousarray(PM[:])).cuda()[None]
        return T.pack_x(h, pm)

    def attach(run, step0=False):
        nonlocal model
        if model is None:
            model = make_layers(T, run, gains, router)
        model.run, model.meta, model.step0 = run, {}, step0
        return model

    def evaluate(step0=False):
        run = make_run("eval", ev)
        m = attach(run, step0)
        m.train = False
        hd = T.U312Head(gains, Wh, t_lp, t_id, run.rows, run.loc, run.gsl, model.s03.CFG["norm_eps"], mask=mask)
        t0 = time.time()
        with torch.no_grad():
            x, states = x0_of(run), {}
            for L in range(m.n_layers):
                with m.layer(L) as f:
                    x, pub = f(x, {kd: states[(kd, s)] for kd, s in m.sources(L).items()})
                for kd, t in pub.items():
                    states[(kd, L)] = t
            v = float(hd(x))
        m.train = True
        return v, time.time() - t0

    hist = sp["log"] if sp else []
    step = sp["step"] if sp else 0
    used = sp["tokens"] if sp else 0
    epoch, pos = (sp["epoch"], sp["pos"]) if sp else (0, 0)
    elapsed = sp["elapsed"] if sp else 0.0
    n_max = sp.get("n_max") if sp else None
    t_start = time.time() - elapsed
    if not sp:
        kl0, te = evaluate(step0=True)
        stop.update(0, kl0)
        save_st(OUT / "step0000.gains.safetensors", gains); save_st(OUT / "step0000.router.safetensors", router.state())
        save_st(OUT / "best.gains.safetensors", gains); save_st(OUT / "best.router.safetensors", router.state())
        hist.append({"step": 0, "eval_kl": kl0, "eval_s": te})
        l3 = json.load(open(r3))
        log(f"step 0 (lever 3 best gains + KU312 router) eval KL {kl0:.6f} ({te:.0f}s); lever 3 best eval KL "
            f"{l3.get('best_eval_kl')}")
        if abs(kl0 - float(l3["best_eval_kl"])) > 1e-5:     # registered precondition: the router path is inert at init
            sys.exit(f"STOP: step-0 eval KL {kl0:.6f} != lever 3 best {l3['best_eval_kl']} (router path not inert)")
    by_row = {R["row"]: R for R in rows}
    while True:
        steps = TR.plan_steps(tr, epoch, STEP_TOKENS)
        if pos >= len(steps):
            epoch, pos = epoch + 1, 0
            continue
        srows = [by_row[r] for r in steps[pos]]
        k = sum(TR.n_loss(R) for R in srows)
        if used + k > BUDGET:
            log(f"budget: {used} + {k} > {BUDGET} -> stop"); break
        if n_max is not None and step >= 1 + n_max:
            log(f"cap: budget-cut n_max {n_max} reached -> stop"); break
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        allp = list(gains.values()) + Wp + bp
        acc = [torch.zeros_like(p) for p in allp]
        losses, sels = [], []
        mbs = TR.micro_split(srows, a.micro_tokens)
        # selection is per step: the micro-batches see the step's quartile threshold only approximately (each micro-batch
        # selects within itself, groups kept); weight each micro-batch by its selected weight share
        wsum = []
        for mi, mb in enumerate(mbs):
            run = make_run(f"s{step + 1:04d}_m{mi}", mb)
            m = attach(run)
            for p in allp:
                p.grad = None
            st_ = []
            hd = make_head(T, gains, Wh, t_lp, t_id, run, model.s03.CFG["norm_eps"], mask, wtok, grp, st_)
            l, stt = T.two_pass_backward(m, x0_of(run), hd, a.k, T.Store("cuda", T.XCodec(torch.bfloat16)), device="cuda")
            ws = st_[-1]["weight_sum"]
            wsum.append(ws)
            for i, p in enumerate(allp):
                if p.grad is not None:
                    acc[i] += p.grad * ws
            losses.append((l, ws, stt["peak_act_bytes"])); sels.append(st_[-1])
            log(f"step {step + 1} micro {mi}: loss {l:.6f} sel {st_[-1]['selected']}/{st_[-1]['eligible']} "
                f"w {ws:.0f} peak_act {stt['peak_act_bytes'] / 2**30:.1f} GiB max_alloc "
                f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        tw = max(sum(wsum), 1e-12)
        for i, p in enumerate(allp):
            p.grad = acc[i] / tw
        gnorm = {"gains": float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in gains.values()))),
                 "W": float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in Wp))),
                 "b": float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in bp)))}
        opt.step()
        step += 1; pos += 1; used += k
        t_step = time.time() - t0
        kl, te = evaluate()
        done = stop.update(step, kl)
        save_st(OUT / f"step{step:04d}.gains.safetensors", gains); save_st(OUT / f"step{step:04d}.router.safetensors", router.state())
        if stop.best_step == step:
            save_st(OUT / "best.gains.safetensors", gains); save_st(OUT / "best.router.safetensors", router.state())
        torch.save(opt.state_dict(), OUT / "adam.pt")
        elapsed = time.time() - t_start
        if step == 1 and n_max is None:
            n_max = TR.budget_cut(t_step + te, elapsed, CAP_H)
            log(f"budget-cut rule: t_step {t_step:.0f}s + eval {te:.0f}s, elapsed {elapsed:.0f}s -> {n_max} more steps fit {CAP_H} h")
        dW = int(sum(int((p.detach().to(torch.bfloat16).float() != W0[L]).any(1).sum()) for L, p in enumerate(Wp)))
        hist.append({"step": step, "train_loss": sum(l * w for l, w, _ in losses) / tw, "eval_kl": kl, "loss_tokens": k,
                     "t_step_s": t_step, "eval_s": te, "micro": len(losses), "sel": sels, "grad_norm": gnorm,
                     "bf16_router_rows_changed": dW})
        json.dump({"step": step, "tokens": used, "epoch": epoch, "pos": pos, "elapsed": elapsed, "n_max": n_max,
                   "best": stop.best, "best_step": stop.best_step, "bad": stop.bad, "history": stop.history,
                   "log": hist, "ts": env.now()}, open(OUT / "state.json.tmp", "w"), indent=1)
        os.replace(OUT / "state.json.tmp", OUT / "state.json")
        log(f"step {step}: train {hist[-1]['train_loss']:.6f} eval KL {kl:.6f} (best {stop.best:.6f} @ {stop.best_step}) "
            f"grad {gnorm} tokens {used}/{BUDGET} t_step {t_step:.0f}s elapsed {elapsed / 3600:.2f} h")
        if done:
            log(f"early stop (patience 2) at step {step}"); break
        if elapsed > CAP_H * 3600:
            log(f"{CAP_H} h cap reached"); break
    json.dump({"best_step": stop.best_step, "best_eval_kl": stop.best, "steps": step, "tokens": used, "history": hist,
               "candidate": {"gains": str(OUT / "best.gains.safetensors"), "router": str(OUT / "best.router.safetensors")},
               "ts": env.now()}, open(OUT / "result.json", "w"), indent=1)
    log(f"done: best step {stop.best_step} eval KL {stop.best:.6f}")


# ============================================================================ candidate (CPU)
def cmd_candidate(a):
    """KU312 symlinks + BF16 gains (l3_candidate) + the router override file; thor.json pointed at both"""
    import torch
    from safetensors.torch import load_file, save_file
    import l3_candidate as LC
    gp = OUT / f"{a.step}.gains.safetensors" if a.step == "best" else OUT / f"step{int(a.step):04d}.gains.safetensors"
    rp = OUT / f"{a.step}.router.safetensors" if a.step == "best" else OUT / f"step{int(a.step):04d}.router.safetensors"
    out = Path(a.out)
    info = build_candidate(LC, BUILD, out, load_file(str(gp)), str(gp), load_file(str(rp)), str(rp))
    print(json.dumps(info))


def build_candidate(LC, src: Path, out: Path, gains: dict, gpath: str, router: dict, rpath: str) -> dict:
    import torch
    from safetensors.torch import save_file
    meta0 = json.loads((src / "thor.json").read_text())
    T0 = meta0["tensors"]
    LC.build(src, out, gains, gpath)
    meta = json.loads((out / "thor.json").read_text())
    T_ = meta["tensors"]
    rt, diff = {}, {"W_rows_changed": 0, "b_changed": 0, "pruned_rows_changed": 0}
    for L in range(N_LAYERS):
        wn, bn = f"layers.{L}.ffn.gate.weight", f"layers.{L}.ffn.gate.bias"
        assert T0[wn]["dtype"] == "BF16" and T0[bn]["dtype"] == "F32"
        w = router[wn].float().to(torch.bfloat16).contiguous()
        b = router[bn].float().contiguous()
        assert list(w.shape) == T0[wn]["shape"] and list(b.shape) == T0[bn]["shape"]
        w0 = LC.read_tensor(src, meta0, wn); b0 = LC.read_tensor(src, meta0, bn).float()
        so = LC.read_tensor(src, meta0, f"layers.{L}.ffn.gate.slot_of")
        changed = (w != w0).any(1)
        diff["W_rows_changed"] += int(changed.sum()); diff["b_changed"] += int((b != b0).sum())
        diff["pruned_rows_changed"] += int((changed & (so < 0)).sum() + ((b != b0) & (so < 0)).sum())
        rt[wn], rt[bn] = w, b
    assert diff["pruned_rows_changed"] == 0, "a pruned (non-resident) router row changed"
    save_file(rt, str(out / ROUTER_FILE))
    files = meta["files"]
    assert ROUTER_FILE not in files and ROUTER_FILE < min(f for f in files if f != LC.GAINS_FILE)
    files[ROUTER_FILE] = {"bytes": (out / ROUTER_FILE).stat().st_size, "sha256": LC.sha256_file(out / ROUTER_FILE)}
    for n in rt:
        T_[n] = dict(T_[n], file=ROUTER_FILE)
    meta["lever3b"] = {"router": rpath, "router_sha256": LC.sha256_file(Path(rpath)) if Path(rpath).exists() else None,
                       **diff, "note": "router override file; engine Store first-file-wins, thor2gguf reads tensors[].file"}
    (out / "thor.json").write_text(json.dumps(meta, indent=1))
    return {"lever3": meta["lever3"], "lever3b": meta["lever3b"]}


# ============================================================================ selftest (CPU)
def selftest() -> bool:
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0)
    ok = True
    # 1. route(c=0) == the reference Gate formula (bf16 weight) exactly; route(c=2) forward == route(c=0) on the top 6
    #    and the extra candidates carry exact zero weight
    n, D, E = 64, 32, 24
    x = torch.randn(n, D)
    Wm = (torch.randn(E, D) * 0.05).to(torch.bfloat16).float()
    b = torch.randn(E) * 0.03 + 10.0
    mask = torch.zeros(E); mask[[3, 7, 11]] = float("-inf")
    sc = F.softplus(F.linear(x.float(), Wm.to(torch.bfloat16).float()) / 1.0).sqrt()
    ri = (sc + b + mask).topk(6, -1)[1]
    rw = sc.gather(1, ri); rw /= rw.sum(-1, keepdim=True) + 1e-20; rw *= 1.5
    w0, i0 = route(x, Wm, b, mask, 1.0, 1.5, 6, 0)
    w2, i2 = route(x, Wm.clone().requires_grad_(True), b.clone().requires_grad_(True), mask, 1.0, 1.5, 6, 2)
    r = (torch.equal(i0, ri) and torch.equal(w0, rw) and torch.equal(i2[:, :6], ri) and torch.equal(w2[:, :6].detach(), rw)
         and bool((w2[:, 6:].detach() == 0).all()) and not bool(torch.isin(i2[:, 6:], torch.tensor([3, 7, 11])).any()))
    print(f"[l3b] selftest router_exact {'PASS' if r else 'FAIL'}"); ok &= r
    # 2. bias gradient: zero under the exact formula, non-zero under the surrogate; surrogate grad matches a finite
    #    difference of the SOFT objective (sigma weights in the forward), i.e. the STE derivative is the soft one
    V = torch.randn(E, 5)
    Xo = torch.randn(n, E, 5)                       # "expert outputs" per (token, expert)

    def moe(wts, idx):
        return (wts[..., None] * Xo.gather(1, idx[..., None].expand(-1, -1, 5))).sum(1)
    tgt = torch.randn(n, 5)
    bl = b.clone().requires_grad_(True)
    w_, i_ = route(x, Wm, bl, mask, 1.0, 1.5, 6, 0)
    if w_.requires_grad:                    # the exact formula has no autograd path from b at all
        ((moe(w_, i_) - tgt) ** 2).sum().backward()
    zero_exact = bl.grad is None or float(bl.grad.abs().sum()) == 0.0
    bl2 = b.clone().requires_grad_(True)
    w_, i_ = route(x, Wm, bl2, mask, 1.0, 1.5, 6, 2)
    ((moe(w_, i_) - tgt) ** 2).sum().backward()
    g_ste = bl2.grad.clone()
    nonzero = float(g_ste.abs().sum()) > 0 and float(g_ste[[3, 7, 11]].abs().sum()) == 0.0

    def soft_obj(bb):                       # same candidates/threshold frozen, sigma in the forward
        with torch.no_grad():
            z = F.softplus(F.linear(x, Wm.to(torch.bfloat16).float())).sqrt() + b + mask
            zv, idx = z.topk(8, -1)
            tau = (zv[:, 5] + zv[:, 6]) / 2; ts = (zv[:, 5] - zv[:, 6]).mean().clamp_min(1e-6)
        s_ = F.softplus(F.linear(x, Wm.to(torch.bfloat16).float())).sqrt()
        zz = s_ + bb + mask
        s_all = s_.gather(1, idx); den = s_all[:, :6].sum(-1, keepdim=True) + 1e-20
        sig = torch.sigmoid((zz.gather(1, idx) - tau[:, None]) / ts)
        hard = torch.zeros_like(sig); hard[:, :6] = 1
        wts = (s_all / den) * 1.5 * (hard + sig - sig.detach() * 0 - sig.detach())   # value = hard, grad = sigma'
        return ((moe(wts, idx) - tgt) ** 2).sum()
    bl3 = b.clone().requires_grad_(True)
    soft_obj(bl3).backward()
    agree = torch.allclose(bl3.grad, g_ste, atol=1e-5)
    r = zero_exact and nonzero and agree
    print(f"[l3b] selftest bias_grad {'PASS' if r else 'FAIL'} exact-formula grad zero {zero_exact}, surrogate grad "
          f"|g| {float(g_ste.abs().sum()):.3e} (pruned 0: {float(g_ste[[3, 7, 11]].abs().sum()) == 0.0}), "
          f"matches soft-STE autograd {agree}"); ok &= r
    # 3. STE bf16: forward == bf16 value, gradient identity
    Wl = (torch.randn(4, 8) * 0.03).requires_grad_(True)
    y = ste_bf16(Wl)
    (y * torch.arange(32.).view(4, 8)).sum().backward()
    r = torch.equal(y.detach(), Wl.detach().to(torch.bfloat16).float()) and torch.equal(Wl.grad, torch.arange(32.).view(4, 8))
    print(f"[l3b] selftest ste_bf16 {'PASS' if r else 'FAIL'}"); ok &= r
    # 4. kl33: proper KL on 33 cells (== direct computation), >= 0, == 0 when the student equals the teacher, grad finite
    Vv = 300
    zt = torch.randn(10, Vv, dtype=torch.float64) * 2
    lpt = zt.log_softmax(-1)
    tv, ti = lpt.topk(32, -1)
    kself = kl33(zt, tv, ti)
    zs = (zt + 0.3 * torch.randn(10, Vv, dtype=torch.float64)).requires_grad_(True)
    k = kl33(zs, tv, ti)
    ps = zs.detach().softmax(-1); pt = lpt.exp()
    P = torch.cat([pt.gather(1, ti), (1 - pt.gather(1, ti).sum(-1, keepdim=True))], 1)
    Q = torch.cat([ps.gather(1, ti), (1 - ps.gather(1, ti).sum(-1, keepdim=True))], 1)
    direct = (P * (P.log() - Q.log())).sum(-1)
    k.sum().backward()
    r = bool((kself.abs() < 1e-10).all()) and torch.allclose(k.detach(), direct) and bool((k >= -1e-12).all()) \
        and bool(torch.isfinite(zs.grad).all())
    print(f"[l3b] selftest kl33 {'PASS' if r else 'FAIL'}"); ok &= r
    # 5. selection: top quartile per group, eligibility honoured
    vals = np.arange(100, dtype=np.float32)
    elig = np.ones(100, bool); elig[:10] = False
    grp = np.zeros(100, np.int8); grp[50:] = 1
    s = select_top(vals, elig, grp)
    r = s[:10].sum() == 0 and 9 <= s[10:50].sum() <= 11 and 12 <= s[50:].sum() <= 13 and s[49] and s[99] and not s[30]
    rows = [{"offset": 0, "length": 5, "policy": "on", "src_bucket": "code"},
            {"offset": 5, "length": 5, "policy": "off", "src_bucket": "multilingual"},
            {"offset": 10, "length": 5, "policy": "off", "src_bucket": "agentic"}]
    w, g = row_weights(rows, 15)
    r &= list(w) == [1] * 5 + [2] * 5 + [1] * 5 and list(g) == [0] * 5 + [1] * 10
    print(f"[l3b] selftest selection {'PASS' if r else 'FAIL'} on {s[10:50].sum()} off {s[50:].sum()}"); ok &= r
    # 6. candidate build on a fake KU312: router file overrides, pruned rows untouched, l3_candidate gains file
    import tempfile
    import l3_candidate as LC
    from safetensors.torch import save_file
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); src = td / "src"; src.mkdir()
        gn = LC.gain_names()
        gains = {nm: (1 + 0.1 * torch.randn(8)).to(torch.bfloat16) for nm in gn}
        lay, T_ = {}, {}
        for nm, v in gains.items():
            if nm.startswith("layers."):
                lay[nm] = v
                T_[nm] = {"file": "layer-00.safetensors", "dtype": "BF16", "shape": [8]}
        Ws, Bs = {}, {}
        for L in range(N_LAYERS):
            so = torch.full((E_ALL,), -1, dtype=torch.int32); so[:312] = torch.arange(312, dtype=torch.int32)
            Ws[L] = (torch.randn(E_ALL, 16) * 0.03).to(torch.bfloat16); Bs[L] = torch.randn(E_ALL) + 10
            lay[f"layers.{L}.ffn.gate.weight"], lay[f"layers.{L}.ffn.gate.bias"] = Ws[L], Bs[L]
            lay[f"layers.{L}.ffn.gate.slot_of"] = so
            T_[f"layers.{L}.ffn.gate.weight"] = {"file": "layer-00.safetensors", "dtype": "BF16", "shape": [E_ALL, 16]}
            T_[f"layers.{L}.ffn.gate.bias"] = {"file": "layer-00.safetensors", "dtype": "F32", "shape": [E_ALL]}
            T_[f"layers.{L}.ffn.gate.slot_of"] = {"file": "layer-00.safetensors", "dtype": "I32", "shape": [E_ALL]}
        save_file(lay, str(src / "layer-00.safetensors"))
        save_file({"norm.weight": gains["norm.weight"]}, str(src / "globals.safetensors"))
        T_["norm.weight"] = {"file": "globals.safetensors", "dtype": "BF16", "shape": [8]}
        (src / "keepset.json").write_text("{}")
        files = {f: {"bytes": 0, "sha256": ""} for f in ("layer-00.safetensors", "globals.safetensors")}
        (src / "thor.json").write_text(json.dumps({"format": "thor-v1", "complete": True, "files": files, "tensors": T_}))
        router = {}
        for L in range(N_LAYERS):
            w = Ws[L].float().clone(); bb = Bs[L].clone()
            w[:4] += 0.01; bb[:4] += 0.005                      # resident rows (slot_of >= 0) only
            router[f"layers.{L}.ffn.gate.weight"], router[f"layers.{L}.ffn.gate.bias"] = w, bb
        info = build_candidate(LC, src, td / "cand", {k: v.float() for k, v in gains.items()}, None, router, "r")
        m = json.loads((td / "cand" / "thor.json").read_text())
        r = (info["lever3b"]["W_rows_changed"] == 4 * N_LAYERS and info["lever3b"]["b_changed"] == 4 * N_LAYERS
             and m["tensors"]["layers.3.ffn.gate.weight"]["file"] == ROUTER_FILE
             and m["tensors"]["layers.3.ffn.gate.slot_of"]["file"] == "layer-00.safetensors"
             and sorted(m["files"])[:2] == [LC.GAINS_FILE, ROUTER_FILE])
        bad = {k: v.clone() for k, v in router.items()}
        bad["layers.0.ffn.gate.bias"][380] += 1.0
        try:
            build_candidate(LC, src, td / "bad", {k: v.float() for k, v in gains.items()}, None, bad, "r"); r = False
        except AssertionError:
            pass
    print(f"[l3b] selftest candidate {'PASS' if r else 'FAIL'} {info['lever3b']}"); ok &= r
    print(f"[l3b] selftest {'PASS' if ok else 'FAIL'}")
    return bool(ok)


def cmd_plan(a):
    rows = [json.loads(l) for l in open(W / "s1" / f"corpus_{TAG}" / "rows.jsonl")]
    import l3_train_run as TR
    tr = [R for R in rows if R.get("role") == "train"]
    st = TR.plan_steps(tr, 0, STEP_TOKENS)
    wt = sum(TR.n_loss(R) * (BUCKET_W.get(R.get("src_bucket"), 1.0) if R.get("policy") == "off" else 1.0) for R in tr)
    gm = sum(TR.n_loss(R) * 2.0 for R in tr if R.get("policy") == "off" and R.get("src_bucket") in BUCKET_W)
    print(json.dumps({"steps_epoch0": len(st), "step_loss_tokens": [sum(TR.n_loss(next(R for R in tr if R["row"] == r))
                                                                     for r in s) for s in st],
                      "budget": BUDGET, "general_multilingual_weight_share": gm / wt,
                      "lr": {"gains": LR_GAIN, "W": LR_W, "b": LR_B}, "c": C_EXTRA, "top_frac": TOP_FRAC,
                      "cap_h": CAP_H, "router_params": N_LAYERS * E_ALL * (5120 + 1)}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "plan", "train", "candidate"])
    ap.add_argument("--micro-tokens", type=int, default=8192)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--c", type=int, default=C_EXTRA)
    ap.add_argument("--mem-cap-gib", type=float, default=92.0)
    ap.add_argument("--out")
    ap.add_argument("--step", default="best")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    {"plan": cmd_plan, "train": cmd_train, "candidate": cmd_candidate}[a.cmd](a)


if __name__ == "__main__":
    main()
