#!/usr/bin/env python3
"""Lever 3 training driver (option A, REGISTERED SPRINT_LOG 2026-12-07 tick 168). GPU, one gpuq job (l3_train.sh).
Preconditions (asserted): $W/lever3/fdcheck_off.json pass == true; s03 teacher pass on corpus_l3op complete
($W/s1/s03_l3op/teacher + engram, STATUS line l3op s03_rc=0).

STREAM   V41_S1=l3op (ONE S1 corpus from l3_onpolicy pack): rows carry policy/role/prompt_tokens.
         eval rows = role "eval" (12, never trained); train rows = role "train".
MASK     position t predicts token t+1, so an on-policy row's loss positions are [prompt_tokens - 1, length): the last
         prompt position (predicting the first generated token) onward; off-policy rows: every position.
STEP     one Adam step (lr 1e-3, the 169 RMSNorm gains only) per STEP_TOKENS = 65,536 loss tokens (whole rows, seeded
         order per epoch, seed 0 + epoch). If one two-pass over the whole step does not fit (--micro-tokens), the step
         is split into micro-batches and the gradients are accumulated weighted by loss tokens (= the gradient of the
         step's mean loss; the Adam step count is unchanged). Budget 300,000 loss tokens (consumed per step).
EVAL     held-in KL (training loss definition, same mask) on the 12 eval rows at step 0 (before any update) and after
         every step; EarlyStop(patience 2, min_delta 0); the BEST evaluation's gains are the candidate
         ($W/lever3/train/best.safetensors); step 0 = the unmodified gains.
CAP      24 h GPU wall (training + evals). After the timed first step: n_max = floor((24 h - elapsed) / t_step) more
         steps (budget-cut rule, logged before step 2).
RESUME   $W/lever3/train/state.json + step<NNNN>.safetensors + adam.pt after every step; a restart continues there.
MEMORY   torch.cuda.set_per_process_memory_fraction caps the process at --mem-cap-gib (default 92 GiB): an overrun
         raises CUDA OOM in this process instead of exhausting Thor's unified memory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "ops" / "levers"))
import numpy as np  # noqa: E402

STEP_TOKENS, BUDGET, LR, CAP_H, SEED = 65_536, 300_000, 1e-3, 24.0, 0
KV_SRC = (2, 8, 14, 20)
TAG = "l3op"


def log(m):
    print(f"[l3-train] {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {m}", flush=True)


# ----------------------------------------------------------------------------- pure helpers (selftested)
def gain_names(n_layers: int = 40) -> list[str]:
    """the 169 trainable gains (LEVER3_PLAN B3 table)"""
    out = []
    for L in range(n_layers):
        out += [f"layers.{L}.attn_norm.weight", f"layers.{L}.ffn_norm.weight", f"layers.{L}.attn.q_norm.weight",
                f"layers.{L}.attn.kv_norm.weight"]
        if L in KV_SRC:
            out += [f"layers.{L}.attn.compressor.norm.weight", f"layers.{L}.attn.indexer.k_norm.weight"]
    return out + ["norm.weight"]


def loss_positions(row: dict) -> tuple[int, int]:
    """local [start, end) loss positions of a row"""
    if row.get("policy", "on") == "on":
        return max(int(row["prompt_tokens"]) - 1, 0), int(row["length"])
    return 0, int(row["length"])


def n_loss(row: dict) -> int:
    a, b = loss_positions(row)
    return b - a


def build_mask(rows: list[dict], total: int) -> np.ndarray:
    m = np.zeros(total, np.bool_)
    for R in rows:
        a, b = loss_positions(R)
        m[R["offset"] + a:R["offset"] + b] = True
    return m


def plan_steps(train: list[dict], epoch: int, step_tokens: int = STEP_TOKENS) -> list[list[int]]:
    """seeded (SEED + epoch) order, whole rows, greedy fill to <= step_tokens loss tokens (a row larger than a step
    is a step of its own). Returns lists of row indices."""
    order = np.random.default_rng(SEED + epoch).permutation(len(train))
    steps, cur, n = [], [], 0
    for i in order:
        k = n_loss(train[i])
        if cur and n + k > step_tokens:
            steps.append(cur); cur, n = [], 0
        cur.append(int(train[i]["row"])); n += k
    if cur:
        steps.append(cur)
    return steps


def micro_split(rows: list[dict], micro_tokens: int) -> list[list[dict]]:
    """split a step's rows into micro-batches of <= micro_tokens TOTAL tokens (rows whole)"""
    out, cur, n = [], [], 0
    for R in rows:
        if cur and n + R["length"] > micro_tokens:
            out.append(cur); cur, n = [], 0
        cur.append(R); n += R["length"]
    if cur:
        out.append(cur)
    return out


def budget_cut(t_step_s: float, elapsed_s: float, cap_h: float = CAP_H) -> int:
    """registered rule: how many MORE steps fit the cap after the timed first step"""
    return max(0, int((cap_h * 3600 - elapsed_s) // max(t_step_s, 1e-9)))


# ----------------------------------------------------------------------------- GPU driver
def main(a):
    from ops.lib import env, keepset
    W = env.WORK
    os.environ["V41_S1"] == TAG or sys.exit("V41_S1 must be l3op (set by l3_train.sh)")
    fd = json.load(open(W / "lever3" / "fdcheck_off.json"))
    own = W / "lever3" / "owner_l3_train_ok.json"   # OWNER OVERRIDE 2026-12-07 ("L3 TRAIN OK"; see l3_train.sh)
    if fd.get("pass") is not True and not (own.exists() and json.load(open(own)).get("decision") == "L3 TRAIN OK"):
        sys.exit("STOP: FD backward check did not PASS ($W/lever3/fdcheck_off.json): training blocked")
    st_ = [l for l in open(W / "s1" / "STATUS") if f" {TAG} s03_rc=0" in l]
    if not st_:
        sys.exit(f"STOP: no completed s03 pass for {TAG} in $W/s1/STATUS")
    import torch
    from ops.lib import replay, shards
    import l3_fidelity
    import l3_train as T
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    l3_fidelity.install()
    BUILD, OVERLAY = W / "thor" / "KU312", W / "thor" / "overlay_nvfp4_gptq"
    OUT = W / "lever3" / "train"
    OUT.mkdir(parents=True, exist_ok=True)
    keep, fp = keepset.load(BUILD / "keepset.json")
    if json.load(open(BUILD / "thor.json"))["keepset_sha256"] != fp:
        sys.exit("KU312 thor.json keepset sha != keepset.json")
    cdir = W / "s1" / f"corpus_{TAG}"
    man = json.load(open(cdir / "manifest.json"))
    rows = [json.loads(l) for l in open(cdir / "rows.jsonl")]
    ev = [R for R in rows if R.get("role") == "eval"]
    tr = [R for R in rows if R.get("role") == "train"]
    assert len(ev) == 12 and tr, (len(ev), len(tr))
    mask = build_mask(rows, man["tokens_total"])
    arm = {"name": "U312g", "keep": keep, "thor_pools": str(BUILD), "overlay": str(OVERLAY)}
    spec_hash = man.get("spec_hash") or man["tokens_sha256"]

    def make_run(name, rws):
        root = OUT / "runs" / name
        root.mkdir(parents=True, exist_ok=True)
        run = replay.prepare(root, [R["row"] for R in rws], [dict(arm)], spec_hash)
        if not (root / "_embed" / "DONE").exists():
            rc = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "_embed", str(root)]).returncode
            if rc:
                sys.exit(f"embed {name} rc={rc}")
            (root / "_embed" / "DONE").write_text(env.now())
        return replay.Run(root)

    idx = shards.ShardIndex()
    names = gain_names()
    sp = json.load(open(OUT / "state.json")) if (OUT / "state.json").exists() else None
    src = OUT / f"step{sp['step']:04d}.safetensors" if sp else None
    if src:
        from safetensors.torch import load_file
        g0 = load_file(str(src))
        gains = {k: g0[k].float().cuda() for k in names}
    else:
        gains = {k: idx.get(k).float().cuda() for k in names}
    for g in gains.values():
        g.requires_grad_(True)
    opt = torch.optim.Adam(list(gains.values()), lr=LR)
    if sp:
        opt.load_state_dict(torch.load(OUT / "adam.pt"))
    stop = T.EarlyStop(2, 0.0)
    if sp:
        stop.best, stop.best_step, stop.bad, stop.history = sp["best"], sp["best_step"], sp["bad"], [tuple(x) for x in sp["history"]]
    t_lp = np.load(Path(env.WORK) / "s1" / f"s03_{TAG}" / "teacher" / "top32_logprob.npy", mmap_mode="r")
    t_id = np.load(Path(env.WORK) / "s1" / f"s03_{TAG}" / "teacher" / "top32_ids.npy", mmap_mode="r")
    Wh = idx.get("head.weight").float().cuda()
    model = None

    def x0_of(run):
        H, PM = run.files("_embed")
        h = torch.from_numpy(np.ascontiguousarray(H[:])).view(torch.bfloat16).cuda()[None]
        pm = torch.from_numpy(np.ascontiguousarray(PM[:])).cuda()[None]
        return T.pack_x(h, pm)

    def attach(run):
        nonlocal model
        if model is None:
            model = T.U312Layers(run, BUILD, OVERLAY, gains, token_chunk=8192)
        model.run, model.meta = run, {}
        return model

    def head_for(run):
        return T.U312Head(gains, Wh, t_lp, t_id, run.rows, run.loc, run.gsl, model.s03.CFG["norm_eps"], mask=mask)

    def evaluate():
        run = make_run("eval", ev)
        m = attach(run)
        hd = head_for(run)
        t0 = time.time()
        with torch.no_grad():
            x, states = x0_of(run), {}
            for L in range(m.n_layers):
                with m.layer(L) as f:
                    x, pub = f(x, {kd: states[(kd, s)] for kd, s in m.sources(L).items()})
                for kd, t in pub.items():
                    states[(kd, L)] = t
            v = float(hd(x))
        return v, time.time() - t0

    hist = sp["log"] if sp else []
    step = sp["step"] if sp else 0
    used = sp["tokens"] if sp else 0
    epoch, pos = (sp["epoch"], sp["pos"]) if sp else (0, 0)
    elapsed = sp["elapsed"] if sp else 0.0
    n_max = sp.get("n_max") if sp else None
    t_start = time.time() - elapsed
    if not sp:
        kl0, te = evaluate()
        stop.update(0, kl0)
        T.save_gains(OUT / "step0000.safetensors", gains)
        T.save_gains(OUT / "best.safetensors", gains)
        hist.append({"step": 0, "eval_kl": kl0, "eval_s": te})
        log(f"step 0 (unmodified gains) eval KL {kl0:.6f} ({te:.0f}s)")
    by_row = {R["row"]: R for R in rows}
    while True:
        steps = plan_steps(tr, epoch)
        if pos >= len(steps):
            epoch, pos = epoch + 1, 0
            continue
        srows = [by_row[r] for r in steps[pos]]
        k = sum(n_loss(R) for R in srows)
        if used + k > BUDGET:
            log(f"budget: {used} + {k} > {BUDGET} loss tokens -> stop"); break
        if n_max is not None and step >= 1 + n_max:
            log(f"cap: budget-cut n_max {n_max} reached -> stop"); break
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        acc = {kk: torch.zeros_like(g) for kk, g in gains.items()}
        losses = []
        for mi, mb in enumerate(micro_split(srows, a.micro_tokens)):
            run = make_run(f"s{step + 1:04d}_m{mi}", mb)
            m = attach(run)
            for g in gains.values():
                g.grad = None
            l, stt = T.two_pass_backward(m, x0_of(run), head_for(run), a.k,
                                         T.Store("cuda", T.XCodec(torch.bfloat16)), device="cuda")
            wgt = sum(n_loss(R) for R in mb) / k
            for kk, g in gains.items():
                if g.grad is not None:
                    acc[kk] += g.grad * wgt
            losses.append((l, wgt, stt["peak_act_bytes"]))
            log(f"step {step + 1} micro {mi}: loss {l:.6f} weight {wgt:.3f} peak_act {stt['peak_act_bytes'] / 2**30:.1f} GiB "
                f"max_alloc {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        for kk, g in gains.items():
            g.grad = acc[kk]
        opt.step()
        step += 1; pos += 1; used += k
        t_step = time.time() - t0
        kl, te = evaluate()
        done = stop.update(step, kl)
        T.save_gains(OUT / f"step{step:04d}.safetensors", gains)
        if stop.best_step == step:
            T.save_gains(OUT / "best.safetensors", gains)
        torch.save(opt.state_dict(), OUT / "adam.pt")
        elapsed = time.time() - t_start
        if step == 1 and n_max is None:
            n_max = budget_cut(t_step + te, elapsed)
            log(f"budget-cut rule: t_step {t_step:.0f}s + eval {te:.0f}s, elapsed {elapsed:.0f}s -> {n_max} more steps "
                f"fit the {CAP_H} h cap")
        hist.append({"step": step, "train_loss": sum(l * w for l, w, _ in losses), "eval_kl": kl, "loss_tokens": k,
                     "t_step_s": t_step, "eval_s": te, "micro": len(losses)})
        json.dump({"step": step, "tokens": used, "epoch": epoch, "pos": pos, "elapsed": elapsed, "n_max": n_max,
                   "best": stop.best, "best_step": stop.best_step, "bad": stop.bad, "history": stop.history,
                   "log": hist, "ts": env.now()}, open(OUT / "state.json.tmp", "w"), indent=1)
        os.replace(OUT / "state.json.tmp", OUT / "state.json")
        log(f"step {step}: train {hist[-1]['train_loss']:.6f} eval KL {kl:.6f} (best {stop.best:.6f} @ {stop.best_step}) "
            f"tokens {used}/{BUDGET} t_step {t_step:.0f}s elapsed {elapsed / 3600:.2f} h")
        if done:
            log(f"early stop (patience 2) at step {step}"); break
        if elapsed > CAP_H * 3600:
            log("24 h cap reached"); break
    json.dump({"best_step": stop.best_step, "best_eval_kl": stop.best, "steps": step, "tokens": used,
               "history": hist, "candidate": str(OUT / "best.safetensors"), "ts": env.now()},
              open(OUT / "result.json", "w"), indent=1)
    log(f"done: best step {stop.best_step} eval KL {stop.best:.6f} -> {OUT / 'best.safetensors'}")


def embed(root):
    from ops.lib import replay
    import l3_fidelity
    l3_fidelity.install()
    replay.unit_embed(replay.Run(Path(root)), "torch")


def selftest() -> bool:
    ok = True
    n = gain_names()
    r = len(n) == 169 and len(set(n)) == 169 and n[-1] == "norm.weight"
    print(f"[l3-train] selftest names {'PASS' if r else 'FAIL'} ({len(n)})"); ok &= r
    on = {"row": 0, "offset": 100, "length": 50, "policy": "on", "prompt_tokens": 20}
    off = {"row": 1, "offset": 150, "length": 30, "policy": "off", "prompt_tokens": 0}
    m = build_mask([on, off], 200)
    r = (loss_positions(on) == (19, 50) and n_loss(on) == 31 and n_loss(off) == 30 and m.sum() == 61
         and not m[118] and m[119] and m[149] and m[150] and m[179] and not m[180] and not m[99])
    print(f"[l3-train] selftest mask {'PASS' if r else 'FAIL'}"); ok &= r
    rng = np.random.default_rng(1)
    tr = [{"row": i, "offset": 0, "length": int(L), "policy": "on" if i % 2 else "off", "prompt_tokens": 100}
          for i, L in enumerate(rng.integers(500, 8192, 60))]
    st = plan_steps(tr, 0)
    flat = sorted(x for s in st for x in s)
    sizes = [sum(n_loss(tr[i]) for i in s) for s in st]
    r = flat == list(range(60)) and all(z <= STEP_TOKENS for z in sizes) and plan_steps(tr, 0) == st and plan_steps(tr, 1) != st
    print(f"[l3-train] selftest steps {'PASS' if r else 'FAIL'} n={len(st)} sizes={sizes}"); ok &= r
    mb = micro_split([tr[i] for i in st[0]], 16384)
    r = sum(len(x) for x in mb) == len(st[0]) and all(sum(R["length"] for R in x) <= 16384 or len(x) == 1 for x in mb)
    print(f"[l3-train] selftest micro {'PASS' if r else 'FAIL'} {len(mb)}"); ok &= r
    r = budget_cut(3600, 3600) == 23 and budget_cut(30000, 3600) == 2 and budget_cut(90000, 0) == 0
    print(f"[l3-train] selftest budget_cut {'PASS' if r else 'FAIL'}"); ok &= r
    print(f"[l3-train] selftest driver {'PASS' if ok else 'FAIL'}")
    return bool(ok)


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        sys.exit(0 if selftest() else 1)
    if sys.argv[1:2] == ["_embed"]:
        embed(sys.argv[2]); sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--micro-tokens", type=int, default=65_536)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--mem-cap-gib", type=float, default=92.0)
    main(ap.parse_args())
