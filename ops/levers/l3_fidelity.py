#!/usr/bin/env python3
"""Lever 3 Gate-0 checks 1+2: layer-streamed torch forward of the SHIPPED build (KU312 typed pools + GPTQ NVFP4
overlay) on 2 coverage rows, against the engine's per-token kl32 for the same rows.

  check 1  peak cuda memory of the layer-streamed forward (torch.cuda.max_memory_allocated / reserved per unit,
           plus MemAvailable at the end of each unit), no engine resident (gpuq lane).
  check 2  |mean kl32_torch - mean kl32_engine| <= 0.01 on each row (rule registered in SPRINT_LOG before the run).

Panel: coverage chunk cov_d (teacher top-32 kept at $W/s1/s03_cov_d/teacher; engine U312g kl32 per token at
$W/coverage/score/cov_d/U312g/metrics). Rows 0 and 1 (fixed rule: the first two rows). Replay machinery:
ops/lib/replay (s2lite pattern), arm_layer_for patched for a `thor_pools` arm whose experts come from
ops/levers/l3_thor_d2.layer_experts (D2 on cuda, K-quant/MXFP4_SRC on CPU), FQExpert activation fake-quant.

    l3_fidelity.py run        # one gpuq job: prep, embed, 40 layers, head, compare (resumable: the ledger skips)
    l3_fidelity.py compare    # CPU: compare only
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import env, keepset  # noqa: E402

W = env.WORK
TAG = "cov_d"
ROWS = [0, 1]
BUILD = W / "thor" / "KU312"
OVERLAY = W / "thor" / "overlay_nvfp4_gptq"
# L3_VARIANT=skip (tick 153, 2026-12-06): same run with replay skip_routed=True against the NVMe non-routed source
# cache $W/lever3/src_nonrouted (ops/levers/l3_src_nonrouted.py); compare also checks bit-identity vs the base run.
# L3_VARIANT=torch (tick 167, 2026-12-06, lever 3 blocker B2): as skip, but every unit with kernels="torch" (the path
# the trainer differentiates through); compare also reports torch vs the tilelang skip run per row.
VARIANT = os.environ.get("L3_VARIANT", "")
assert VARIANT in ("", "skip", "torch"), VARIANT
SKIP = VARIANT in ("skip", "torch")
KERNELS = "torch" if VARIANT == "torch" else "tilelang"
SFX = f"_{VARIANT}" if VARIANT else ""
ROOT = W / "lever3" / f"fid{SFX}"
ENGINE = W / "coverage" / "score" / TAG / "U312g" / "metrics"
OUT = W / "lever3" / f"fidelity{SFX}.json"
MEM = W / "lever3" / f"fid{SFX}_mem.jsonl"
SRC = W / "lever3" / "src_nonrouted" if SKIP else W / "fa" / "src_mirror"
TOL = 0.01
N_LAYERS = 40


def log(m):
    env.log(m, "l3-fid")


def install():
    from ops.lib import replay
    sys.path.insert(1, str(REPO / "ops" / "levers"))
    import l3_thor_d2
    ref = replay.arm_layer_for

    def patched(M, args, run, arm, L, observer=None):
        if not arm.get("thor_pools"):
            return ref(M, args, run, arm, L, observer)
        keep = arm["keep"][str(L)]
        ws = l3_thor_d2.layer_experts(Path(arm["thor_pools"]), L, "cuda")
        if sorted(ws) != sorted(keep):
            raise SystemExit(f"L{L}: pool teacher ids != keep-set")
        ex = {t: replay.FQExpert(w["w1"], w["w2"], w["w3"], args.swiglu_limit) for t, w in ws.items()}
        return replay.ArmLayer(args.n_routed_experts, keep, 1.0, ex, observer)
    replay.arm_layer_for = patched


def prepare():
    from ops.lib import replay
    keep, fp = keepset.load(BUILD / "keepset.json")
    m = json.load(open(BUILD / "thor.json"))
    if m["keepset_sha256"] != fp:
        raise SystemExit("KU312 thor.json keepset sha != keepset.json")
    man = json.load(open(W / "s1" / f"corpus_{TAG}" / "manifest.json"))
    arm = {"name": "U312g", "keep": keep, "thor_pools": str(BUILD), "overlay": str(OVERLAY)}
    return replay.prepare(ROOT, ROWS, [arm], man.get("spec_hash") or man["tokens_sha256"])


def mem_record(unit):
    import torch
    a = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) * 1024
    rec = {"unit": unit, "max_alloc": torch.cuda.max_memory_allocated(), "max_reserved": torch.cuda.max_memory_reserved(),
           "mem_available_end": a, "ts": env.now()}
    with open(MEM, "a") as f:
        f.write(json.dumps(rec) + "\n")


def cmd_unit(a):
    from ops.lib import replay
    import torch
    install()
    run = prepare()
    torch.cuda.reset_peak_memory_stats()
    if a.what == "embed":
        replay.unit_embed(run, KERNELS)
    elif a.what == "layer":
        t0 = time.time()
        replay.unit_layer(run, a.layer, KERNELS, 8192, None, skip_routed=SKIP)
        log(f"L{a.layer} unit_layer wall {time.time() - t0:.1f}s (skip_routed={SKIP}, kernels={KERNELS})")
    else:
        replay.unit_head(run, None)
    mem_record(a.what if a.what != "layer" else f"L{a.layer}")


def sub(argv):
    e = dict(os.environ, V41_SRC=str(SRC), V41_S1=TAG)
    t0 = time.time()
    rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *argv], env=e).returncode
    if rc:
        raise SystemExit(f"unit {argv} failed rc={rc} (resumable: rerun)")
    log(f"{' '.join(argv)} done {time.time() - t0:.0f}s")


def cmd_run(a):
    if (ROOT / "DONE").exists():
        return cmd_compare(a)
    ROOT.mkdir(parents=True, exist_ok=True)
    sub(["unit", "embed"])
    for L in range(N_LAYERS):
        sub(["unit", "layer", "--layer", str(L)])
        if L == 0:
            for f in ("h.npy", "pre_mix.npy"):
                (ROOT / "_embed" / f).unlink(missing_ok=True)
    sub(["unit", "head"])
    (ROOT / "DONE").write_text(env.now())
    cmd_compare(a)


def cmd_compare(a):
    rows = []
    for r in ROWS:
        t = np.load(ROOT / "U312g" / "metrics" / f"r{r:05d}.npz")["kl32"].astype(np.float64)
        e = np.load(ENGINE / f"r{r:05d}.npz")["kl32"].astype(np.float64)
        if t.shape != e.shape:
            raise SystemExit(f"row {r}: torch {t.shape} vs engine {e.shape}")
        ok = np.isfinite(t) & np.isfinite(e)
        d = float(t[ok].mean() - e[ok].mean())
        rows.append({"row": r, "n": int(ok.sum()), "kl32_torch": float(t[ok].mean()), "kl32_engine": float(e[ok].mean()),
                     "diff": d, "abs_tok_diff_mean": float(np.abs(t[ok] - e[ok]).mean()),
                     "corr": float(np.corrcoef(t[ok], e[ok])[0, 1]), "pass": abs(d) <= TOL})
    mem = [json.loads(x) for x in open(MEM)] if MEM.exists() else []
    ident, vs_tl = None, None
    if VARIANT == "torch":
        tl = W / "lever3" / "fid_skip" / "U312g" / "metrics"
        vs_tl = []
        for r in ROWS:
            t = np.load(ROOT / "U312g" / "metrics" / f"r{r:05d}.npz")["kl32"].astype(np.float64)
            b = np.load(tl / f"r{r:05d}.npz")["kl32"].astype(np.float64)
            ok = np.isfinite(t) & np.isfinite(b)
            vs_tl.append({"row": r, "kl32_torch": float(t[ok].mean()), "kl32_tilelang": float(b[ok].mean()),
                          "diff": float(t[ok].mean() - b[ok].mean()), "abs_tok_diff_mean": float(np.abs(t[ok] - b[ok]).mean()),
                          "max_tok_diff": float(np.abs(t[ok] - b[ok]).max()), "corr": float(np.corrcoef(t[ok], b[ok])[0, 1])})
    elif SKIP:
        base = W / "lever3" / "fid" / "U312g" / "metrics"
        ident = {r: bool(np.array_equal(np.load(ROOT / "U312g" / "metrics" / f"r{r:05d}.npz")["kl32"],
                                        np.load(base / f"r{r:05d}.npz")["kl32"])) for r in ROWS}
    res = {"check2": {"tol": TOL, "rows": rows, "pass": all(x["pass"] for x in rows)},
           "check1": {"peak_alloc_gib": max((m["max_alloc"] for m in mem), default=0) / 2**30,
                      "peak_reserved_gib": max((m["max_reserved"] for m in mem), default=0) / 2**30,
                      "min_mem_available_end_gib": min((m["mem_available_end"] for m in mem), default=0) / 2**30,
                      "units": len(mem)},
           "bit_identical_to_base": ident, "torch_vs_tilelang_skip": vs_tl, "kernels": KERNELS, "skip_routed": SKIP, "src": str(SRC),
           "build": str(BUILD), "overlay": str(OVERLAY), "panel": TAG, "engine_metrics": str(ENGINE), "ts": env.now()}
    env.atomic_json(OUT, res)
    print(json.dumps(res, indent=1))
    log(f"compare: check2 {'PASS' if res['check2']['pass'] else 'FAIL'} "
        f"{[(x['row'], round(x['diff'], 4)) for x in rows]}; peak alloc {res['check1']['peak_alloc_gib']:.1f} GiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "unit", "compare"])
    ap.add_argument("what", nargs="?", choices=["embed", "layer", "head"])
    ap.add_argument("--layer", type=int)
    a = ap.parse_args()
    {"run": cmd_run, "unit": cmd_unit, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
