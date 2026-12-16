#!/usr/bin/env python3
"""Helper for ops/r1214/build_sweep.sh (CPU only, no torch).

  preflight  --plan P --out OUT          inputs exist (plan, importance banks, lever-1 run, globals shards), disk floor
  step-done  --out OUT --layer L --step S   exit 0 if that step of layer L is recorded done
  mark       --out OUT --layer L --step S [--secs N] [--info JSON]   record a step (atomic JSON ledger)
  layer-ok   --out OUT --layer L         exit 0 iff every recorded artefact of layer L is on disk and consistent:
                                         build layer file in thor.json pools, RTN overlay ledger + file, GPTQ file +
                                         teacher/L ledger entry
  meta       --plan P --out OUT          write OUT/build_1214.json (source revision, plan/alloc sha, per-layer timings,
                                         file shas of the build + both overlays)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import env  # noqa: E402

N_LAYERS = 40
GIB = 1 << 30


def ledger(out: Path) -> env.Ledger:
    return env.Ledger(Path(str(out) + ".sweep") / "steps.json")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def cmd_preflight(a) -> None:
    out = Path(a.out)
    bad = []
    plan = json.load(open(a.plan))
    if plan.get("format") != "s5-plan-1":
        bad.append(f"{a.plan}: not an s5-plan-1 file")
    layers = sorted(int(L) for L in plan["layers"])
    imp = Path(os.environ.get("S5_IMP_WORK", env.WORK))
    for L in layers:
        if not (imp / "s03" / "bank" / f"L{L}.npz").exists():
            bad.append(f"importance bank {imp}/s03/bank/L{L}.npz missing (S5_IMP_WORK)")
            break
    if not (imp / "s1" / "bank").exists():
        print(f"[preflight] note: {imp}/s1/bank absent: importance = s03 bank only (1017 U312 also used S1 g2)")
    lv = Path(os.environ.get("V41_LEVER1_ROOT", env.WORK / "lever1"))
    if not (lv / "config.json").exists() or not (lv / "run" / "run.json").exists():
        bad.append(f"lever-1 run not prepared: {lv}/config.json + run/run.json (l1_gptq_overlay.py prep)")
    for i in (1, 2, 43, 44, 45, 46):
        f = env.SRC / f"model-{i:05d}-of-00048.safetensors"
        if not f.exists():
            bad.append(f"{f} missing (globals / embed)")
    for L in (1, 14):
        if a.layers is not None and L not in a.layers:
            continue
        for p in (env.WORK / "engram_rows" / f"engram_L{L}.v41rows",
                  env.WORK / "engram_small" / f"model-{47 + (L == 14):05d}-of-00048.safetensors"):
            if not p.exists() and not (env.SRC / f"model-{47 + (L == 14):05d}-of-00048.safetensors").exists():
                bad.append(f"{p} missing (Engram L{L})")
    from ops.lib import thor_format as TF  # noqa: F401
    if os.environ.get("S5_DENSE_FROM") != "src":
        bad.append("S5_DENSE_FROM must be src")
    if Path(os.environ.get("V41_D2_MASTER", "")).resolve() != env.SRC.resolve():
        bad.append(f"V41_D2_MASTER must equal V41_SRC ({env.SRC})")
    s1 = os.environ.get("V41_S1", "")
    if not s1:
        bad.append("V41_S1 unset: the lever-1 replay must read an S1 panel ($V41_WORK/s1/corpus_<tag>, s03_<tag>/engram); "
                   "unset it would fall back to $V41_WORK/corpus and the shared ops/logs/s03_ledger.json")
    else:
        for L in (1, 14):
            if (a.layers is None or L in a.layers) and not (env.WORK / "s1" / f"s03_{s1}" / "engram" / f"L{L}_vals.npy").exists():
                bad.append(f"{env.WORK}/s1/s03_{s1}/engram/L{L}_vals.npy missing (s03 unit engram --layer {L})")
    if os.environ.get("S5_NO_POOL") != "1":
        bad.append("S5_NO_POOL must be 1 (POOL384 GPTQ bytes are 1017's)")
    free = shutil.disk_usage(out.parent if not out.exists() else out).free
    print(f"[preflight] plan {a.plan}: {len(layers)} layers; src {env.SRC} rev {env.REVISION}; work {env.WORK}; "
          f"importance {imp}; free {free / GIB:.0f} GiB")
    for b in bad:
        print(f"[preflight] FAIL {b}")
    sys.exit(1 if bad else 0)


def cmd_step_done(a) -> None:
    sys.exit(0 if ledger(Path(a.out)).done(f"L{a.layer}/{a.step}") else 1)


def cmd_mark(a) -> None:
    rec = {"secs": a.secs} if a.secs is not None else {}
    if a.info:
        rec.update(json.loads(a.info))
    ledger(Path(a.out)).finish(f"L{a.layer}/{a.step}", **rec)


def layer_ok(out: Path, L: int) -> list[str]:
    bad = []
    m = json.load(open(out / "thor.json")) if (out / "thor.json").exists() else {}
    f = f"layer-{L:02d}.safetensors"
    if f not in m.get("files", {}) or str(L) not in m.get("pools", {}) or not (out / f).exists() \
            or (out / f).stat().st_size != m["files"][f]["bytes"]:
        bad.append(f"build {f}")
    rtn = Path(os.environ.get("V41_OVERLAY_OUT", out / "overlay_nvfp4")) / f"L{L:02d}.safetensors"
    led = Path(os.environ.get("V41_OVERLAY_LEDGER", str(out) + ".sweep/overlay_ledger.json"))
    if not rtn.exists() or not env.Ledger(led).done(f"L{L}"):
        bad.append(f"rtn {rtn}")
    g = Path(os.environ.get("V41_LEVER1_OUT", out / "overlay_nvfp4_gptq")) / f"L{L:02d}.safetensors"
    lv = Path(os.environ.get("V41_LEVER1_ROOT", env.WORK / "lever1"))
    run_led = env.Ledger(lv / "run" / "ledger.json")
    if not g.exists() or not run_led.done(f"teacher/L{L}") or not run_led.done(f"lever1/L{L}"):
        bad.append(f"gptq {g}")
    return bad


def cmd_layer_ok(a) -> None:
    bad = layer_ok(Path(a.out), a.layer)
    if bad:
        print(f"[sweep] L{a.layer} not complete: {bad}")
    sys.exit(1 if bad else 0)


def cmd_meta(a) -> None:
    out = Path(a.out)
    plan = json.load(open(a.plan))
    m = json.load(open(out / "thor.json"))
    steps = ledger(out).data
    ov = {}
    for k, d in (("overlay_nvfp4", Path(os.environ.get("V41_OVERLAY_OUT", out / "overlay_nvfp4"))),
                 ("overlay_nvfp4_gptq", Path(os.environ.get("V41_LEVER1_OUT", out / "overlay_nvfp4_gptq")))):
        ov[k] = {"dir": str(d), "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(d.glob("*"))
                                          if p.is_file()}}
    rec = {"format": "v41-1214-build-1", "source_repo": env.BASE_REPO, "source_revision": env.REVISION,
           "thor_json_source_revision": m.get("source_revision"), "complete": m.get("complete"),
           "plan": str(a.plan), "plan_sha256": plan.get("sha256"), "alloc_sha256": plan.get("alloc_sha256"),
           "plan_from": plan.get("from"), "keepset_sha256": m.get("keepset_sha256"), "expert_bpw": m.get("expert_bpw"),
           "dense_from": m.get("s5", {}).get("dense_from"), "overlays": ov,
           "lever1_config": json.load(open(Path(os.environ.get("V41_LEVER1_ROOT", env.WORK / "lever1")) / "config.json")),
           "steps": steps, "ts": env.now()}
    if m.get("source_revision") != env.REVISION:
        raise SystemExit(f"thor.json source_revision {m.get('source_revision')} != {env.REVISION}")
    env.atomic_json(out / "build_1214.json", rec)
    print(f"[sweep] wrote {out / 'build_1214.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("preflight"); p.add_argument("--plan", required=True); p.add_argument("--out", required=True)
    p.add_argument("--layers", type=int, nargs="*")
    p = sp.add_parser("step-done"); p.add_argument("--out", required=True); p.add_argument("--layer", type=int, required=True)
    p.add_argument("--step", required=True)
    p = sp.add_parser("mark"); p.add_argument("--out", required=True); p.add_argument("--layer", type=int, required=True)
    p.add_argument("--step", required=True); p.add_argument("--secs", type=float); p.add_argument("--info")
    p = sp.add_parser("layer-ok"); p.add_argument("--out", required=True); p.add_argument("--layer", type=int, required=True)
    p = sp.add_parser("meta"); p.add_argument("--plan", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"preflight": cmd_preflight, "step-done": cmd_step_done, "mark": cmd_mark, "layer-ok": cmd_layer_ok,
     "meta": cmd_meta}[a.cmd](a)


if __name__ == "__main__":
    main()
