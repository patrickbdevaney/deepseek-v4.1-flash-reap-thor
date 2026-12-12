#!/usr/bin/env python3
"""Wave B1 Gate 0: the U384 oracle (+ wave A5 TempQuant on the same pass). REGISTERED in docs/SPRINT_LOG.md before data.

QUESTION  How much of U312g's remaining divergence from the unpruned teacher is due to the 72 pruned experts per layer?
          U384 = U312 with all 384 experts resident at U312's expert quant: KU312's typed pools (D2 IQ1_M + the few
          IQ2/MXFP4/K-quant protected slots, l3_thor_d2.layer_experts) + the 72 pruned experts at D2 IQ1_M written by
          ops/levers/g0_tail.py with the S5 quantizer itself (bit-identical to KU312's IQ1_M bytes on re-quantized kept
          experts: $W/gate0/tail_verify.json). Router: the teacher gate, no keep-set mask (all 384 selectable). Dense:
          the GPTQ NVFP4 overlay (U312g's). So U384r - U312r isolates the pruned-expert tier (wave C's ceiling).
HARNESS   layer-streamed torch replay (ops/lib/replay; l3_fidelity skip variant: tilelang kernels, skip_routed=True,
          V41_SRC = $W/lever3/src_nonrouted, token chunk 8192), two arms per stream: U312r (KU312 keep-set) and U384r.
          The engine cannot hold 384 experts, so the engine is used only as the VALIDITY control: U312r must reproduce
          the engine's cached U312g kl32 on the same rows (registered tolerance).
STREAMS   the 12 fixed gguf_validate rows (ops/gguf/validate.py row_set; old_confirm rows 498/499 via the mini stream g0old,
          ops/levers/g0_prep.py) + the coverage panel (cov_a..cov_d, every row: 160 subdomains, 320,410 tokens).
          One replay run dir per stream: $W/gate0/run/<tag> (pilot: $W/gate0/pilot/cov_d).
METRICS   per token kl32 / top1 / nll exactly as replay.unit_head; for U312r also, for T in GRID (0.70 .. 1.30 step
          0.01): klT [n, 61] = kl32 of softmax(z / T) and k33T [n, 61] = the 33-bucket KL (teacher top-32 + one tail
          bucket for the teacher mass outside its top-32) -> TempQuant. The fit uses k33 because kl32 is a PARTIAL sum
          of KL terms (not a divergence): it rewards sharpening whenever the top-32 mass is < 1 (selftest: a student
          1.25x over-confident fits T* 1.01 on kl32, ~1.25 on k33).

  pilot        GPU: cov_d row 0, both arms, 40 layers + head; per-unit timing -> $W/gate0/pilot.json + the estimate
  run          GPU: every stream, layer-major inside disk-bounded stream groups (resumable via the replay ledgers)
  all          GPU: pilot -> estimate -> STOP if estimate > CAP_H (registered) else run
  report       CPU: validity, U384-U312 gap (12 rows + coverage per subdomain/family), decision, TempQuant fit
  unit ...     internal (one subprocess per (stream, layer) unit; V41_S1 set by the driver)
  plan         CPU: streams, rows, token counts, disk groups (no GPU)
  selftest     CPU: report statistics + TempQuant fit + grouping on synthetic data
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
sys.path.insert(1, str(REPO / "ops" / "levers"))
from ops.lib import env  # noqa: E402

W = env.WORK
BUILD = W / "thor" / "KU312"
OVERLAY = W / "thor" / "overlay_nvfp4_gptq"
TAIL = Path(os.environ.get("G0_TAIL", "/media/patrickd/Seagate Portable Drive/v41_staging/gate0/tail384"))
SRC = W / "lever3" / "src_nonrouted"
OUT = W / "gate0"
RUNS = OUT / "run"
PILOT_ROOT = OUT / "pilot"
AB = W / "lever2" / "ab"
COV_SCORE = W / "coverage" / "score"
FID_SKIP = W / "lever3" / "fid_skip" / "U312g" / "metrics"
KERNELS, CHUNK, N_LAYERS = "tilelang", 8192, 40
ARM312, ARM384 = "U312r", "U384r"
GRID = np.round(np.arange(0.70, 1.3001, 0.01), 2)
I1 = int(np.argmin(np.abs(GRID - 1.0)))
VALIDATE = ["dsml50k", "full_a", "full_b", "full_d", "full_e", "old_confirm"]
COVER = ["cov_a", "cov_b", "cov_c", "cov_d"]
OLD_TAG, OLD_ROWS = "g0old", (498, 499)
# ---- registered constants (SPRINT_LOG Gate 0 registration) ----
SEED, DRAWS = 1207, 10_000
VALID_TOL = 0.01            # |mean kl32 U312r - mean kl32 engine U312g| per panel (12-row set; coverage panel)
PILOT_TOL = 0.001           # pilot P0: U312r cov_d r0 vs $W/lever3/fid_skip (same harness, same row)
CAP_H = 12.0                # the full run starts only if the pilot-based estimate is <= this
WAVE_C_MIN = 0.0172         # primary: coverage subdomain-mean gap D >= lever 1's shipped effect, CI lo > 0
FAMILY_MIN = 0.05           # secondary: pre-named concentration (~10% of U312g's median subdomain k 0.47), CI lo > 0
PRENAMED = ["code:Rust", "hdl:Verilog", "hdl:VHDL"]
BYTES_PER_TOK_ARM = 4 * 5120 * 2 + 4 * 4      # replay.bytes_per_arm
STATE_OVERHEAD = 1.15                          # per-arm published states (kv/ik/topk) + journals, estimate
NVME_FLOOR_GIB = 60.0


def log(m):
    env.log(m, "gate0")


# ============================================================================ streams
def validate_rows() -> list[tuple[str, int]]:
    """the 12 fixed rows, as ops/gguf/validate.py row_set() (control U312g at $W/lever2/ab)"""
    out = []
    for p in VALIDATE:
        rs = sorted(int(f.stem[1:]) for f in (AB / p / "U312g" / "metrics").glob("r*.npz"))
        out += [(p, r) for r in rs[:2]]
    if len(out) != 12:
        raise SystemExit(f"validate rows: {len(out)} != 12")
    return out


def coverage_rows(tag: str) -> list[int]:
    rows = [json.loads(l) for l in open(W / "s1" / f"corpus_{tag}" / "rows.jsonl")]
    return list(range(len(rows)))


def streams() -> list[dict]:
    """[{tag, rows (replay row ids), panel, engine_root, engine_rows (control row ids), corpus, engine_corpus}]"""
    out = []
    for p, r in validate_rows():
        tag = OLD_TAG if p == "old_confirm" else p
        e_row = r
        rr = r - OLD_ROWS[0] if p == "old_confirm" else r
        if p == "old_confirm" and r not in OLD_ROWS:
            raise SystemExit(f"old_confirm row {r} not in the g0old stream {OLD_ROWS}")
        s = next((x for x in out if x["tag"] == tag), None)
        if s is None:
            s = {"tag": tag, "panel": p, "set": "validate", "rows": [], "engine_rows": [],
                 "engine_root": str(AB / p), "engine_arm": "U312g",
                 "engine_corpus": str(W / "corpus" if p == "old_confirm" else W / "s1" / f"corpus_{p}"),
                 "engine_s03": str(W / "s03" if p == "old_confirm" else W / "s1" / f"s03_{p}")}
            out.append(s)
        s["rows"].append(rr); s["engine_rows"].append(e_row)
    for t in COVER:
        rs = coverage_rows(t)
        out.append({"tag": t, "panel": t, "set": "coverage", "rows": rs, "engine_rows": rs,
                    "engine_root": str(COV_SCORE / t), "engine_arm": "U312g",
                    "engine_corpus": str(W / "coverage" / f"corpus_{t}"), "engine_s03": str(W / "s1" / f"s03_{t}")})
    return out


def stream_tokens(tag: str, rows: list[int]) -> int:
    rr = [json.loads(l) for l in open(W / "s1" / f"corpus_{tag}" / "rows.jsonl")]
    return sum(int(rr[r]["length"]) for r in rows)


def stream_gib(T: int) -> float:
    return 2 * T * BYTES_PER_TOK_ARM * STATE_OVERHEAD / 2**30


def groups(sts: list[dict], budget_gib: float) -> list[list[dict]]:
    """layer-major stream groups: consecutive streams whose summed replay disk fits budget_gib (order kept: the
    12-row panels first, then the coverage chunks). A single stream larger than the budget -> SystemExit."""
    out, cur, g = [], [], 0.0
    for s in sts:
        need = stream_gib(s["T"])
        if need > budget_gib:
            raise SystemExit(f"stream {s['tag']} needs {need:.1f} GiB > disk budget {budget_gib:.1f} GiB")
        if cur and g + need > budget_gib:
            out.append(cur); cur, g = [], 0.0
        cur.append(s); g += need
    if cur:
        out.append(cur)
    return out


def nvme_free_gib() -> float:
    st = os.statvfs(str(W))
    return st.f_bavail * st.f_frsize / 2**30


def budget() -> float:
    b = float(os.environ.get("G0_STREAM_BUDGET_GIB", "40"))
    return min(b, nvme_free_gib() - NVME_FLOOR_GIB - 3.0)


# ============================================================================ arms (GPU side)
def arms():
    from ops.lib import keepset
    keep, fp = keepset.load(BUILD / "keepset.json")
    if json.load(open(BUILD / "thor.json"))["keepset_sha256"] != fp:
        raise SystemExit("KU312 thor.json keepset sha != keepset.json")
    tj = json.load(open(TAIL / "tail.json"))
    if tj["keepset_sha256"] != fp:
        raise SystemExit("tail keepset sha != KU312's")
    all384 = {str(L): list(range(384)) for L in range(N_LAYERS)}
    return [{"name": ARM312, "keep": keep, "thor_pools": str(BUILD), "overlay": str(OVERLAY)},
            {"name": ARM384, "keep": all384, "thor_pools": str(BUILD), "tail": str(TAIL), "overlay": str(OVERLAY)}]


def tail_experts(L: int, swiglu_limit: float, device="cuda") -> dict:
    """{teacher id: FQExpert} of the 72 tail experts of layer L (D2 IQ1_M -> bf16 on device)"""
    import torch
    import l3_thor_d2 as TD
    from ops.lib import replay, st_io
    from ops.s5 import quant as Q
    levels = TD._levels(json.load(open(BUILD / "thor.json")))
    rd = st_io.Reader(TAIL / f"L{L:02d}.safetensors")
    if rd.meta.get("qtype") != "D2_IQ1_M":
        raise SystemExit(f"tail L{L}: qtype {rd.meta.get('qtype')}")
    ids = rd.get("tail.teacher").tolist()
    out = {}
    for j, e in enumerate(ids):
        ws = {}
        for p in ("w1", "w3", "w2"):
            o, i = Q.SHAPE[p]
            arr = np.ascontiguousarray(np.asarray(rd.get(f"tail.{p}")[j])).reshape(-1)
            ws[p] = TD.D.part_dequant_t(torch.from_numpy(arr.copy()).to(device), "D2_IQ1_M", o, i, levels).to(torch.bfloat16)
        out[int(e)] = replay.FQExpert(ws["w1"], ws["w2"], ws["w3"], swiglu_limit)
    return out


_CACHE: dict = {}
TIMING: dict = {"fwd": {}, "tok": {}, "setup": {}}


def install():
    """arm_layer_for for thor_pools arms (+ tail), with a per-process expert cache shared by both arms; forward_row timed"""
    from ops.lib import replay
    import l3_thor_d2
    ref = replay.arm_layer_for

    def patched(M, args, run, arm, L, observer=None):
        if not arm.get("thor_pools"):
            return ref(M, args, run, arm, L, observer)
        t0 = time.time()
        if ("ku", L) not in _CACHE:
            ws = l3_thor_d2.layer_experts(Path(arm["thor_pools"]), L, "cuda")
            _CACHE[("ku", L)] = {t: replay.FQExpert(w["w1"], w["w2"], w["w3"], args.swiglu_limit) for t, w in ws.items()}
        ex = dict(_CACHE[("ku", L)])
        if arm.get("tail"):
            if ("tail", L) not in _CACHE:
                _CACHE[("tail", L)] = tail_experts(L, args.swiglu_limit)
            dup = set(ex) & set(_CACHE[("tail", L)])
            if dup:
                raise SystemExit(f"L{L}: tail ids overlap the kept pools: {sorted(dup)[:5]}")
            ex.update(_CACHE[("tail", L)])
        keep = arm["keep"][str(L)]
        if sorted(ex) != sorted(int(k) for k in keep):
            raise SystemExit(f"{arm['name']} L{L}: expert table ({len(ex)}) != keep-set ({len(keep)})")
        TIMING["setup"][arm["name"]] = TIMING["setup"].get(arm["name"], 0.0) + time.time() - t0
        return replay.ArmLayer(args.n_routed_experts, keep, 1.0, ex, observer)
    replay.arm_layer_for = patched
    fr = replay.forward_row

    def timed(M, blk, run, arm, L, r, token_chunk, *a, **kw):
        import torch
        torch.cuda.synchronize()
        t0 = time.time()
        out = fr(M, blk, run, arm, L, r, token_chunk, *a, **kw)
        torch.cuda.synchronize()
        TIMING["fwd"][arm] = TIMING["fwd"].get(arm, 0.0) + time.time() - t0
        TIMING["tok"][arm] = TIMING["tok"].get(arm, 0) + run.loc[r].stop - run.loc[r].start
        return out
    replay.forward_row = timed


def open_run(root: Path, rows: list[int]):
    from ops.lib import replay
    tag = os.environ["V41_S1"]
    man = json.load(open(W / "s1" / f"corpus_{tag}" / "manifest.json"))
    return replay.prepare(root, rows, arms(), man.get("spec_hash") or man["tokens_sha256"])


def head(run) -> None:
    """replay.unit_head numerics (kl32 / top1 / nll per token, bit for bit the same formulas) + for U312r the kl32 of
    softmax(z / T) on GRID (klT [n, len(GRID)] float32)."""
    import torch
    from ops.lib import shards
    s03 = __import__("ops.s03_saliency", fromlist=["x"])
    env.assert_no_gpu_server("gate0-head")
    idx = shards.ShardIndex()
    norm_w = idx.get("norm.weight").float().cuda()
    Wh = idx.get("head.weight").float().cuda()
    D = s03.D
    t_lp = np.load(D / "teacher" / "top32_logprob.npy", mmap_mode="r")
    t_id = np.load(D / "teacher" / "top32_ids.npy", mmap_mode="r")
    eps = s03.CFG["norm_eps"]
    grid = torch.tensor(GRID, dtype=torch.float32, device="cuda")
    for arm in run.arms:
        name = arm["name"]
        if run.led.done(f"{name}/head"):
            continue
        if not run.led.done(f"{name}/L{N_LAYERS - 1}"):
            raise SystemExit(f"{name}: layers not finished")
        H, PM = run.files(name)
        md = run.root / name / "metrics"
        md.mkdir(parents=True, exist_ok=True)
        for r in run.rows:
            if run.led.done(f"{name}/head/r{r}"):
                continue
            s, g = run.loc[r], run.gsl(r)
            n = s.stop - s.start
            kl = np.empty(n, np.float32); top1 = np.empty(n, np.int32); nll = np.empty(n, np.float32)
            klT = np.empty((n, len(GRID)), np.float32) if name == ARM312 else None
            k33T = np.empty((n, len(GRID)), np.float32) if name == ARM312 else None
            for c0 in range(0, n, 1024):
                c1 = min(n, c0 + 1024)
                x = torch.from_numpy(np.ascontiguousarray(H[s.start + c0:s.start + c1])).cuda().view(torch.bfloat16)
                pm = torch.from_numpy(np.ascontiguousarray(PM[s.start + c0:s.start + c1])).cuda()
                h = torch.sum(pm.unsqueeze(-1) * x.float(), dim=1).to(torch.bfloat16)
                hf = h.float()
                hn = (norm_w * (hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps))).to(torch.bfloat16)
                logits = torch.nn.functional.linear(hn.float(), Wh)
                lse = torch.logsumexp(logits, -1)
                ti = torch.from_numpy(np.ascontiguousarray(t_id[g.start + c0:g.start + c1]).astype(np.int64)).cuda()
                tl = torch.from_numpy(np.ascontiguousarray(t_lp[g.start + c0:g.start + c1])).cuda()
                zt = logits.gather(1, ti)
                sl = zt - lse[:, None]
                kl[c0:c1] = (tl.exp() * (tl - sl)).sum(-1).cpu().numpy()
                top1[c0:c1] = logits.argmax(-1).int().cpu().numpy()
                nxt = np.full(c1 - c0, -1, np.int64)
                m = min(c1, n - 1) - c0
                if m > 0:
                    nxt[:m] = run.C.tokens[g.start + c0 + 1:g.start + c0 + 1 + m]
                tg = torch.from_numpy(np.maximum(nxt, 0)).cuda()
                nl = (lse - logits.gather(1, tg[:, None])[:, 0]).cpu().numpy()
                nll[c0:c1] = np.where(nxt >= 0, nl, np.nan)
                if klT is not None:
                    pt = tl.exp()
                    tail_t = (1.0 - pt.sum(-1)).clamp_min(1e-12)
                    out = torch.empty(c1 - c0, len(GRID), dtype=torch.float32, device="cuda")
                    o33 = torch.empty_like(out)
                    for j in range(len(GRID)):
                        T = grid[j]
                        lseT = torch.logsumexp(logits / T, -1)
                        slT = zt / T - lseT[:, None]
                        out[:, j] = (pt * (tl - slT)).sum(-1)
                        tail_s = (1.0 - slT.exp().sum(-1)).clamp_min(1e-12)
                        o33[:, j] = out[:, j] + tail_t * (tail_t.log() - tail_s.log())
                    klT[c0:c1] = out.cpu().numpy()
                    k33T[c0:c1] = o33.cpu().numpy()
            extra = {"klT": klT, "k33T": k33T, "grid": GRID.astype(np.float32)} if klT is not None else {}
            np.savez(md / f"r{r:05d}.npz", kl32=kl, top1=top1, nll=nll, **extra)
            run.led.finish(f"{name}/head/r{r}")
        run.led.finish(f"{name}/head")


def mem_rec() -> dict:
    import torch
    a = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) * 1024
    return {"max_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
            "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "mem_available_end_gib": a / 2**30}


def cmd_unit(a):
    """one unit in its own process: embed | layer L | head, for the stream V41_S1 at run dir a.root"""
    from ops.lib import replay
    import torch
    install()
    run = open_run(Path(a.root), [int(x) for x in a.rows.split(",")])
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if a.what == "embed":
        replay.unit_embed(run, KERNELS)
    elif a.what == "layer":
        replay.unit_layer(run, a.layer, KERNELS, CHUNK, None, skip_routed=True)
    else:
        head(run)
    rec = {"tag": os.environ["V41_S1"], "unit": a.what, "L": a.layer, "wall_in_s": time.time() - t0, **TIMING,
           **mem_rec(), "ts": env.now()}
    with open(Path(a.root) / "timing.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def sub(tag: str, root: Path, rows: list[int], *argv) -> float:
    e = dict(os.environ, V41_SRC=str(SRC), V41_S1=tag)
    t0 = time.time()
    rc = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "unit", *argv, "--root", str(root),
                         "--rows", ",".join(map(str, rows))], env=e).returncode
    if rc:
        raise SystemExit(f"unit {tag} {argv} failed rc={rc} (resumable: rerun)")
    return time.time() - t0


def drive(group: list[dict], root_of) -> None:
    """layer-major over a group of streams (the KU312 / tail / source layer files stay in the page cache between the
    streams of the group), then heads, then the arm streams are dropped (metrics kept)"""
    for s in group:
        root = root_of(s)
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "_embed" / "DONE").exists():
            sub(s["tag"], root, s["rows"], "embed")
            (root / "_embed" / "DONE").write_text(env.now())
    for L in range(N_LAYERS):
        for s in group:
            root = root_of(s)
            if (root / "HEAD_DONE").exists() or all((root / "ledger.json").exists() and
                                                   json.load(open(root / "ledger.json")).get(f"{a}/L{L}", {}).get("done")
                                                   for a in (ARM312, ARM384)):
                continue
            dt = sub(s["tag"], root, s["rows"], "layer", "--layer", str(L))
            log(f"{s['tag']} L{L} unit wall {dt:.1f}s ({s['T']} tok x 2 arms)")
            if L == 0:
                for f in ("h.npy", "pre_mix.npy"):
                    (root / "_embed" / f).unlink(missing_ok=True)
    for s in group:
        root = root_of(s)
        if not (root / "HEAD_DONE").exists():
            dt = sub(s["tag"], root, s["rows"], "head")
            log(f"{s['tag']} head {dt:.0f}s")
            (root / "HEAD_DONE").write_text(env.now())
        for arm in (ARM312, ARM384):
            _drop(root, arm)


def _drop(root: Path, arm: str) -> None:
    import shutil
    for p in ("h.npy", "pre_mix.npy"):
        (root / arm / p).unlink(missing_ok=True)
    for d in ("state", "journal", "cache"):
        shutil.rmtree(root / arm / d, ignore_errors=True)


def preflight() -> list[dict]:
    if not (OUT / "tail_verify.json").exists() or json.load(open(OUT / "tail_verify.json")).get("pass") is not True:
        raise SystemExit("STOP: tail quantizer not verified ($W/gate0/tail_verify.json)")
    rc = subprocess.run([sys.executable, "-I", str(REPO / "ops" / "levers" / "g0_tail.py"), "check", "--out", str(TAIL)]).returncode
    if rc:
        raise SystemExit("STOP: tail incomplete (g0_tail.py check)")
    rc = subprocess.run([sys.executable, "-I", str(REPO / "ops" / "levers" / "g0_prep.py"), "status"],
                        stdout=subprocess.DEVNULL).returncode
    if rc:
        raise SystemExit("STOP: stream prep incomplete (g0_prep.py status)")
    sts = streams()
    for s in sts:
        s["T"] = stream_tokens(s["tag"], s["rows"])
    return sts


def cmd_pilot(a) -> dict:
    sts = preflight()
    s = {"tag": "cov_d", "rows": [0], "T": stream_tokens("cov_d", [0])}
    t0 = time.time()
    drive([s], lambda _: PILOT_ROOT / "cov_d")
    wall = time.time() - t0
    recs = [json.loads(l) for l in open(PILOT_ROOT / "cov_d" / "timing.jsonl")]
    lay = [r for r in recs if r["unit"] == "layer"]
    # per layer: fixed = unit wall (in-process) - forward of both arms; per-token rate per arm
    fixed = float(np.mean([r["wall_in_s"] - sum(r["fwd"].values()) for r in lay]))
    rate = {arm: float(np.sum([r["fwd"].get(arm, 0) for r in lay]) / max(np.sum([r["tok"].get(arm, 0) for r in lay]), 1))
            for arm in (ARM312, ARM384)}
    # driver-side wall per unit includes process start + imports: spread evenly over the 42 units
    emb = next(r["wall_in_s"] for r in recs if r["unit"] == "embed")
    hd = next(r["wall_in_s"] for r in recs if r["unit"] == "head")
    per_unit_overhead = (wall - emb - hd - sum(r["wall_in_s"] for r in lay)) / max(len(lay) + 2, 1)
    est = 0.0
    for st in sts:
        est += N_LAYERS * (fixed + per_unit_overhead + st["T"] * (rate[ARM312] + rate[ARM384]))
        est += emb * st["T"] / s["T"] + 2 * hd * st["T"] / s["T"] + 2 * per_unit_overhead
    # P0: same harness, same row as l3_fidelity skip -> U312r must reproduce it
    t = np.load(PILOT_ROOT / "cov_d" / ARM312 / "metrics" / "r00000.npz")["kl32"].astype(np.float64)
    b = np.load(FID_SKIP / "r00000.npz")["kl32"].astype(np.float64)
    ok = np.isfinite(t) & np.isfinite(b)
    d384 = np.load(PILOT_ROOT / "cov_d" / ARM384 / "metrics" / "r00000.npz")["kl32"].astype(np.float64)
    res = {"pilot_wall_s": wall, "layer_fixed_s": fixed, "per_unit_process_s": per_unit_overhead,
           "fwd_s_per_tok_layer": rate, "embed_s": emb, "head_s": hd, "pilot_tokens": s["T"],
           "streams": [{k: st[k] for k in ("tag", "T", "rows")} for st in sts],
           "total_tokens": int(sum(st["T"] for st in sts)), "estimate_gpu_h": est / 3600, "cap_h": CAP_H,
           "P0": {"bit_identical": bool(np.array_equal(t, b)), "diff": float(t[ok].mean() - b[ok].mean()),
                  "tol": PILOT_TOL, "pass": bool(abs(t[ok].mean() - b[ok].mean()) <= PILOT_TOL)},
           "pilot_row_kl32": {ARM312: float(np.nanmean(t[:-1])), ARM384: float(np.nanmean(d384[:-1]))},
           "peak_alloc_gib": max(r["max_alloc_gib"] for r in recs),
           "min_mem_available_end_gib": min(r["mem_available_end_gib"] for r in recs), "ts": env.now()}
    env.atomic_json(OUT / "pilot.json", res)
    log(f"pilot: {wall:.0f}s; layer fixed {fixed:.1f}s + process {per_unit_overhead:.1f}s, fwd/tok/layer "
        f"{rate[ARM312] * 1e3:.3f} / {rate[ARM384] * 1e3:.3f} ms -> estimate {est / 3600:.2f} GPU-h for "
        f"{res['total_tokens']} tokens x 2 arms; P0 diff {res['P0']['diff']:+.5f} bit_identical {res['P0']['bit_identical']}")
    return res


def cmd_run(a) -> None:
    sts = preflight()
    b = budget()
    gs = groups(sts, b)
    log(f"run: {len(sts)} streams, {sum(s['T'] for s in sts)} tokens, disk budget {b:.1f} GiB -> "
        f"{len(gs)} groups {[[s['tag'] for s in g] for g in gs]}")
    for g in gs:
        if nvme_free_gib() - sum(stream_gib(s["T"]) for s in g) < NVME_FLOOR_GIB:
            raise SystemExit(f"STOP: NVMe {nvme_free_gib():.0f} GiB free, group needs "
                             f"{sum(stream_gib(s['T']) for s in g):.1f} GiB, floor {NVME_FLOOR_GIB}")
        drive(g, lambda s: RUNS / s["tag"])
    (OUT / "RUN_DONE").write_text(env.now())
    log("run done")


def cmd_all(a) -> None:
    p = json.load(open(OUT / "pilot.json")) if (OUT / "pilot.json").exists() else cmd_pilot(a)
    if not p["P0"]["pass"]:
        raise SystemExit(f"STOP: pilot P0 failed (U312r vs fid_skip diff {p['P0']['diff']:+.5f} > {PILOT_TOL})")
    if p["estimate_gpu_h"] > CAP_H and os.environ.get("G0_OVER_CAP_OK") != "1":
        raise SystemExit(f"STOP: estimate {p['estimate_gpu_h']:.1f} GPU-h > cap {CAP_H} (decision needed; "
                         f"G0_OVER_CAP_OK=1 to run anyway)")
    cmd_run(a)


# ============================================================================ report (CPU)
def boot_doc_means(ks: np.ndarray, kn: np.ndarray, sub_of: np.ndarray, subs: list[str], rng, draws: int) -> np.ndarray:
    """docs resampled with replacement WITHIN each subdomain; -> [draws, n_subs] per-subdomain ratio-of-sums means"""
    out = np.empty((draws, len(subs)))
    for j, s in enumerate(subs):
        d = np.nonzero(sub_of == j)[0]
        if d.size == 0:
            out[:, j] = np.nan
            continue
        i = d[rng.integers(0, d.size, (draws, d.size))]
        out[:, j] = ks[i].sum(1) / np.maximum(kn[i].sum(1), 1)
    return out


def coverage_gap(per_doc: dict, subs_meta: dict) -> dict:
    """per_doc: {"sub": [n_docs] subdomain name, "ks312","ks384","kn": [n_docs]} -> per-subdomain gap
    (k312 - k384, positive = U384 closer to the teacher), families, subdomain-mean D with stratified doc bootstrap"""
    subs = sorted(set(per_doc["sub"]))
    j_of = {s: j for j, s in enumerate(subs)}
    sub_of = np.array([j_of[s] for s in per_doc["sub"]])
    gap = per_doc["ks312"] - per_doc["ks384"]
    kn = per_doc["kn"]
    point = {}
    for j, s in enumerate(subs):
        d = sub_of == j
        n = kn[d].sum()
        point[s] = {"k312": float(per_doc["ks312"][d].sum() / max(n, 1)), "k384": float(per_doc["ks384"][d].sum() / max(n, 1)),
                    "gap": float(gap[d].sum() / max(n, 1)), "docs": int(d.sum()), "n": int(n),
                    "family": subs_meta.get(s, {}).get("family"), "m": subs_meta.get(s, {}).get("m")}
    rng = np.random.default_rng(SEED)
    B = boot_doc_means(gap, kn, sub_of, subs, rng, DRAWS)
    for j, s in enumerate(subs):
        point[s]["lo"], point[s]["hi"] = float(np.nanpercentile(B[:, j], 2.5)), float(np.nanpercentile(B[:, j], 97.5))
        point[s]["rel"] = point[s]["gap"] / point[s]["k312"] if point[s]["k312"] > 0 else None

    def agg(sel):
        idx = [j for j, s in enumerate(subs) if sel(s)]
        if not idx:
            return None
        v = np.array([point[subs[j]]["gap"] for j in idx])
        bd = np.nanmean(B[:, idx], 1)
        k312 = np.mean([point[subs[j]]["k312"] for j in idx])
        return {"n_subs": len(idx), "mean_gap": float(v.mean()), "lo": float(np.percentile(bd, 2.5)),
                "hi": float(np.percentile(bd, 97.5)), "mean_k312": float(k312), "rel": float(v.mean() / k312),
                "n_gap_pos": int((v > 0).sum())}
    fams = sorted({point[s]["family"] for s in subs if point[s]["family"]})
    res = {"D": agg(lambda s: True), "families": {f: agg(lambda s, f=f: point[s]["family"] == f) for f in fams},
           "prenamed": {s: point.get(s) for s in PRENAMED},
           "prenamed_pooled": agg(lambda s: s in PRENAMED),
           "multilingual_fw2": agg(lambda s: point[s]["family"] == "fw2"),
           "subdomains": point}
    ms = [(point[s]["m"], point[s]["gap"]) for s in subs if point[s]["m"] is not None]
    if len(ms) > 2:
        a_ = np.array(ms)
        res["corr_gap_m"] = {"pearson": float(np.corrcoef(a_[:, 0], a_[:, 1])[0, 1]), "n": len(ms),
                             "spearman": float(np.corrcoef(np.argsort(np.argsort(a_[:, 0])),
                                                           np.argsort(np.argsort(a_[:, 1])))[0, 1])}
    res["top_gap"] = sorted(({"sub": s, **{k: point[s][k] for k in ("gap", "lo", "hi", "k312", "family", "m")}}
                             for s in subs), key=lambda x: -x["gap"])[:15]
    return res


def decide(cov: dict) -> dict:
    D = cov["D"]
    prim = D is not None and D["mean_gap"] >= WAVE_C_MIN and D["lo"] > 0
    sec = {}
    for k, v in (("prenamed_pooled", cov["prenamed_pooled"]), ("multilingual_fw2", cov["multilingual_fw2"])):
        sec[k] = bool(v is not None and v["mean_gap"] >= FAMILY_MIN and v["lo"] > 0)
    return {"primary": {"rule": f"D >= {WAVE_C_MIN} and CI lo > 0", "pass": bool(prim)},
            "secondary": {"rule": f"family mean gap >= {FAMILY_MIN} and CI lo > 0", **sec},
            "build_wave_c": bool(prim or any(sec.values())),
            "scope": ("general (all subdomains)" if prim else
                      "concentrated: " + ",".join(k for k, v in sec.items() if v) if any(sec.values()) else "none")}


def tempquant(train33: np.ndarray, held33: np.ndarray, held32: np.ndarray, held_rows: np.ndarray) -> dict:
    """fit T* = argmin token-mean k33 over the train tokens; held-out paired d33 = k33(T*) - k33(1) and
    d32 = kl32(T*) - kl32(1) per token, row-cluster bootstrap (registered seed/draws).
    Ship iff T* != 1.00 and d33's CI upper bound < 0 and mean d32 <= 0 (no worse on the screen metric)."""
    from ops.lib import stats
    m = np.nanmean(train33, 0)
    j = int(np.nanargmin(m))
    ci = stats.cluster_bootstrap_mean(held33[:, j] - held33[:, I1], held_rows, n_draws=DRAWS, seed=SEED)
    c32 = stats.cluster_bootstrap_mean(held32[:, j] - held32[:, I1], held_rows, n_draws=DRAWS, seed=SEED)
    ship = bool(j != I1 and ci["hi"] < 0 and c32["mean"] <= 0)
    return {"grid": GRID.tolist(), "train_curve_k33": m.tolist(), "T_star": float(GRID[j]), "train_kl_T1": float(m[I1]),
            "train_kl_Tstar": float(m[j]), "held_kl_T1": float(np.nanmean(held33[:, I1])),
            "held_kl_Tstar": float(np.nanmean(held33[:, j])), "held_diff": ci, "held_diff_kl32": c32, "ship": ship,
            "top_p": "not fit: KL(teacher || student) is +inf whenever top-p truncation removes a teacher top-32 id; "
                     "top-p is a sampling-safety setting, not a calibration of the distribution"}


def cmd_report(a) -> dict:
    from ops.lib import metrics, stats
    from ops.coverage import report as covrep
    if not (OUT / "RUN_DONE").exists() and not a.partial:
        raise SystemExit("run not done")
    sts = streams()
    res = {"ts": env.now(), "registered": "docs/SPRINT_LOG.md Gate 0 registration", "build": str(BUILD),
           "tail": str(TAIL), "overlay": str(OVERLAY), "seed": SEED, "draws": DRAWS}
    # ---- validity + 12-row gap
    val, rows_cl = {"validate": [], "coverage": []}, {"validate": [], "coverage": []}
    cat = {k: {"r312": [], "r384": [], "eng": [], "a312": [], "a384": [], "row": [], "klT": [], "k33T": []} for k in val}
    for s in sts:
        root = RUNS / s["tag"]
        if not (root / "HEAD_DONE").exists():
            if a.partial:
                continue
            raise SystemExit(f"{s['tag']}: head not done")
        C, T = metrics.corpus(W / "s1" / f"corpus_{s['tag']}"), metrics.teacher(W / "s1" / f"s03_{s['tag']}")
        Ce, Te = metrics.corpus(Path(s["engine_corpus"])), metrics.teacher(Path(s["engine_s03"]))
        r312 = metrics.load_arm(root, ARM312, s["rows"], C, T)
        r384 = metrics.load_arm(root, ARM384, s["rows"], C, T)
        eng = metrics.load_arm(Path(s["engine_root"]), s["engine_arm"], s["engine_rows"], Ce, Te)
        assert np.array_equal(r312["pos"], eng["pos"]) and r312["kl32"].size == eng["kl32"].size, s["tag"]
        kT, k3T = [], []
        for r in s["rows"]:
            f = metrics.row_frame(C, T, r)
            z = np.load(root / ARM312 / "metrics" / f"r{r:05d}.npz")
            kT.append(z["klT"][f["scored"]]); k3T.append(z["k33T"][f["scored"]])
        k = s["set"]
        cat[k]["r312"].append(r312["kl32"]); cat[k]["r384"].append(r384["kl32"]); cat[k]["eng"].append(eng["kl32"])
        cat[k]["a312"].append(r312["agree"]); cat[k]["a384"].append(r384["agree"])
        cat[k]["row"].append(np.array([f"{s['tag']}:{x}" for x in r312["row"]]))
        cat[k]["klT"].append(np.concatenate(kT)); cat[k]["k33T"].append(np.concatenate(k3T))
        for r in s["rows"]:
            sel = r312["row"] == r
            val[k].append({"stream": s["tag"], "row": r, "n": int(sel.sum()), "U312r": float(r312["kl32"][sel].mean()),
                           "engine_U312g": float(eng["kl32"][sel].mean()),
                           "diff": float(r312["kl32"][sel].mean() - eng["kl32"][sel].mean()),
                           "U384r": float(r384["kl32"][sel].mean())})
    J = {k: {c: np.concatenate(v[c]) if v[c] else np.zeros(0) for c in v} for k, v in cat.items()}
    res["validity"] = {}
    for k in ("validate", "coverage"):
        if J[k]["r312"].size == 0:
            continue
        dv = float(J[k]["r312"].mean() - J[k]["eng"].mean())
        res["validity"][k] = {"U312r": float(J[k]["r312"].mean()), "engine_U312g": float(J[k]["eng"].mean()),
                              "diff": dv, "tol": VALID_TOL, "pass": bool(abs(dv) <= VALID_TOL), "rows": val[k],
                              "n_tokens": int(J[k]["r312"].size)}
    res["comparable"] = bool(res["validity"] and all(v["pass"] for v in res["validity"].values()))
    for k in ("validate", "coverage"):
        if J[k]["r312"].size == 0:
            continue
        res[f"gap_{k}"] = {"kl32_U312r": float(J[k]["r312"].mean()), "kl32_U384r": float(J[k]["r384"].mean()),
                           "d_U384_minus_U312": stats.cluster_bootstrap_mean(J[k]["r384"] - J[k]["r312"], J[k]["row"],
                                                                             n_draws=DRAWS, seed=SEED),
                           "top1_U312r": float(J[k]["a312"].mean()), "top1_U384r": float(J[k]["a384"].mean()),
                           "mcnemar_384_vs_312": stats.mcnemar(J[k]["a384"], J[k]["a312"])}
    # ---- coverage per subdomain (coverage report's doc table + k definition, on the replay metrics)
    meta = json.load(open(W / "coverage" / "results.json"))["subdomains"] if (W / "coverage" / "results.json").exists() else {}
    per = {"sub": [], "ks312": [], "ks384": [], "kn": []}
    ok_cov = True
    for t in COVER:
        root = RUNS / t
        if not (root / "HEAD_DONE").exists():
            ok_cov = False
            continue
        C = metrics.corpus(covrep.corp(t))
        tok_doc, docs = covrep.doc_table(C)
        rows = covrep.rows_for(t)
        orig = covrep.score_root
        covrep.score_root = lambda tag, _r=root: _r.parent / tag      # doc_kl reads score_root(tag)/<arm>/metrics
        try:
            k3, n3 = covrep.doc_kl(t, ARM312, C, docs, tok_doc, rows)
            k4, n4 = covrep.doc_kl(t, ARM384, C, docs, tok_doc, rows)
        finally:
            covrep.score_root = orig
        assert np.array_equal(n3, n4)
        per["sub"] += [d["sub"] for d in docs]; per["ks312"].append(k3); per["ks384"].append(k4); per["kn"].append(n3)
    if per["ks312"]:
        pd = {"sub": np.array(per["sub"]), "ks312": np.concatenate(per["ks312"]), "ks384": np.concatenate(per["ks384"]),
              "kn": np.concatenate(per["kn"])}
        keep = pd["kn"] > 0
        pd = {k: v[keep] for k, v in pd.items()}
        res["coverage"] = coverage_gap(pd, meta)
        res["coverage"]["complete"] = ok_cov
        res["decision"] = decide(res["coverage"]) if ok_cov else {"pending": "coverage incomplete"}
        if not res["comparable"]:
            res["decision"]["note"] = "validity FAILED: the oracle is not comparable to the engine; reported only"
    # ---- A5 TempQuant: fit on the coverage rows, held-out = the 12 validate rows
    if J["coverage"]["klT"].size and J["validate"]["klT"].size:
        res["tempquant"] = tempquant(J["coverage"]["k33T"], J["validate"]["k33T"], J["validate"]["klT"], J["validate"]["row"])
    env.atomic_json(OUT / "report.json", res)
    write_md(res)
    log(f"report: comparable {res['comparable']}; " + (f"decision {res.get('decision')}" if "decision" in res else ""))
    return res


def write_md(res: dict) -> None:
    L = ["# Gate 0 (wave B1): the U384 oracle + A5 TempQuant", "",
         f"Generated {res['ts']} by ops/levers/gate0.py report from $W/gate0/report.json. Registered in docs/SPRINT_LOG.md "
         "before any data. U384r = U312 with the 72 pruned experts per layer back at D2 IQ1_M (same quantizer), torch "
         "layer-streamed replay; U312r = the same replay with U312's keep-set.", ""]
    v = res.get("validity", {})
    L += ["## Validity (replay U312r vs engine U312g, same rows)", "", "| panel | U312r | engine | diff | tol | pass |",
          "|---|---:|---:|---:|---:|---|"]
    for k, x in v.items():
        L.append(f"| {k} | {x['U312r']:.4f} | {x['engine_U312g']:.4f} | {x['diff']:+.4f} | {x['tol']} | {x['pass']} |")
    L += ["", f"Comparable: **{res['comparable']}**", ""]
    for k in ("validate", "coverage"):
        g = res.get(f"gap_{k}")
        if g:
            d = g["d_U384_minus_U312"]
            L += [f"## Gap on the {k} set", "", f"kl32 U312r {g['kl32_U312r']:.4f}, U384r {g['kl32_U384r']:.4f}; "
                  f"d(U384-U312) {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] (row-cluster 95%); top-1 "
                  f"{g['top1_U312r']:.4f} -> {g['top1_U384r']:.4f}", ""]
    c = res.get("coverage")
    if c:
        D = c["D"]
        L += ["## Coverage panel: per-subdomain gap (k312 - k384, positive = headroom)", "",
              f"Subdomain-mean gap D = {D['mean_gap']:+.4f} [{D['lo']:+.4f}, {D['hi']:+.4f}] over {D['n_subs']} subdomains "
              f"(U312r mean k {D['mean_k312']:.4f}; relative {D['rel']:.1%}; gap > 0 in {D['n_gap_pos']})", "",
              "| family | subdomains | mean gap [95% CI] | mean k312 | rel |", "|---|---:|---|---:|---:|"]
        for f, x in list(c["families"].items()) + [("PRE-NAMED Rust/Verilog/VHDL", c["prenamed_pooled"])]:
            if x:
                L.append(f"| {f} | {x['n_subs']} | {x['mean_gap']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] | "
                         f"{x['mean_k312']:.4f} | {x['rel']:.1%} |")
        L += ["", "| subdomain | family | k312 | gap [95% CI] | m |", "|---|---|---:|---|---:|"]
        for x in c["top_gap"]:
            L.append(f"| {x['sub']} | {x['family']} | {x['k312']:.4f} | {x['gap']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] | "
                     f"{'' if x['m'] is None else round(x['m'], 4)} |")
        for s in PRENAMED:
            x = c["prenamed"].get(s)
            if x:
                L.append(f"| {s} (pre-named) | {x['family']} | {x['k312']:.4f} | {x['gap']:+.4f} [{x['lo']:+.4f}, "
                         f"{x['hi']:+.4f}] | {'' if x['m'] is None else round(x['m'], 4)} |")
        if "corr_gap_m" in c:
            L += ["", f"Correlation gap vs m (dropped routing mass): Pearson {c['corr_gap_m']['pearson']:.3f}, "
                  f"Spearman {c['corr_gap_m']['spearman']:.3f} (n {c['corr_gap_m']['n']})"]
        L += ["", f"**Decision (registered):** {json.dumps(res.get('decision'))}", ""]
    t = res.get("tempquant")
    if t:
        d = t["held_diff"]
        L += ["## A5 TempQuant", "", f"T* = {t['T_star']:.2f} (train: coverage rows, kl32 {t['train_kl_T1']:.4f} -> "
              f"{t['train_kl_Tstar']:.4f}); held-out 12 rows kl32 {t['held_kl_T1']:.4f} -> {t['held_kl_Tstar']:.4f}, "
              f"d {d['mean']:+.5f} [{d['lo']:+.5f}, {d['hi']:+.5f}]. Ships as a sampling default: **{t['ship']}**. "
              f"Top-p: {t['top_p']}.", ""]
    (REPO / "docs" / "levers" / "GATE0_RESULT.md").write_text("\n".join(L) + "\n")


# ============================================================================ plan + selftest
def cmd_plan(a) -> None:
    sts = streams()
    for s in sts:
        try:
            s["T"] = stream_tokens(s["tag"], s["rows"])
        except FileNotFoundError:
            s["T"] = None
    known = [s for s in sts if s["T"]]
    b = budget()
    out = {"streams": [{k: s[k] for k in ("tag", "set", "rows", "T", "engine_rows")} for s in sts],
           "tokens": int(sum(s["T"] for s in known)), "nvme_free_gib": nvme_free_gib(), "budget_gib": b,
           "groups": [[s["tag"] for s in g] for g in groups(known, max(b, 8.0))] if known else None,
           "replay_gib_per_stream": {s["tag"]: round(stream_gib(s["T"]), 2) for s in known},
           "tail": str(TAIL), "grid": [float(GRID[0]), float(GRID[-1]), len(GRID)], "I1": I1}
    print(json.dumps(out, indent=1))


def selftest() -> bool:
    ok = True
    rng = np.random.default_rng(0)
    # 1. coverage gap aggregation: known per-doc sums
    subs = ["code:Rust", "hdl:Verilog", "hdl:VHDL", "lang:a", "lang:b", "fdc:1"]
    fam = {"code:Rust": "github_code", "hdl:Verilog": "hdl", "hdl:VHDL": "hdl", "lang:a": "fw2", "lang:b": "fw2",
           "fdc:1": "essential_web"}
    true_gap = {"code:Rust": 0.10, "hdl:Verilog": 0.08, "hdl:VHDL": 0.06, "lang:a": 0.0, "lang:b": 0.01, "fdc:1": 0.0}
    sub, ks3, ks4, kn = [], [], [], []
    for s in subs:
        for _ in range(5):
            n = int(rng.integers(300, 600))
            k3 = 0.5 + 0.05 * rng.standard_normal()
            sub.append(s); kn.append(n); ks3.append(k3 * n); ks4.append((k3 - true_gap[s] + 0.002 * rng.standard_normal()) * n)
    pd = {"sub": np.array(sub), "ks312": np.array(ks3), "ks384": np.array(ks4), "kn": np.array(kn, float)}
    c = coverage_gap(pd, {s: {"family": fam[s], "m": 0.1 + true_gap[s]} for s in subs})
    r = (abs(c["prenamed"]["code:Rust"]["gap"] - 0.10) < 0.005 and c["prenamed_pooled"]["lo"] > 0.05
         and abs(c["D"]["mean_gap"] - np.mean(list(true_gap.values()))) < 0.005 and c["corr_gap_m"]["pearson"] > 0.9)
    dd = decide(c)
    r &= dd["secondary"]["prenamed_pooled"] and not dd["secondary"]["multilingual_fw2"] and dd["build_wave_c"]
    print(f"[gate0] selftest coverage_gap {'PASS' if r else 'FAIL'} D {c['D']['mean_gap']:.4f} "
          f"[{c['D']['lo']:.4f},{c['D']['hi']:.4f}] prenamed {c['prenamed_pooled']['mean_gap']:.4f} decision {dd['scope']}")
    ok &= r
    # 2. TempQuant: a student whose logits are the teacher's x 1.25 (over-confident) -> T* ~ 1.25 on held-out too
    V, n = 200, 3000
    zt = rng.standard_normal((n, V)) * 2.0
    lpt = zt - np.log(np.exp(zt).sum(1, keepdims=True))
    ti = np.argsort(-lpt, 1)[:, :32]
    tl = np.take_along_axis(lpt, ti, 1)
    zs = zt * 1.25 + 0.05 * rng.standard_normal((n, V))
    klT, k33 = np.empty((n, len(GRID))), np.empty((n, len(GRID)))
    pt = np.exp(tl); tt = np.clip(1 - pt.sum(1), 1e-12, None)
    for j, T in enumerate(GRID):
        ls = zs / T - np.log(np.exp(zs / T).sum(1, keepdims=True))
        g = np.take_along_axis(ls, ti, 1)
        klT[:, j] = (pt * (tl - g)).sum(1)
        ts = np.clip(1 - np.exp(g).sum(1), 1e-12, None)
        k33[:, j] = klT[:, j] + tt * (np.log(tt) - np.log(ts))
    rows = np.repeat(np.arange(30), n // 30)
    t = tempquant(k33[:1500], k33[1500:], klT[1500:], rows[1500:])
    r = abs(t["T_star"] - 1.25) <= 0.03 and t["held_diff"]["hi"] < 0
    flat = k33[:, [I1] * len(GRID)]
    t1 = tempquant(flat[:1500], flat[1500:], klT[:, [I1] * len(GRID)][1500:], rows[1500:])
    r &= not t1["ship"]
    print(f"[gate0] selftest tempquant kl32-only fit would give T* {GRID[int(np.argmin(klT[:1500].mean(0)))]}")
    print(f"[gate0] selftest tempquant {'PASS' if r else 'FAIL'} T* {t['T_star']} held d {t['held_diff']['mean']:.4f}")
    ok &= r
    # 3. grouping under a disk budget keeps order, never exceeds it, refuses an oversize stream
    sts = [{"tag": f"s{i}", "T": T} for i, T in enumerate([16000, 15000, 87000, 86000, 86000, 60000])]
    gs = groups(sts, 15.0)
    r = [s["tag"] for g in gs for s in g] == [s["tag"] for s in sts] and all(
        sum(stream_gib(s["T"]) for s in g) <= 15.0 for g in gs)
    try:
        groups(sts, 5.0); r = False
    except SystemExit:
        pass
    print(f"[gate0] selftest groups {'PASS' if r else 'FAIL'} {[[s['tag'] for s in g] for g in gs]}")
    ok &= r
    # 4. registered constants sanity
    r = GRID[I1] == 1.0 and len(GRID) == 61 and SEED == 1207 and DRAWS == 10_000
    print(f"[gate0] selftest constants {'PASS' if r else 'FAIL'}")
    ok &= r
    print(f"[gate0] selftest {'PASS' if ok else 'FAIL'}")
    return bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "run", "all", "report", "unit", "plan", "selftest"])
    ap.add_argument("what", nargs="?", choices=["embed", "layer", "head"])
    ap.add_argument("--layer", type=int)
    ap.add_argument("--root")
    ap.add_argument("--rows")
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    {"pilot": cmd_pilot, "run": cmd_run, "all": cmd_all, "report": cmd_report, "unit": cmd_unit,
     "plan": cmd_plan}[a.cmd](a)


if __name__ == "__main__":
    main()
