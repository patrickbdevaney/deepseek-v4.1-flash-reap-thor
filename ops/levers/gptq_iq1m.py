#!/usr/bin/env python3
"""Wave B3 GPTQ-IQ1M + gsq_pilot (docs/research/LEVER_PROGRAM.md; registrations in docs/SPRINT_LOG.md 2026-12-07).

U312's routed experts are D2_IQ1_M (= ggml IQ1_M bytes) from ggml imatrix RTN (s5_build). This re-rounds the IQ1_M pool
of a layer with error feedback (ops/lib/iq1m_gptq.py) in the same format, so the engine and the GGUF converter read the
result unchanged. gsq_pilot learns the grid choices on top (ops/lib/iq1m_gsq.py).

Calibration (fixed): the POOL384 GPTQ corpus $W/dom/corpus_pool (47 rows, 409,600 tokens: 10 tier-1 domain buckets x 3
incl. rtl = Verilog/VHDL and gamedev/chain = Rust, tool-use first; + A192's s07 general rows, 2 per s03 bucket incl.
multilingual, vision with images, one 32k longctx row). Licences were vetted when that corpus was built
(ops/dom/corpus_spec_dom.py + ops/corpus_spec.py: permissive/attribution only, live hub licence re-read, NC refused); it
holds no held-out row of any panel. HELD-OUT for the reconstruction metrics: the highest-numbered row of each of the
domain buckets chain, gamedev, lifesci, quant, rtl, robotics (6 rows, 49,152 tokens); the other 41 rows (360,448 tokens)
are the Hessian rows. Stream = U312g (KU312 typed pools + GPTQ NVFP4 overlay), torch replay as lever 3's fidelity check
(l3_fidelity: within 0.0033 kl32 of the engine per row), U312 keep-set routing.

Hessians are not stored: the replay stores the layer's FFN inputs + routing (10 KB/token) and H = X^T X per expert is
built on the GPU from them in seconds; w2's H from the quantized w1|w3 mid activations (sequential, as s07 does).

  selftest                         CPU: format bit-exactness vs ggml C / gguf-py / d2_ref, KU312 byte reproduction,
                                   neighbour search vs exhaustive, GPTQ < RTN on synthetic data, GSQ smoke, arg parsing
  hessian --layer L                GPU (gpuq): replay U312g to layer L, dump FFN inputs + routing at L
  pilot   --layer L                GPU (gpuq): GPTQ-IQ1M on the IQ1_M pool of L; held-out metrics vs U312 RTN; write the
                                   layer + a swapped build (symlinks to KU312) for the 2-row engine kl32
  gsq     --layer L                GPU (gpuq): GSQ-style learned rounding from the pilot's GPTQ codes; same metrics; build
  report  --layer L                CPU: the registered pilot / gsq_pilot verdicts from the metrics + engine kl32
  full    [--layers ..]            GPU (gpuq): sequential GPTQ-IQ1M, per layer dump + quant + replay units -> new build
  unit ...                         internal: one replay unit per process
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import env, keepset, st_io  # noqa: E402
from ops.lib import thor_format as TF  # noqa: E402

W = env.WORK
OUT = W / "gptq_iq1m"
BUILD = W / "thor" / "KU312"
OVERLAY = W / "thor" / "overlay_nvfp4_gptq"
SRC_NR = W / "lever3" / "src_nonrouted"
CORPUS = W / "dom" / "corpus_pool"
ARM = "U312g"
HELDOUT_BUCKETS = ("chain", "gamedev", "lifesci", "quant", "rtl", "robotics")
DIM, INTER, N_LAYERS, E_ALL, TOPK = 5120, 2304, 40, 384, 6
MIN_TOK = 512          # fewer routed Hessian tokens -> the expert keeps its U312 bytes (registered)
DAMP = 0.01
FLOOR_GIB = 60
KL_ROWS = [("dsml50k", 0), ("full_a", 10)]
GIB = 2 ** 30
DEV = os.environ.get("GPTQ1M_DEVICE", "cuda")     # "cpu" only for the CPU smoke test
SMOKE = int(os.environ.get("GPTQ1M_SMOKE_EXPERTS", "0"))   # >0: CPU smoke on the first N IQ1_M experts only


def log(m):
    env.log(m, "gptq-iq1m")


def dev_sync():
    """never touch CUDA unless the device is CUDA (CPU smoke runs must not open a context: 12-07 15:00 incident)"""
    if DEV == "cuda":
        import torch
        torch.cuda.synchronize()


def layer_dir(L: int, kind: str = "pilot") -> Path:
    return OUT / kind / f"L{L:02d}"


def heldout_rows() -> tuple[list[int], list[int]]:
    rows = [json.loads(x) for x in open(CORPUS / "rows.jsonl")]
    ho = []
    for b in HELDOUT_BUCKETS:
        rs = [r["row"] for r in rows if r["bucket"] == b]
        if len(rs) != 3:
            raise SystemExit(f"corpus_pool bucket {b}: {len(rs)} rows, expected 3")
        ho.append(max(rs))
    cal = [r["row"] for r in rows if r["row"] not in ho]
    return sorted(cal), sorted(ho)


def corpus_env() -> dict:
    return dict(os.environ, V41_DOM="1", V41_DOM_PASS="pool", V41_SRC=str(SRC_NR))


def disk_free_gib(p: Path = W) -> float:
    st = os.statvfs(p)
    return st.f_bavail * st.f_frsize / GIB


def preflight(need_gib: float, what: str) -> None:
    free = disk_free_gib()
    if free - need_gib < FLOOR_GIB:
        raise SystemExit(f"{what}: disk preflight FAILED: {free:.0f} GiB free on NVMe, needs {need_gib:.0f} GiB + the "
                         f"{FLOOR_GIB} GiB floor. Free space first (e.g. $W/gguf/pooltest/*.gguf, dead replay streams); "
                         f"nothing was started.")
    log(f"{what}: disk ok, {free:.0f} GiB free, need {need_gib:.0f} + {FLOOR_GIB} GiB floor")


# ============================================================================ replay plumbing (GPU unit processes)
def install(M=None):
    """lever 3's `thor_pools` arm (KU312 typed pools via l3_thor_d2) + on-the-fly layer-0 embedding (no 16.8 GB _embed
    stream on disk: the embedding is recomputed per row exactly as replay.unit_embed writes it)."""
    from ops.lib import replay
    sys.path.insert(1, str(REPO / "ops" / "levers"))
    import l3_thor_d2
    ref = replay.arm_layer_for

    def patched(M_, args, run, arm, L, observer=None):
        if not arm.get("thor_pools"):
            return ref(M_, args, run, arm, L, observer)
        keep = arm["keep"][str(L)]
        ws = l3_thor_d2.layer_experts(Path(arm["thor_pools"]), L, "cuda")
        if sorted(ws) != sorted(keep):
            raise SystemExit(f"L{L}: pool teacher ids != keep-set")
        ex = {t: replay.FQExpert(w["w1"], w["w2"], w["w3"], args.swiglu_limit) for t, w in ws.items()}
        return replay.ArmLayer(args.n_routed_experts, keep, 1.0, ex, observer)
    replay.arm_layer_for = patched

    ri = replay.row_inputs
    st = {}

    def row_inputs(run, arm, L, r):
        if L != 0:
            return ri(run, arm, L, r)
        import torch
        s03 = replay.s03mod()
        from ops.lib import shards
        if "W" not in st:
            st["idx"] = shards.ShardIndex()
            st["W"] = st["idx"].get("embed.weight").cuda()
            st["M"] = M or env.import_reference("tilelang")
        g = run.gsl(r)
        row = run.C.rows[r]
        ids = torch.from_numpy(run.C.tokens[g].astype(np.int64)).cuda()
        h = torch.nn.functional.embedding(ids, st["W"])
        if row["images"]:
            st["vis"] = st.get("vis") or s03.build_vision(st["M"], st["idx"])
            s03.merge_images(st["M"], st["vis"], row, h, run.C.types[g])
        x = h.unsqueeze(1).repeat(1, s03.HC, 1).contiguous()[None]
        pm = torch.zeros(1, h.size(0), s03.HC, dtype=torch.float32, device="cuda")
        pm[..., 0] = 1.0
        return x, pm, replay.image_mask(run, r)
    replay.row_inputs = row_inputs


def prepare_run(root: Path, pools: Path = BUILD):
    from ops.lib import replay
    keep, fp = keepset.load(BUILD / "keepset.json")
    man = json.load(open(CORPUS / "manifest.json"))
    rows = list(range(int(man["rows"])))
    arm = {"name": ARM, "keep": keep, "thor_pools": str(pools), "overlay": str(OVERLAY)}
    return replay.prepare(root, rows, [arm], man["spec_hash"])


def unit_dump(run, L: int, out: Path, token_chunk: int = 8192) -> None:
    """phase A of a two-phase unit at layer L, keeping only what the quantizer needs: FFN input (bf16), top-6 ids and
    weights under the U312 keep-set (same arithmetic as replay.unit_layer_two_phase)."""
    import torch
    from ops.lib import replay
    s03 = replay.s03mod()
    M = replay.load_reference("tilelang", token_chunk)
    replay.install_fq_linear(M)
    install(M)
    blk, args = replay.build_layer(M, L, run.C.max_len, skip_routed=True)
    torch.set_default_device("cuda")
    if L > 0 and not run.led.done(f"{ARM}/L{L - 1}"):
        raise SystemExit(f"{ARM}: layer {L - 1} not finished")
    keep = run.arm(ARM)["keep"][str(L)]
    replay.configure(blk, replay.ArmLayer(args.n_routed_experts, keep, 1.0, {}))
    ov = replay.Overlay(blk, OVERLAY, L)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for r in run.rows:
        f = out / f"r{r:05d}.npz"
        if f.exists():
            continue
        x, pm, im = replay.row_inputs(run, ARM, L, r)
        replay.install_states(M, run, ARM, L, r)
        n = x.shape[1]
        with torch.inference_mode():
            if blk.engram is not None:
                x = s03.run_engram(blk, x, L, run.gsl(r), im, token_chunk)
            x_mid, attn_pre = replay.attn_half(blk, x, pm, token_chunk)
            hs, ii, ww = [], [], []
            for s0 in range(0, n, token_chunk):
                s1 = min(n, s0 + token_chunk)
                h = replay.ffn_input(blk, x_mid, attn_pre, s0, s1)[0]
                w, i = blk.ffn.gate(h, None if im is None else im[:, s0:s1].flatten())
                hs.append(h.contiguous().view(torch.int16).cpu().numpy())
                ii.append(i.to(torch.int16).cpu().numpy()); ww.append(w.float().cpu().numpy())
        with open(f.with_suffix(".tmp"), "wb") as fh:
            np.savez(fh, ffn_in=np.concatenate(hs), idx=np.concatenate(ii), w=np.concatenate(ww))
        os.replace(f.with_suffix(".tmp"), f)
    ov.restore()
    log(f"dump L{L}: {len(run.rows)} rows in {time.time() - t0:.0f}s")


def cmd_unit(a):
    from ops.lib import replay
    import torch
    run = replay.Run(Path(a.root))
    t0 = time.time()
    if a.what == "layer":
        install()
        replay.unit_layer(run, a.layer, "tilelang", 8192, None, skip_routed=True)
    elif a.what == "dump":
        unit_dump(run, a.layer, Path(a.out))
    log(f"unit {a.what} L{a.layer}: {time.time() - t0:.1f}s, peak cuda {(torch.cuda.max_memory_allocated() / GIB if DEV == "cuda" else 0.0):.1f} GiB")


def sub(argv: list[str]) -> float:
    t0 = time.time()
    rc = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), *argv], env=corpus_env()).returncode
    if rc:
        raise SystemExit(f"unit {argv} failed rc={rc} (resumable: rerun)")
    return time.time() - t0


def cmd_hessian(a):
    L = a.layer
    d = layer_dir(L)
    dump = d / "dump"
    meta_p = d / "hessian.json"
    if meta_p.exists():
        log(f"hessian L{L}: already done ({meta_p})")
        return
    root = d / "replay"
    man = json.load(open(CORPUS / "manifest.json"))
    T = int(man["tokens_total"])
    need = T * (4 * DIM * 2 + 16 + DIM * 2 + 48) / GIB + 3.0 - (sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / GIB if root.exists() else 0)
    preflight(need, f"hessian L{L}")
    if a.dry_run:
        print(json.dumps({"layer": L, "need_gib": need, "rows": heldout_rows(), "root": str(root)}))
        return
    root.mkdir(parents=True, exist_ok=True)
    os.environ.update(V41_DOM="1", V41_DOM_PASS="pool", V41_SRC=str(SRC_NR))
    prepare_run(root)
    times = {}
    for l in range(L):
        times[f"L{l}"] = sub(["unit", "layer", "--root", str(root), "--layer", str(l)])
        log(f"hessian L{L}: replay layer {l} {times[f'L{l}']:.0f}s")
    times["dump"] = sub(["unit", "dump", "--root", str(root), "--layer", str(L), "--out", str(dump)])
    cal, ho = heldout_rows()
    meta = {"layer": L, "arm": ARM, "build": str(BUILD), "overlay": str(OVERLAY), "corpus": str(CORPUS),
            "spec_hash": man["spec_hash"], "cal_rows": cal, "heldout_rows": ho, "tokens": T, "unit_seconds": times,
            "replay_s_per_layer": float(np.mean([times[f"L{l}"] for l in range(L)])) if L else None, "ts": env.now()}
    env.atomic_json(meta_p, meta)
    shutil.rmtree(root)                 # the stream is dead weight once the layer's inputs are dumped
    log(f"hessian L{L}: done; replay stream deleted; dump {sum(f.stat().st_size for f in dump.glob('*.npz')) / GIB:.1f} GiB")


# ============================================================================ quantization of one layer (GPU)
class Dump:
    """the layer's FFN inputs and routing on the GPU, split into Hessian (cal) and held-out (ho) tokens"""

    def __init__(self, L: int, full_dir: Path | None = None):
        import torch
        from ops.lib import replay
        d = full_dir or layer_dir(L)
        if full_dir:
            self.cal_rows, self.ho_rows = heldout_rows()
        else:
            meta = json.load(open(d / "hessian.json"))
            self.cal_rows, self.ho_rows = meta["cal_rows"], meta["heldout_rows"]
        X, I_, Wt, ho = [], [], [], []
        for r in sorted(self.cal_rows + self.ho_rows):
            z = np.load(d / "dump" / f"r{r:05d}.npz")
            X.append(torch.from_numpy(z["ffn_in"]).view(torch.bfloat16).to(DEV))
            I_.append(torch.from_numpy(z["idx"].astype(np.int64)).to(DEV))
            Wt.append(torch.from_numpy(z["w"]).to(DEV))
            ho.append(torch.full((z["idx"].shape[0],), r in self.ho_rows, dtype=torch.bool, device=DEV))
        self.X = torch.cat(X)
        self.idx, self.w, self.ho = torch.cat(I_), torch.cat(Wt), torch.cat(ho)
        self.Xq = torch.empty_like(self.X)
        for s in range(0, self.X.shape[0], 32768):
            self.Xq[s:s + 32768] = replay.fake_act_quant(self.X[s:s + 32768])
        self.ho_pos = torch.where(self.ho)[0]
        self.ho_map = torch.full((self.X.shape[0],), -1, dtype=torch.int64, device=DEV)
        self.ho_map[self.ho_pos] = torch.arange(self.ho_pos.numel(), device=DEV)

    def tokens(self, e: int, heldout: bool):
        import torch
        pos, slot = torch.where(self.idx == e)
        m = self.ho[pos] if heldout else ~self.ho[pos]
        pos, slot = pos[m], slot[m]
        return pos, self.w[pos, slot]


def mid_act(w1, w3, x, gw, limit):
    """s07._mid / FQExpert: (routing weight * silu(gate) * clamp(up)) in bf16, from raw bf16 ffn inputs"""
    import torch
    import torch.nn.functional as F
    from ops.lib import replay
    xq = replay.fake_act_quant(x)
    gate = F.linear(xq, w1).float()
    up = F.linear(xq, w3).float()
    up = torch.clamp(up, min=-limit, max=limit)
    gate = torch.clamp(gate, max=limit)
    return (gw[:, None] * (F.silu(gate) * up)).to(x.dtype)


def expert_out(ws, x, gw, limit):
    import torch.nn.functional as F
    from ops.lib import replay
    m = mid_act(ws["w1"], ws["w3"], x, gw, limit)
    return F.linear(replay.fake_act_quant(m), ws["w2"]).float()


def gram(A):
    import torch
    A = A.float()
    return A.T @ A if A.shape[0] else torch.zeros(A.shape[1], A.shape[1], device=A.device)


class Metrics:
    """held-out reconstruction per arm: per-expert w13 and expert-output squared errors vs the source (MXFP4) expert,
    and the layer's routed MoE output (sum over all routed slots, routing weight included)."""

    def __init__(self, dump: Dump, arms: list[str]):
        import torch
        n = dump.ho_pos.numel()
        self.dump, self.arms = dump, arms
        self.y = {a: torch.zeros(n, DIM, dtype=torch.float32, device=DEV) for a in ["fp", *arms]}
        self.per = {}

    def add(self, e: int, ws: dict, limit: float):
        """ws: {arm: {w1, w3, w2} bf16} incl. 'fp'"""
        import torch
        pos, gw = self.dump.tokens(e, True)
        rec = {"n_ho": int(pos.numel())}
        if pos.numel():
            x = self.dump.X[pos]
            xq = self.dump.Xq[pos].float()
            hp = self.dump.ho_map[pos]
            ref13 = torch.cat([xq @ ws["fp"]["w1"].float().T, xq @ ws["fp"]["w3"].float().T], 1)
            oref = expert_out(ws["fp"], x, gw, limit)
            self.y["fp"].index_add_(0, hp, oref)
            rec["w13_ref"] = float((ref13 ** 2).sum())
            rec["out_ref"] = float((oref ** 2).sum())
            for a in self.arms:
                o13 = torch.cat([xq @ ws[a]["w1"].float().T, xq @ ws[a]["w3"].float().T], 1)
                rec[f"w13_{a}"] = float(((o13 - ref13) ** 2).sum())
                oa = expert_out(ws[a], x, gw, limit)
                rec[f"out_{a}"] = float(((oa - oref) ** 2).sum())
                self.y[a].index_add_(0, hp, oa)
        self.per[str(e)] = {**self.per.get(str(e), {}), **rec}

    def summary(self, experts: list[int]) -> dict:
        P = [self.per[str(e)] for e in experts if self.per.get(str(e), {}).get("n_ho")]
        s = lambda k: sum(p.get(k, 0.0) for p in P)  # noqa: E731
        yref = float((self.y["fp"] ** 2).sum())
        out = {"n_experts_scored": len(P), "n_ho_tokens": int(self.dump.ho_pos.numel())}
        for a in self.arms:
            out[a] = {"w13_rel": s(f"w13_{a}") / max(s("w13_ref"), 1e-30), "out_rel": s(f"out_{a}") / max(s("out_ref"), 1e-30),
                      "layer_rel": float(((self.y[a] - self.y["fp"]) ** 2).sum()) / max(yref, 1e-30)}
        return out


class LayerSrc:
    """KU312 layer L: slots, U312 weights (dequant), the IQ1_M pool's D2 tensors, source (MXFP4) weights"""

    def __init__(self, L: int, build: Path = BUILD):
        sys.path.insert(1, str(REPO / "ops" / "levers"))
        import l3_thor_d2
        self.L = L
        self.lay = l3_thor_d2.Layer(build, L)
        self.slots = self.lay.slots()
        iq = [P for P in self.lay.pools if P["level"] == "IQ1_M"]
        if len(iq) != 1:
            raise SystemExit(f"L{L}: {len(iq)} IQ1_M pools")
        self.pool = iq[0]
        self.iq_ids = [int(t) for t in self.pool["teacher"]]

    def u312(self, P, j):
        import torch
        return self.lay.expert(P, j, DEV, torch.bfloat16)

    def iq_d2(self, proj: str, j: int) -> np.ndarray:
        return self.lay._arr(self.pool, proj, j)


def source_weights(L: int, ids: list[int], threads: int = 4) -> dict:
    """{e: {w1, w3, w2}} float32 numpy from the MXFP4 master (Seagate)"""
    from concurrent.futures import ThreadPoolExecutor
    from ops.s5 import quant as Q
    jobs = [(e, p) for e in ids for p in ("w1", "w3", "w2")]
    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(lambda t: Q.master_f32(L, t[0], t[1]), jobs))
    out = {}
    for (e, p), w in zip(jobs, res):
        out.setdefault(e, {})[p] = w
    return out


def bf(ws: dict) -> dict:
    import torch
    return {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v).to(DEV, torch.bfloat16) for k, v in ws.items()}


def write_build(L: int, new_d2: dict, out_dir: Path, note: dict) -> Path:
    """KU312 with layer L's IQ1_M pool rows replaced (new_d2: {proj: {pool index j: bytes}}); every other file a symlink.
    -> the build dir (out_dir/build)."""
    b = out_dir / "build"
    if b.exists():
        shutil.rmtree(b)
    b.mkdir(parents=True)
    fname = TF.layer_file(L)
    rd = st_io.Reader(BUILD / fname)
    m = json.load(open(BUILD / "thor.json"))
    pool = [P for P in m["pools"][str(L)]["pools"] if P["level"] == "IQ1_M"][0]
    names = sorted(rd.names(), key=rd.offset)
    items = []
    for n in names:
        arr = np.asarray(rd.get(n))
        for proj, rows in new_d2.items():
            if n == pool["src"][proj]["t"]:
                arr = np.array(arr)
                first = int(pool["src"][proj].get("first", 0))
                for j, by in rows.items():
                    assert by.nbytes == arr[first + j].nbytes, (n, j)
                    arr[first + j] = np.asarray(by).reshape(arr[first + j].shape)
        items.append((n, rd.dtype(n), arr))
    st_io.write(b / fname, items, metadata={**rd.meta, "gptq_iq1m": json.dumps(note)})
    for f in os.listdir(BUILD):
        if f not in (fname, "thor.json"):
            os.symlink(BUILD / f, b / f)
    m["files"][fname] = {"bytes": (b / fname).stat().st_size, "sha256": TF.sha256_file(b / fname)}
    m.setdefault("s5", {})["gptq_iq1m"] = {"base": str(BUILD), "changed_layer": L, **note}
    env.atomic_json(b / "thor.json", m)
    hdr_old, _ = st_io.header(BUILD / fname)
    hdr_new, _ = st_io.header(b / fname)
    hdr_old.pop("__metadata__", None); hdr_new.pop("__metadata__", None)
    assert {k: (v["dtype"], v["shape"]) for k, v in hdr_old.items()} == {k: (v["dtype"], v["shape"]) for k, v in hdr_new.items()}
    return b


def quantize_layer(L: int, src: LayerSrc, dump: Dump, B: int, metrics: Metrics | None, limit: float, log_=log):
    """GPTQ-IQ1M of the IQ1_M pool (Hessian tokens of `dump`). -> ({proj: {j: D2 bytes}}, per-expert info, timings,
    gptq weights {e: {w1,w3,w2} bf16} kept only if metrics is None (else consumed))"""
    import torch
    from ops.lib import iq1m_gptq as I
    torch.backends.cuda.matmul.allow_tf32 = True          # fake-quant inputs are e4m3 x 2^k: exact in tf32
    tab = I.Tables(DEV)
    tm = {"src_read": 0.0, "hessian": 0.0, "gptq": 0.0, "pack": 0.0, "eval": 0.0}
    new = {"w1": {}, "w3": {}, "w2": {}}
    info = {}
    ids = src.iq_ids[:SMOKE] if SMOKE else src.iq_ids
    for g0 in range(0, len(ids), B):
        grp = ids[g0:g0 + B]
        t = time.time(); sw = source_weights(L, grp); tm["src_read"] += time.time() - t
        t = time.time()
        toks = {e: dump.tokens(e, False) for e in grp}
        ncal = {e: int(toks[e][0].numel()) for e in grp}
        q = [e for e in grp if ncal[e] >= MIN_TOK]
        Hin = torch.stack([gram(dump.Xq[toks[e][0]]) for e in q]) if q else None
        tm["hessian"] += time.time() - t
        gq = {}
        if q:
            t = time.time()
            W13 = torch.stack([torch.from_numpy(np.concatenate([sw[e]["w1"], sw[e]["w3"]])) for e in q]).to(DEV)
            c13, W13q = I.gptq(W13, Hin, tab, damp=DAMP)
            del Hin
            tm["gptq"] += time.time() - t
            t = time.time()
            Hm = []
            for k, e in enumerate(q):
                w1q, w3q = W13q[k, :INTER].to(torch.bfloat16), W13q[k, INTER:].to(torch.bfloat16)
                pos, gw = toks[e]
                mq = mid_act(w1q, w3q, dump.X[pos], gw, limit)
                from ops.lib import replay
                Hm.append(gram(replay.fake_act_quant(mq)))
            Hm = torch.stack(Hm)
            tm["hessian"] += time.time() - t
            t = time.time()
            W2 = torch.stack([torch.from_numpy(sw[e]["w2"]) for e in q]).to(DEV)
            c2, W2q = I.gptq(W2, Hm, tab, damp=DAMP)
            del Hm
            dev_sync(); tm["gptq"] += time.time() - t
            t = time.time()
            for k, e in enumerate(q):
                j = ids.index(e)
                sub13 = {kk: v[k:k + 1] for kk, v in c13.items()}
                for proj, sl in (("w1", slice(0, INTER)), ("w3", slice(INTER, 2 * INTER))):
                    cc = {kk: v[:, sl] for kk, v in sub13.items()}
                    new[proj][j] = I.pack_d2(cc, 0, INTER, DIM)
                new["w2"][j] = I.pack_d2(c2, k, DIM, INTER)
                gq[e] = {"w1": W13q[k, :INTER].to(torch.bfloat16), "w3": W13q[k, INTER:].to(torch.bfloat16),
                         "w2": W2q[k].to(torch.bfloat16)}
            tm["pack"] += time.time() - t
            del W13, W13q, W2, W2q
        for e in grp:
            info[str(e)] = {"n_cal": ncal[e], "gptq": e in gq}
        if metrics is not None:
            t = time.time()
            for e in grp:
                j = ids.index(e)
                u = src.u312(src.pool, j)
                metrics.add(e, {"fp": bf(sw[e]), "rtn": u, "gptq": gq.get(e, u)}, limit)
            tm["eval"] += time.time() - t
        (torch.cuda.empty_cache() if DEV == "cuda" else None)
        log_(f"L{L}: experts {g0}..{g0 + len(grp) - 1}: GPTQ {len(q)}/{len(grp)}; t {json.dumps({k: round(v) for k, v in tm.items()})}")
    return new, info, tm


def other_slots_metrics(L: int, src: LayerSrc, metrics: Metrics, limit: float, arms: list[str]):
    """non-IQ1_M slots: every arm keeps the U312 weights (only the routed-sum metric needs them)"""
    others = [(P, j, t) for P, j, t in src.slots if P is not src.pool]
    if not others:
        return
    sw = source_weights(L, [t for _, _, t in others])
    for P, j, t in others:
        u = src.u312(P, j)
        metrics.add(t, {"fp": bf(sw[t]), **{a: u for a in arms}}, limit)


def model_limit() -> float:
    return float(json.load(open(env.INFERENCE / "config.json"))["swiglu_limit"])


def cmd_pilot(a):
    import torch
    L = a.layer
    d = layer_dir(L)
    rep = d / "pilot.json"
    if rep.exists():
        log(f"pilot L{L}: done ({rep})")
        return
    preflight(4.0, f"pilot L{L}")
    t0 = time.time()
    dump = Dump(L)
    t_load = time.time() - t0
    src = LayerSrc(L)
    lim = model_limit()
    met = Metrics(dump, ["rtn", "gptq"])
    t1 = time.time()
    new, info, tm = quantize_layer(L, src, dump, a.batch, met, lim)
    t_q = time.time() - t1
    other_slots_metrics(L, src, met, lim, ["rtn", "gptq"])
    note = {"method": "GPTQ-IQ1M (ops/lib/iq1m_gptq.py)", "damp": DAMP, "min_tok": MIN_TOK, "corpus": str(CORPUS),
            "cal_rows": dump.cal_rows, "gptq_experts": sum(v["gptq"] for v in info.values())}
    t2 = time.time()
    b = write_build(L, new, d, note)
    t_w = time.time() - t2
    hm = json.load(open(d / "hessian.json"))
    res = {"layer": L, "ts": env.now(), "build": str(b), "n_iq1m": len(src.iq_ids),
           "n_gptq": note["gptq_experts"], "n_fallback_u312": len(src.iq_ids) - note["gptq_experts"],
           "cal_tokens_per_expert": {"min": min(v["n_cal"] for v in info.values()), "median": float(np.median([v["n_cal"] for v in info.values()])),
                                     "max": max(v["n_cal"] for v in info.values())},
           "metrics_heldout": met.summary(src.iq_ids), "metrics_layer_all_slots": met.summary([t for _, _, t in src.slots]),
           "per_expert": {**met.per, **{k: {**met.per.get(k, {}), **v} for k, v in info.items()}},
           "seconds": {"dump_load": t_load, "quantize_total": t_q, **tm, "write_build": t_w,
                       "replay_per_layer": hm.get("replay_s_per_layer"), "dump_unit": hm["unit_seconds"].get("dump")},
           "peak_cuda_gib": (torch.cuda.max_memory_allocated() / GIB if DEV == "cuda" else 0.0)}
    s = res["seconds"]
    per_layer = (s["replay_per_layer"] or 0) + (s["dump_unit"] or 0) + t_load + s["quantize_total"] - s["eval"] + t_w
    res["full_run_estimate_h"] = {"per_layer_s": per_layer, "x40_h": per_layer * N_LAYERS / 3600,
                                  "basis": "measured replay s/layer + dump unit + dump load + quantize (minus held-out eval) + layer write"}
    env.atomic_json(rep, res)
    log(f"pilot L{L}: {json.dumps(res['metrics_layer_all_slots'])}; full-run estimate {res['full_run_estimate_h']['x40_h']:.1f} h")


# ============================================================================ GSQ pilot (GPU)
def cmd_gsq(a):
    import torch
    from ops.lib import iq1m_gptq as I, iq1m_gsq as S, replay
    torch.backends.cuda.matmul.allow_tf32 = True
    L = a.layer
    d = layer_dir(L)
    gd = d / "gsq"
    rep = gd / "gsq.json"
    if rep.exists():
        log(f"gsq L{L}: done ({rep})")
        return
    pil = json.load(open(d / "pilot.json"))
    gd.mkdir(parents=True, exist_ok=True)
    preflight(4.0, f"gsq L{L}")
    dump = Dump(L)
    src = LayerSrc(L)
    gsrc = LayerSrc(L, Path(pil["build"]))
    lim = model_limit()
    tab = I.Tables(DEV)
    nb = S.Neighbours(tab, a.kc)
    met = Metrics(dump, ["rtn", "gptq", "gsq"])
    R_ = I.d2ref()
    new = {"w1": {}, "w3": {}, "w2": {}}
    tm = {"src_read": 0.0, "hessian": 0.0, "stage1": 0.0, "stage2": 0.0, "pack": 0.0, "eval": 0.0}
    changed = []
    ids = src.iq_ids[:SMOKE] if SMOKE else src.iq_ids
    gq_ids = [int(e) for e, v in pil["per_expert"].items() if v.get("gptq")]
    kw = dict(steps=a.steps, lr=a.lr, seed=1207)
    for g0 in range(0, len(ids), a.batch):
        grp = ids[g0:g0 + a.batch]
        t = time.time(); sw = source_weights(L, grp); tm["src_read"] += time.time() - t
        q = [e for e in grp if e in gq_ids]
        out = {}
        if q:
            J = [ids.index(e) for e in q]
            codes = {p: [I.from_d2ref(R_.d2_unpack(gsrc.iq_d2(p, j).reshape(-1), "iq1_m", *(
                (INTER, DIM) if p != "w2" else (DIM, INTER))), DEV) for j in J] for p in ("w1", "w3", "w2")}
            cat = lambda cs: {k: torch.cat([c[k] for c in cs]) for k in cs[0]}  # noqa: E731
            c13 = {k: torch.cat([cat(codes["w1"])[k], cat(codes["w3"])[k]], 1) for k in codes["w1"][0]}
            c2 = cat(codes["w2"])
            t = time.time()
            toks = {e: dump.tokens(e, False) for e in q}
            Hin = torch.stack([gram(dump.Xq[toks[e][0]]) for e in q])
            tm["hessian"] += time.time() - t
            t = time.time()
            W13 = torch.stack([torch.from_numpy(np.concatenate([sw[e]["w1"], sw[e]["w3"]])) for e in q]).to(DEV)
            h13, W13h, st1 = S.learn(c13, W13, Hin, Hin, nb, **kw)
            dev_sync(); tm["stage1"] += time.time() - t
            del Hin
            t = time.time()
            Hqq, Hqf = [], []
            for k, e in enumerate(q):
                pos, gw = toks[e]
                mq = replay.fake_act_quant(mid_act(W13h[k, :INTER].to(torch.bfloat16), W13h[k, INTER:].to(torch.bfloat16), dump.X[pos], gw, lim)).float()
                mf = replay.fake_act_quant(mid_act(torch.from_numpy(sw[e]["w1"]).to(DEV, torch.bfloat16),
                                                   torch.from_numpy(sw[e]["w3"]).to(DEV, torch.bfloat16), dump.X[pos], gw, lim)).float()
                Hqq.append(mq.T @ mq); Hqf.append(mq.T @ mf)
            Hqq, Hqf = torch.stack(Hqq), torch.stack(Hqf)
            tm["hessian"] += time.time() - t
            t = time.time()
            W2 = torch.stack([torch.from_numpy(sw[e]["w2"]) for e in q]).to(DEV)
            h2, W2h, st2 = S.learn(c2, W2, Hqq, Hqf, nb, **kw)
            dev_sync(); tm["stage2"] += time.time() - t
            del Hqq, Hqf
            changed.append((len(q), st1["changed_frac"], st2["changed_frac"]))
            t = time.time()
            for k, e in enumerate(q):
                j = ids.index(e)
                sub13 = {kk: v[k:k + 1] for kk, v in h13.items()}
                for proj, sl in (("w1", slice(0, INTER)), ("w3", slice(INTER, 2 * INTER))):
                    new[proj][j] = I.pack_d2({kk: v[:, sl] for kk, v in sub13.items()}, 0, INTER, DIM)
                new["w2"][j] = I.pack_d2(h2, k, DIM, INTER)
                out[e] = {"w1": W13h[k, :INTER].to(torch.bfloat16), "w3": W13h[k, INTER:].to(torch.bfloat16), "w2": W2h[k].to(torch.bfloat16)}
            tm["pack"] += time.time() - t
            del W13, W2
        t = time.time()
        for e in grp:
            j = ids.index(e)
            u = src.u312(src.pool, j)
            g = gsrc.u312(gsrc.pool, j)
            met.add(e, {"fp": bf(sw[e]), "rtn": u, "gptq": g, "gsq": out.get(e, g)}, lim)
        tm["eval"] += time.time() - t
        del sw, out
        if q:
            del codes, c13, c2, h13, h2, W13h, W2h
        gc.collect()
        (torch.cuda.empty_cache() if DEV == "cuda" else None)
        log(f"gsq L{L}: experts {g0}..{g0 + len(grp) - 1}: {len(q)} learned; t {json.dumps({k: round(v) for k, v in tm.items()})}")
    other_slots_metrics(L, src, met, lim, ["rtn", "gptq", "gsq"])
    b = write_build(L, new, gd, {"method": "GSQ-style learned IQ1_M rounding (ops/lib/iq1m_gsq.py) from GPTQ-IQ1M codes",
                                 "steps": a.steps, "lr": a.lr, "kc": a.kc})
    hm = json.load(open(d / "hessian.json"))
    learn_s = tm["hessian"] + tm["stage1"] + tm["stage2"] + tm["pack"] + tm["src_read"]
    per_layer = learn_s + (hm.get("replay_s_per_layer") or 0) + (hm["unit_seconds"].get("dump") or 0)
    res = {"layer": L, "ts": env.now(), "build": str(b), "n_learned": len(gq_ids), "steps": a.steps, "lr": a.lr, "kc": a.kc,
           "changed_frac_w13_w2": changed, "metrics_heldout": met.summary(ids),
           "metrics_layer_all_slots": met.summary([t for _, _, t in src.slots]), "per_expert": met.per, "seconds": tm,
           "per_layer_s": per_layer, "x40_h": per_layer * N_LAYERS / 3600,
           "basis": "measured GSQ (src read + Hessians + stage 1 + stage 2 + pack) + measured replay s/layer + dump unit",
           "peak_cuda_gib": (torch.cuda.max_memory_allocated() / GIB if DEV == "cuda" else 0.0)}
    env.atomic_json(rep, res)
    log(f"gsq L{L}: {json.dumps(res['metrics_layer_all_slots'])}; full GSQ x40 = {res['x40_h']:.1f} h")


# ============================================================================ verdicts (CPU)
def kl_pair(arm_root: Path, arm: str, ctrl_root: Path, ctrl: str) -> dict:
    """paired per-token kl32 / top-1 differences arm - ctrl on KL_ROWS (identical scored positions)"""
    from ops.lib import metrics, stats
    sys.path.insert(0, str(REPO / "ops" / "gguf"))
    import validate as V
    ks, ag, rid = [], [], []
    for panel, r in KL_ROWS:
        corp, s03 = V.paths(panel)
        C, T = metrics.corpus(corp), metrics.teacher(s03)
        x = metrics.load_arm(arm_root / panel, arm, [r], C, T)
        y = metrics.load_arm(ctrl_root / panel, ctrl, [r], C, T)
        assert np.array_equal(x["pos"], y["pos"])
        ks.append(x["kl32"] - y["kl32"]); ag.append(x["agree"].astype(float) - y["agree"].astype(float))
        rid.append(np.full(x["kl32"].size, f"{panel}:{r}"))
    k, g, c = np.concatenate(ks), np.concatenate(ag), np.concatenate(rid)
    return {"kl32_diff": float(k.mean()), "top1_diff": float(g.mean()), "n_tokens": int(k.size),
            "per_row_kl32_diff": {str(rr): float(kk.mean()) for rr, kk in zip(KL_ROWS, ks)},
            "reported_ci": stats.cluster_bootstrap_mean(k, c, n_draws=10000, seed=1207)}


def cmd_report(a):
    L = a.layer
    d = layer_dir(L)
    ctrl = W / "lever2" / "ab"
    if a.what == "pilot":
        p = json.load(open(d / "pilot.json"))
        m = p["metrics_heldout"]; ml = p["metrics_layer_all_slots"]
        P1 = {"out_ratio": m["gptq"]["out_rel"] / m["rtn"]["out_rel"], "layer_ratio": ml["gptq"]["layer_rel"] / ml["rtn"]["layer_rel"]}
        P1["pass"] = bool(P1["out_ratio"] <= 0.97 and P1["layer_ratio"] <= 0.97)
        P2 = kl_pair(d / "ab", f"G{L}", ctrl, "U312g")
        P2["pass"] = bool(P2["kl32_diff"] < 0 and P2["top1_diff"] >= -0.005)
        res = {"layer": L, "P1": P1, "P2": P2, "verdict": "PASS" if P1["pass"] and P2["pass"] else "FAIL",
               "full_run_estimate_h": p["full_run_estimate_h"], "ts": env.now()}
        env.atomic_json(d / "pilot_verdict.json", res)
    else:
        g = json.load(open(d / "gsq" / "gsq.json"))
        ml = g["metrics_layer_all_slots"]
        K = kl_pair(d / "ab", f"S{L}", d / "ab", f"G{L}")
        Q1 = {"layer_ratio_gsq_over_gptq": ml["gsq"]["layer_rel"] / ml["gptq"]["layer_rel"]}
        Q1["pass"] = bool(Q1["layer_ratio_gsq_over_gptq"] <= 0.95)
        K["pass"] = bool(K["kl32_diff"] < 0)
        T = {"x40_h": g["x40_h"], "max_h": 96.0, "pass": bool(g["x40_h"] <= 96.0)}
        res = {"layer": L, "time": T, "recon": Q1, "kl32_vs_gptq": K,
               "decision": "SCHEDULE full GSQ" if T["pass"] and Q1["pass"] and K["pass"] else "do NOT schedule full GSQ",
               "ts": env.now()}
        env.atomic_json(d / "gsq_verdict.json", res)
    print(json.dumps(res, indent=1, default=float))


# ============================================================================ full run (GPU)
def full_need_gib(root: Path, outb: Path, pending: list[int]) -> float:
    """NVMe still to be written by the replay stream + one layer dump + slack (the layer files are budgeted per layer)"""
    T = int(json.load(open(CORPUS / "manifest.json"))["tokens_total"])
    have = sum(f.stat().st_blocks * 512 for f in root.rglob("*") if f.is_file()) / GIB if root.exists() else 0.0
    return max(0.0, T * (4 * DIM * 2 + 16 + DIM * 2 + 48) / GIB + 5.0 - have)


def full_prepare_build(outb: Path) -> None:
    """outb = a symlink farm of KU312 (+ its own thor.json); cmd_full replaces one layer link at a time. Nothing is ever
    written through a link (os.replace swaps the directory entry)."""
    outb.mkdir(parents=True, exist_ok=True)
    for f in os.listdir(BUILD):
        if f != "thor.json" and not os.path.lexists(outb / f):
            os.symlink(BUILD / f, outb / f)
    if not (outb / "thor.json").exists():
        shutil.copyfile(BUILD / "thor.json", outb / "thor.json")


def cmd_full(a):
    """Sequential GPTQ-IQ1M over the layers (rewritten 2026-12-10 before any full-run data; see SPRINT_LOG): per layer the
    PILOT's three processes: `unit dump` (FFN inputs under the stream of the already re-rounded layers < L), `unit quant`
    (quantize + write the layer file), `unit layer` (advance the stream through layer L with its new experts). A layer is
    done when the replay ledger has it. Output $W/gptq_iq1m/full/KU312g1m. Resumable. Exit 5 = the next layer would
    breach the NVMe floor: stash finished layer files elsewhere (symlink back) and rerun."""
    os.environ.update(V41_DOM="1", V41_DOM_PASS="pool", V41_SRC=str(SRC_NR))
    root = OUT / "full" / "replay"
    outb = OUT / "full" / "KU312g1m"
    ledp = root / "ledger.json"

    def done(L):
        return ledp.exists() and bool(json.load(open(ledp)).get(f"{ARM}/L{L}", {}).get("done"))
    pending = [L for L in (a.layers or range(N_LAYERS)) if not done(L)]

    def room(tag):
        need = full_need_gib(root, outb, pending) + 2 * 2.8
        if disk_free_gib() - need < FLOOR_GIB:
            log(f"full {tag}: STOP, {disk_free_gib():.0f} GiB free, next layer needs {need:.0f} + the {FLOOR_GIB} GiB floor; "
                f"stash finished layer files and rerun")
            raise SystemExit(5)
    if a.dry_run:
        print(json.dumps({"pending": pending, "free_gib": disk_free_gib(), "replay_need_gib": full_need_gib(root, outb, pending)}))
        room("preflight")
        return
    root.mkdir(parents=True, exist_ok=True)
    full_prepare_build(outb)
    prepare_run(root, outb)
    for L in pending:
        room(f"L{L}")
        t0 = time.time()
        d = layer_dir(L, "full")
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "layer.json").exists():
            sub(["unit", "dump", "--root", str(root), "--layer", str(L), "--out", str(d / "dump")])
            sub(["unit", "quant", "--root", str(root), "--layer", str(L), "--out", str(outb), "--batch", str(a.batch)])
        sub(["unit", "layer", "--root", str(root), "--layer", str(L)])
        if not done(L):
            raise SystemExit(f"full L{L}: replay unit returned but the ledger has no {ARM}/L{L}")
        shutil.rmtree(d / "dump", ignore_errors=True)
        log(f"full: L{L} done {time.time() - t0:.0f}s; NVMe free {disk_free_gib():.0f} GiB")


def unit_quant(a):
    """layer L of the full run: the pilot's quantizer on full/L<LL>/dump, the new layer file into --out, layer.json"""
    import torch
    L, outb = a.layer, Path(a.out)
    d = layer_dir(L, "full")
    fname = TF.layer_file(L)
    dump = Dump(L, d)
    src = LayerSrc(L)
    met = Metrics(dump, ["rtn", "gptq"])
    new, info, tm = quantize_layer(L, src, dump, a.batch, met, model_limit())
    n = sum(v["gptq"] for v in info.values())
    b = write_build(L, new, d / "tmp", {"method": "GPTQ-IQ1M full (sequential)", "damp": DAMP, "min_tok": MIN_TOK,
                                        "corpus": str(CORPUS), "cal_rows": dump.cal_rows, "gptq_experts": n})
    ent = json.load(open(b / "thor.json"))["files"][fname]
    os.replace(b / fname, outb / fname)
    m = json.load(open(outb / "thor.json"))
    m["files"][fname] = ent
    m.setdefault("s5", {}).setdefault("gptq_iq1m_full", {})[str(L)] = {"n_gptq": n}
    env.atomic_json(outb / "thor.json", m)
    env.atomic_json(d / "layer.json", {"layer": L, "n_iq1m": len(src.iq_ids), "n_gptq": n, "sha256": ent["sha256"],
                                       "metrics_heldout": met.summary(src.iq_ids), "seconds": tm, "info": info, "ts": env.now()})
    shutil.rmtree(d / "tmp", ignore_errors=True)
    r = met.summary(src.iq_ids)
    log(f"quant L{L}: {n}/{len(src.iq_ids)} GPTQ; held-out out_rel gptq/rtn {r['gptq']['out_rel'] / r['rtn']['out_rel']:.4f}; "
        f"peak cuda {(torch.cuda.max_memory_allocated() / GIB if DEV == 'cuda' else 0.0):.1f} GiB")


# ============================================================================ CPU selftest
def cmd_selftest(a):
    import ctypes
    import torch
    from ops.lib import iq1m_gptq as I, iq1m_gsq as S
    from ops.s5 import quant as Q
    torch.set_num_threads(a.threads)
    res = {"ts": env.now()}
    R_ = I.d2ref()
    tab = I.Tables("cpu")
    rng = np.random.default_rng(1207)
    # (1) dequant of random codes: ours == ggml C dequantize_row_iq1_m == gguf-py == d2_ref
    N, K = 8, 1024
    c = {"fmt": "iq1_m", "d": rng.uniform(1e-4, 1e-2, (N, K // 256)).astype(np.float16), "grid": rng.integers(0, 2048, (N, K // 8)).astype(np.uint16),
         "dneg": rng.integers(0, 2, (N, K // 8)).astype(np.uint8), "ls": rng.integers(0, 8, (N, K // 16)).astype(np.uint8)}
    blk = np.ascontiguousarray(R_.to_ggml_blocks(c))
    lib = ctypes.CDLL(str(Q.GGML_LIB))
    lib.dequantize_row_iq1_m.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    y = np.empty(N * K, np.float32)
    lib.dequantize_row_iq1_m(blk.ctypes.data, y.ctypes.data, N * K)
    mine = I.dequant(I.from_d2ref(c), tab)[0].numpy().reshape(-1)
    sys.path.insert(0, str(REPO / "llamacpp" / "fork-pub" / "gguf-py"))
    from gguf import quants, GGMLQuantizationType
    gp = quants.dequantize(blk.reshape(N, -1), GGMLQuantizationType.IQ1_M).reshape(-1).astype(np.float32)
    ref = R_.dequant_codes(c, None, R_.load_grids()).reshape(-1).astype(np.float32)
    res["dequant_eq"] = {"ggml_c": bool(np.array_equal(y, mine)), "gguf_py": bool(np.array_equal(gp, mine)),
                         "d2_ref": bool(np.array_equal(ref, mine))}
    # (2) KU312 sample (layer 17, IQ1_M pool slot 5, all three projections): D2 round trip, torch dequant ==
    # quant.dequant_part, ggml C re-quantization from the master == the stored bytes (writer path reproduces U312)
    m = json.load(open(BUILD / "thor.json"))
    L = a.layer
    P = [p for p in m["pools"][str(L)]["pools"] if p["level"] == "IQ1_M"][0]
    rd = st_io.Reader(BUILD / TF.layer_file(L))
    j = 5
    e = P["teacher"][j]
    imp = Q.importance(L)
    ku = {}
    for proj in (a.projs.split(",")):
        o, i = Q.SHAPE[proj]
        buf = np.ascontiguousarray(np.asarray(rd.get(P["src"][proj]["t"])[j]))
        cc = R_.d2_unpack(buf.reshape(-1), "iq1_m", o, i)
        rt = np.array_equal(np.asarray(R_.d2_pack(cc)).reshape(-1), buf.reshape(-1))
        dq = I.dequant(I.from_d2ref(cc), tab)[0].numpy()
        eqd = np.array_equal(dq, Q.dequant_part(buf, "D2_IQ1_M", o, i))
        packed = np.array_equal(np.asarray(I.pack_d2(I.from_d2ref(cc), 0, o, i)).reshape(-1), buf.reshape(-1))
        t0 = time.time()
        b2, _ = Q.quant_part(L, e, proj, "", "D2_IQ1_M", slice(None), slice(None), imp)
        rep = np.array_equal(np.asarray(b2).reshape(-1), buf.reshape(-1))
        Wm = torch.from_numpy(Q.master_f32(L, e, proj))[None]
        A = torch.from_numpy(imp["mid"][e] if proj == "w2" else imp["in"][e])[None, None]
        _, Wr = I.rtn(Wm.clone(), A, tab)
        rel = lambda Wh: float(((A * (Wh - Wm) ** 2).sum() / (A * Wm ** 2).sum()))  # noqa: E731
        ku[proj] = {"d2_roundtrip": bool(rt), "torch_dequant_eq_reference": bool(eqd), "our_pack_eq_stored": bool(packed),
                    "ggml_requant_from_master_eq_stored": bool(rep), "requant_s": time.time() - t0,
                    "imatrix_rel_err_u312_ggml_rtn": rel(torch.from_numpy(dq)[None]), "imatrix_rel_err_python_rtn": rel(Wr)}
    res["ku312_sample"] = {"layer": L, "expert": int(e), "slot": j, **ku}
    # (3) neighbour search vs exhaustive on the KU312 sample's master rows (w2 first 256 rows, one super-block each)
    Wm = torch.from_numpy(Q.master_f32(L, e, "w1")[:256, :256])[None]
    A = torch.from_numpy(imp["in"][e][:256])[None, None]
    _, _, sig = I.fit_scales(Wm, A, tab, k=8)
    s8 = sig.repeat_interleave(2, -1)
    ns = {}
    for k in (8, 16, 32):
        i1, d1, e1 = I.search(Wm.reshape(1, 256, 32, 8), s8, tab, k, wt=A.reshape(1, 1, 32, 8))
        i2, d2, e2 = I.search(Wm.reshape(1, 256, 32, 8), s8, tab, k, wt=A.reshape(1, 1, 32, 8), exhaustive=True)
        ns[k] = {"match": float(((i1 == i2) & (d1 == d2)).float().mean()), "err_ratio": float(e1.sum() / e2.sum())}
    res["neighbour_vs_exhaustive"] = ns
    # (4) synthetic GPTQ: held-out output error GPTQ < RTN; codes dequantize to the returned weights; pack round trip
    g = torch.Generator().manual_seed(1207)
    B, Rr, C, T = 2, 64, 512, 4096
    Am = torch.randn(C, C, generator=g) / C ** 0.5 + torch.eye(C)
    sc = torch.linspace(0.3, 3, C)
    Xtr, Xte = (torch.randn(B, T, C, generator=g) @ Am * sc for _ in range(2))
    Wt = torch.randn(B, Rr, C, generator=g) * 0.02
    H, He = Xtr.transpose(1, 2) @ Xtr, Xte.transpose(1, 2) @ Xte
    cr, Wr = I.rtn(Wt.clone(), torch.diagonal(H, dim1=1, dim2=2)[:, None], tab)
    cg, Wg = I.gptq(Wt.clone(), H, tab)
    z = I.h_err(Wt, torch.zeros_like(Wt), He)
    c2 = R_.d2_unpack(np.asarray(I.pack_d2(cg, 0, Rr, C)).reshape(-1), "iq1_m", Rr, C)
    res["synthetic_gptq"] = {"heldout_rel_rtn": (I.h_err(Wr, Wt, He) / z).tolist(), "heldout_rel_gptq": (I.h_err(Wg, Wt, He) / z).tolist(),
                             "codes_eq_weights": bool(torch.equal(I.dequant(cg, tab), Wg)),
                             "pack_roundtrip": bool(np.array_equal(I.dequant(I.from_d2ref(c2), tab)[0].numpy(), Wg[0].numpy()))}
    # (5) GSQ smoke on the same synthetic problem
    nb = S.Neighbours(tab, 16)
    cs, Ws, st = S.learn({k: v[:1] for k, v in cg.items()}, Wt[:1], H[:1], H[:1], nb, steps=100, mm_dtype=torch.float32)
    res["synthetic_gsq"] = {"heldout_rel_gptq": float(I.h_err(Wg[:1], Wt[:1], He[:1]) / z[0]),
                            "heldout_rel_gsq": float(I.h_err(Ws, Wt[:1], He[:1]) / z[0]), "changed": st["changed_frac"],
                            "codes_eq_weights": bool(torch.equal(I.dequant(cs, tab), Ws))}
    # (6) held-out rule
    cal, ho = heldout_rows()
    res["rows"] = {"cal": len(cal), "heldout": ho}
    ok = (all(res["dequant_eq"].values()) and all(v for p in ku.values() for k_, v in p.items() if isinstance(v, bool))
          and ns[32]["err_ratio"] < 1.01 and all(a_ < b_ for a_, b_ in zip(res["synthetic_gptq"]["heldout_rel_gptq"], res["synthetic_gptq"]["heldout_rel_rtn"]))
          and res["synthetic_gptq"]["codes_eq_weights"] and res["synthetic_gptq"]["pack_roundtrip"]
          and res["synthetic_gsq"]["codes_eq_weights"] and len(ho) == 6)
    res["pass"] = bool(ok)
    OUT.mkdir(parents=True, exist_ok=True)
    env.atomic_json(OUT / "selftest.json", res)
    print(json.dumps(res, indent=1, default=float))
    if not ok:
        raise SystemExit("selftest FAILED")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("selftest"); p.add_argument("--layer", type=int, default=17); p.add_argument("--threads", type=int, default=4)
    p.add_argument("--projs", default="w1,w3,w2")
    p = sp.add_parser("hessian"); p.add_argument("--layer", type=int, required=True); p.add_argument("--dry-run", action="store_true")
    p = sp.add_parser("pilot"); p.add_argument("--layer", type=int, required=True); p.add_argument("--batch", type=int, default=8)
    p = sp.add_parser("gsq"); p.add_argument("--layer", type=int, required=True); p.add_argument("--batch", type=int, default=2)
    p.add_argument("--steps", type=int, default=640); p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--kc", type=int, default=16)
    p = sp.add_parser("report"); p.add_argument("what", choices=["pilot", "gsq"]); p.add_argument("--layer", type=int, default=17)
    p = sp.add_parser("full"); p.add_argument("--layers", type=int, nargs="*"); p.add_argument("--batch", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    p = sp.add_parser("unit"); p.add_argument("what", choices=["layer", "dump", "quant"]); p.add_argument("--root", required=True)
    p.add_argument("--layer", type=int, required=True); p.add_argument("--out"); p.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    cpu_only = a.cmd in ("selftest", "report") or DEV != "cuda" or getattr(a, "dry_run", False)
    if cpu_only and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CPU step: run with CUDA_VISIBLE_DEVICES= (empty) so torch cannot open a CUDA context "
                         "(12-07 15:00 incident); GPU steps run only inside ops/zenith/gpuq.sh")
    if a.cmd == "unit" and a.what == "quant":
        return unit_quant(a)
    {"selftest": cmd_selftest, "hessian": cmd_hessian, "pilot": cmd_pilot, "gsq": cmd_gsq, "report": cmd_report,
     "full": cmd_full, "unit": cmd_unit}[a.cmd](a)


if __name__ == "__main__":
    main()
