#!/usr/bin/env python3
"""S2-lite (docs/S5_GATES.md; runbook item 5): fake-quant replay arms U256 / U288 / U312 at matched bytes + FA206 as the
measured anchor. kl32 / top-1 per bucket (DSML slice, multilingual), pick = lowest kl32 meeting the caps, tie -> larger K.

Layer-major, because every panel needs the same quantized experts and the panels are separate corpora (V41_S1):
  unit-quant L   cuda + CPU threads: the union over arms of (expert, level) for layer L, with the S5 writer's quantizer
                 (IQ2: torch port on cuda; IQ1_M, K-quants: ggml C in threads), as ggml blocks in $S2/cache/L<L>/
  unit-layer P L every arm through layer L for panel P (lib/replay), experts dequantized from that cache
  layer L        = unit-quant, unit-layer for each panel, delete the cache. One gpuq job per layer (the lane job).
The anchor is not replayed: FA206's per-token metrics from its own L1 runs ($FA/l1/<panel>/p*/fa) are read on the same
rows. Anything missing there is an error, not a silent skip.

  prep          (CPU) freeze arms, panels, rows and the disk estimate into $S2/config.json
  embed         (lane) teacher embedding streams
  layer L       (lane)
  head          (lane)
  report        (CPU) gates -> $S2/results.json + docs/S2LITE_RESULTS.md
  selftest      (CPU) block decoder == numpy dequant, config round trip
Driver: ops/s5/run_s2lite.sh (queues one lane job at a time; not started by this agent).
"""
from __future__ import annotations

import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "cuda" / "tools" / "d2"))
from ops.lib import env, keepset  # noqa: E402
from ops.s5 import quant as Q  # noqa: E402

W = env.WORK
S2 = Path(os.environ.get("S2_ROOT", W / "s2lite"))
FA_NAME = os.environ.get("S2_FA", "FA206")
FA_L1 = W / "fa" / FA_NAME / "l1"
FA_BUILD = W / "thor" / FA_NAME
GATES = json.load(open(REPO / "ops" / "s5" / "gates.s5.json"))["s2lite"]
PANELS = ("dsml50k", "full_a", "full_b", "old_confirm")
N_LAYERS = 40


def log(m):
    env.log(m, "s2lite")


def cfg():
    return json.load(open(S2 / "config.json"))


def root(panel):
    return S2 / "run" / panel


def corp(panel):
    return W / "corpus" if panel == "old_confirm" else W / "s1" / f"corpus_{panel}"


def teach(panel):
    return W / "s03" if panel == "old_confirm" else W / "s1" / f"s03_{panel}"


def s1_env(panel):
    return "" if panel == "old_confirm" else panel


# ----------------------------------------------------------------------------------------- prep
def cmd_prep(a):
    from ops import corpus_spec as spec
    from ops.lib import replay, rowsets
    S2.mkdir(parents=True, exist_ok=True)
    arms = []
    for name, p in [x.split("=", 1) for x in a.arm]:
        d = json.load(open(p))
        al = d["alloc"]
        keep = {L: v["keep"] for L, v in al.items()}
        by = sum(Q.expert_bytes(lv) for v in al.values() for lv in v["level"].values())
        if not a.allow_over_cap and by > json.load(open(REPO / "ops/s5/gates.s5.json"))["expert_bytes_cap"]:
            raise SystemExit(f"{name}: {by:,} B over the ledger cap")
        arms.append({"name": name, "fq": str(Path(p).resolve()), "fq_sha": d["sha256"], "bytes": by,
                     "keep": keepset.canonical(keep)})
    if a.fa_fq:
        fk, _ = keepset.load(W / "fa" / FA_NAME / "keepset.json")
        arms.append({"name": "fa_fq", "fq": "build:" + str(FA_BUILD), "fq_sha": sha_json(json.load(open(FA_BUILD / "thor.json"))["files"]),
                     "bytes": None, "keep": keepset.canonical(fk), "panels": ["dsml50k"]})
    panels = {}
    for p in a.panels:
        rows, man = rowsets.load_rows(corp(p))
        if p == "old_confirm":
            ids = json.load(open(W / "s10" / "final" / "replay" / "run.json"))["rows"]
            if a.confirm_tokens:
                rr = [rows[r] for r in ids]
                ids = rowsets.subset(rr, a.confirm_tokens, spec.TOKEN_TARGET)
        else:
            ids = [x["row"] for x in rows if x["heldout"]]
        panels[p] = {"rows": sorted(ids), "tokens": sum(rows[r]["length"] for r in ids), "spec_hash": man.get("spec_hash") or man["tokens_sha256"]}
    n_arm = {p: sum(p in x.get("panels", list(panels)) for x in arms) for p in panels}
    disk = sum(v["tokens"] * replay.bytes_per_arm(1) * (n_arm[p] + 1) for p, v in panels.items())
    free = shutil.disk_usage(W).free
    c = {"arms": [{k: v for k, v in x.items() if k != "keep"} for x in arms], "panels": panels, "streams_bytes": disk,
         "gates_sha256": hashlib.sha256(open(REPO / "ops/s5/gates.s5.json", "rb").read()).hexdigest(),
         "fa": FA_NAME, "ts": env.now(), "workers": a.workers}
    for x in arms:
        (S2 / "arms").mkdir(parents=True, exist_ok=True)
        keepset.save(S2 / "arms" / f"{x['name']}.keep.json", x["keep"])
    env.atomic_json(S2 / "config.json", c)
    print(f"arms {[(x['name'], x['bytes']) for x in arms]}; panels { {p: (len(v['rows']), v['tokens']) for p, v in panels.items()} }")
    print(f"stream disk {disk / 2**30:.1f} GiB (free {free / 2**30:.1f}); per-layer quant cache ~5-9 GiB on top; "
          f"{'OK above the 60 GiB floor' if free - disk > 69 * 2**30 else 'NOT ENOUGH above the 60 GiB floor: park A192 first (runbook disk rule) or lower --confirm-tokens'}")
    missing = [p for p in panels if not (FA_L1 / p / "DONE").exists()]
    print(f"F-A L1 anchor: {'complete' if not missing else f'NOT READY: {missing}'}")


def sha_json(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------------------- quant unit
def arm_levels(x, L):
    """{teacher id: level} of arm x at layer L; build arms use the sentinel BUILD"""
    if x["fq"].startswith("build:"):
        return {int(e): "BUILD" for e in json.load(open(S2 / "arms" / f"{x['name']}.keep.json"))["keep"][str(L)]}
    return {int(e): lv for e, lv in json.load(open(x["fq"]))["alloc"][str(L)]["level"].items()}


def union(L):
    u = set()
    for x in cfg()["arms"]:
        u |= {(e, lv) for e, lv in arm_levels(x, L).items()}
    return sorted((e, lv) for e, lv in u if lv not in ("MXFP4", "BUILD"))


def cache_file(L, e, lv):
    return S2 / "cache" / f"L{L}" / f"{e:03d}_{lv.replace('|', '_').replace('(', '').replace(')', '')}.npz"


def quant_blocks(L, e, lv, imp, levels, backend):
    """{part key: ggml-block bytes [rows, row_bytes]}; the SAME bytes the writer emits (--emit ggml)"""
    from ops.s5 import quant_torch as QT
    out = {}
    for proj, part, qt, rows, cols, rsl, csl in Q.parts(lv):
        key = proj + ("." + part if part else "")
        if qt in Q.D2_SB and Q.D2_FMT[qt] != "iq1_m" and backend != "numpy":
            W_ = Q.master_f32(L, e, proj)[rsl, csl]
            A = (imp["mid"][e] if proj == "w2" else imp["in"][e])[csl]
            f = Q.D2_FMT[qt]
            c = QT.quantize_iq2_t(W_, f, levels[f], Q.NSIG[f], A, backend)
            out[key] = Q.R.to_ggml_blocks(c).reshape(rows, -1)
        else:
            out[key] = Q.quant_part(L, e, proj, part, qt, rsl, csl, imp, levels, d2=False)[0]
    return out


def unit_quant(L, backend="cuda", workers=12):
    from concurrent.futures import ThreadPoolExecutor
    levels, imp = Q.R.chosen_levels(), Q.importance(L)
    d = S2 / "cache" / f"L{L}"; d.mkdir(parents=True, exist_ok=True)
    todo = [(e, lv) for e, lv in union(L) if not cache_file(L, e, lv).exists()]
    t0 = time.time()

    def one(e, lv):
        b = quant_blocks(L, e, lv, imp, levels, backend)
        tmp = cache_file(L, e, lv).with_suffix(".tmp.npz")
        np.savez(tmp, **b); os.replace(tmp, cache_file(L, e, lv))
    gpu = [(e, lv) for e, lv in todo if any(q in Q.D2_SB and Q.D2_FMT[q] != "iq1_m" for _, _, q, *_ in Q.parts(lv))]
    cpu = [x for x in todo if x not in set(gpu)]
    with ThreadPoolExecutor(workers) as ex:
        fs = [ex.submit(one, *x) for x in cpu]             # ggml C releases the GIL
        for x in gpu:
            one(*x)
        for f in fs:
            f.result()
    log(f"L{L}: quantized {len(todo)} (expert, level) pairs ({len(gpu)} with IQ2) in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------------------- decode on device
def decode_blocks_t(b, qt, levels, device):
    """ggml IQ blocks U8 [N, row_bytes] (torch tensor) -> fp32 [N, K]; bit ops on the device"""
    import torch
    f = Q.D2_FMT[qt]
    gr = Q.R.load_grids()
    sbB = Q.D2_SB[qt]
    N = b.shape[0]; nsb = b.shape[1] // sbB
    b = b.reshape(N, nsb, sbB)
    rng = lambda n: torch.arange(n, device=device)
    i = b.to(torch.int64)
    u16 = lambda lo, hi: lo | (hi << 8)
    if f == "iq1_m":
        qs, qh, sc8 = i[..., :32], i[..., 32:48], i[..., 48:56]
        sc = u16(sc8[..., 0::2], sc8[..., 1::2])                                          # [N,nsb,4]
        hi = torch.stack([qh & 7, (qh >> 4) & 7], -1).reshape(N, nsb, 32)
        dn = torch.stack([(qh >> 3) & 1, (qh >> 7) & 1], -1).reshape(N, nsb, 32)
        g = (qs | (hi << 8)).reshape(N, -1)
        ls = torch.stack([(sc >> (3 * k)) & 7 for k in range(4)], -1).reshape(N, -1).float()
        du = (sc[..., 0] >> 12) | ((sc[..., 1] >> 8) & 0xF0) | ((sc[..., 2] >> 4) & 0xF00) | (sc[..., 3] & 0xF000)
        T = torch.from_numpy(gr["iq1s_tern"].astype(np.float32)).to(device)
        sig = half(du).repeat_interleave(16, 1) * (2 * ls + 1)
        dl = torch.where(dn.reshape(N, -1) > 0, -0.125, 0.125)
        return ((T[g] + dl[..., None]) * sig.repeat_interleave(2, 1)[..., None]).reshape(N, -1)
    d = half(u16(i[..., 0], i[..., 1]))
    if f == "iq2_xxs":
        w = i[..., 2:66].reshape(N, nsb, 8, 8)
        a0 = (w[..., 0:4] << (8 * rng(4))).sum(-1)
        a1 = (w[..., 4:8] << (8 * rng(4))).sum(-1)
        g = (a0[..., None] >> (8 * rng(4))) & 255
        s7 = (a1[..., None] >> (7 * rng(4))) & 127
        ls = (a1 >> 28) & 15
        g, s7, ls, gs, key = g.reshape(N, -1), s7.reshape(N, -1), ls.reshape(N, -1).float(), 32, "iq2xxs_lv"
    else:
        q = u16(i[..., 2:66:2], i[..., 3:66:2])
        sc = i[..., 66:74]
        g, s7 = (q & 511).reshape(N, -1), (q >> 9).reshape(N, -1)
        ls = torch.stack([sc & 15, sc >> 4], -1).reshape(N, -1).float()
        gs, key = 16, "iq2xs_lv"
    T = torch.from_numpy(np.asarray(levels[f], np.float32)[gr[key].astype(np.int64)]).to(device)
    bits = (s7[..., None] >> rng(7)) & 1
    sgn = 1.0 - 2.0 * torch.cat([bits, bits.sum(-1, keepdim=True) & 1], -1).float()
    sig = d.repeat_interleave(Q.QK // gs, 1) * (0.5 + ls) * 0.25
    return (T[g] * sgn * sig.repeat_interleave(gs // 8, 1)[..., None]).reshape(N, -1)


def half(u):
    import torch
    return torch.from_numpy(u.cpu().numpy().astype(np.uint16).view(np.float16).astype(np.float32)).to(u.device)


def fq_experts(args, x, L, device="cuda"):
    """{teacher id: FQExpert} of an fq arm at layer L, bf16 weights like thor arms"""
    import torch
    from ops.lib import ggml_quants as G, replay, thor_format as TF
    levels = Q.R.chosen_levels()
    out = {}
    if x["fq"].startswith("build:"):
        b = TF.Build(Path(x["fq"][6:])); rd = b.reader(TF.layer_file(L))
        kl = json.load(open(S2 / "arms" / f"{x['name']}.keep.json"))["keep"][str(L)]
        for j, e in enumerate(kl):
            ws = []
            for proj in TF.PROJ:
                n = TF.expert_name(L, proj, "qweight")
                o, i = Q.SHAPE[proj]
                ws.append(torch.from_numpy(G.dequant(b.m["tensors"][n]["qtype"], np.asarray(rd.get(n)[j])).reshape(o, i)).to(device, torch.bfloat16))
            out[int(e)] = replay.FQExpert(ws[0], ws[1], ws[2], args.swiglu_limit)      # PROJ = (w1, w2, w3) = FQExpert order
        return out
    for e, lv in arm_levels(x, L).items():
        ws = {}
        z = None if lv == "MXFP4" else np.load(cache_file(L, e, lv))
        for proj in Q.PROJ:
            o, i = Q.SHAPE[proj]
            if lv == "MXFP4":
                ws[proj] = torch.from_numpy(Q.master_f32(L, e, proj)).to(device, torch.bfloat16)
                continue
            Wt = torch.empty((o, i), dtype=torch.float32, device=device)
            for pr, part, qt, rows, cols, rsl, csl in Q.parts(lv):
                if pr != proj:
                    continue
                blk = z[proj + ("." + part if part else "")]
                if qt in Q.KQ_BB:
                    Wt[rsl, csl] = torch.from_numpy(G.dequant(qt, blk).reshape(rows, cols)).to(device)
                else:
                    Wt[rsl, csl] = decode_blocks_t(torch.from_numpy(np.ascontiguousarray(blk)).to(device), qt, levels, device)
            ws[proj] = Wt.to(torch.bfloat16)
        out[e] = replay.FQExpert(ws["w1"], ws["w2"], ws["w3"], args.swiglu_limit)
    return out


def install():
    from ops.lib import replay
    ref = replay.arm_layer_for

    def patched(M, args, run, arm, L, observer=None):
        if not arm.get("fq"):
            return ref(M, args, run, arm, L, observer)
        return replay.ArmLayer(args.n_routed_experts, arm["keep"][str(L)], 1.0, fq_experts(args, arm, L), observer)
    replay.arm_layer_for = patched


def prepare(panel):
    from ops.lib import replay
    c = cfg(); pc = c["panels"][panel]
    arms = []
    for x in c["arms"]:
        if panel in x.get("panels", list(c["panels"])):
            arms.append({"name": x["name"], "fq": x["fq"], "fq_sha": x["fq_sha"],
                         "keep": json.load(open(S2 / "arms" / f"{x['name']}.keep.json"))["keep"]})
    return replay.prepare(root(panel), pc["rows"], arms, pc["spec_hash"])


def unit(a):
    from ops.lib import replay
    if a.what == "quant":
        return unit_quant(a.layer, a.backend, a.workers)
    install()
    run = prepare(a.panel)
    if a.what == "embed":
        replay.unit_embed(run, "tilelang")
    elif a.what == "layer":
        replay.unit_layer(run, a.layer, "tilelang", 8192, None)
    else:
        replay.unit_head(run, None)


def sub(argv, panel=None):
    e = dict(os.environ, V41_SRC=str(W / "fa" / "src_mirror"))
    e["V41_S1"] = s1_env(panel) if panel else ""
    rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *argv], env=e).returncode
    if rc:
        raise SystemExit(f"unit {argv} failed rc={rc} (resumable: rerun the same lane job)")


def cmd_layer(a):
    L = a.layer
    c = cfg()
    if (S2 / "done" / f"L{L}").exists():
        return
    if shutil.disk_usage(W).free < 65 * 2**30:              # 60 GiB floor + this layer's quant cache
        raise SystemExit(f"NVMe free {shutil.disk_usage(W).free / 2**30:.1f} GiB < 65 GiB; free disk and rerun")
    sub(["unit", "quant", "--layer", str(L), "--workers", str(c["workers"])])
    for p in c["panels"]:
        sub(["unit", "layer", "--layer", str(L), "--panel", p], p)
    shutil.rmtree(S2 / "cache" / f"L{L}", ignore_errors=True)
    if L == 0:                                              # the embed streams are only read by layer 0
        for p in c["panels"]:
            for f in ("h.npy", "pre_mix.npy"):
                (root(p) / "_embed" / f).unlink(missing_ok=True)
    (S2 / "done").mkdir(exist_ok=True); (S2 / "done" / f"L{L}").write_text(env.now())
    log(f"L{L} done")


def cmd_embed(a):
    for p in cfg()["panels"]:
        sub(["unit", "embed", "--panel", p], p)


def cmd_head(a):
    for p in cfg()["panels"]:
        sub(["unit", "head", "--panel", p], p)
    log("heads done")


# ----------------------------------------------------------------------------------------- report
def load_panel(panel, idx):
    from ops.lib import metrics
    c = cfg(); pc = c["panels"][panel]
    C, T = metrics.corpus(corp(panel)), metrics.teacher(teach(panel))
    rows = pc["rows"]
    arms = {x["name"]: metrics.load_arm(root(panel), x["name"], rows, C, T) for x in c["arms"] if panel in x.get("panels", list(c["panels"]))}
    dirs, a192_dirs = {}, {}
    for pp in sorted(q for q in (FA_L1 / panel).glob("p[0-9]*") if q.is_dir()):
        for r in json.load(open(pp / "run.json"))["rows"]:
            dirs[r] = pp
    miss = [r for r in rows if r not in dirs]
    if miss:
        raise SystemExit(f"{panel}: rows {miss} not in the F-A L1 runs: the anchor cannot be paired")
    from ops.fa import fa as FA
    anchor = FA.cat([metrics.load_arm(dirs[r], "fa", [r], C, T) for r in rows])
    out = {"fa": anchor, **arms}
    pre = "" if panel == "old_confirm" else "s1_"
    for n, x in out.items():
        x = dict(x)
        x["bucket"] = np.array(["dsml50k" if panel == "dsml50k" else pre + str(b) for b in x["bucket"]], dtype=object)
        fl = np.load(corp(panel) / "flags.npy", mmap_mode="r") if panel != "old_confirm" else None
        if fl is not None:
            off = np.array([C["rows"][int(r)]["offset"] for r in x["row"]])
            x["dsml"] = (np.asarray(fl[off + x["pos"] + 1]) & 2) > 0
        else:
            x["dsml"] = np.zeros(x["row"].size, bool)
        x["row"] = x["row"] + idx * 1_000_000
        out[n] = x
    return out


def cmd_report(a):
    from ops.fa import fa as FA
    from ops.lib import stats
    c = cfg()
    P = [load_panel(p, i) for i, p in enumerate(c["panels"])]
    names = [x["name"] for x in c["arms"] if x.get("panels") is None]
    full = {n: FA.cat([q[n] for q in P]) for n in ["fa"] + names}
    for n in names:
        if not (np.array_equal(full[n]["row"], full["fa"]["row"]) and np.array_equal(full[n]["pos"], full["fa"]["pos"])):
            raise SystemExit(f"{n}: not scored on the anchor's tokens")
    fa = full["fa"]
    masks = {b: fa["bucket"] == b for b in sorted(set(fa["bucket"].tolist()))}
    masks["dsml_block_tokens"] = fa["dsml"]
    masks["multilingual_pooled"] = np.isin(fa["bucket"], ["multilingual", "s1_multilingual"])
    allm = np.ones(fa["row"].size, bool)
    D = 2000

    def block(m, n):
        x, y = full[n], fa
        return {"tokens": int(m.sum()), "rows": int(np.unique(y["row"][m]).size), "kl32": stats.cluster_bootstrap_mean(x["kl32"][m], x["row"][m], n_draws=D),
                "top1": float(x["agree"][m].mean()), "d_vs_fa": stats.paired_diff(x["kl32"][m], y["kl32"][m], y["row"][m], n_draws=D)}
    R = {n: {"overall": block(allm, n), "buckets": {b: block(m, n) for b, m in masks.items() if m.any()}} for n in ["fa"] + names}
    thr = float(GATES["multilingual_max"]) if "multilingual_max" in GATES else 1.0
    caps = {}
    for n in names:
        fails = []
        for b, v in R[n]["buckets"].items():
            if v["rows"] < 4:
                continue
            if v["d_vs_fa"]["lo"] > 0:
                fails.append(f"{b}: d_kl32 vs FA {v['d_vs_fa']['mean']:+.4f} [{v['d_vs_fa']['lo']:+.4f}, {v['d_vs_fa']['hi']:+.4f}]")
        ml = R[n]["buckets"].get("multilingual_pooled")
        if ml and ml["kl32"]["mean"] > thr:
            fails.append(f"multilingual_pooled kl32 {ml['kl32']['mean']:.3f} > {thr}")
        caps[n] = fails
    val = {}
    if any(x["name"] == "fa_fq" for x in c["arms"]):
        i = list(c["panels"]).index("dsml50k")
        q, y = P[i]["fa_fq"], P[i]["fa"]
        dd = float((q["kl32"] - y["kl32"]).mean())
        val = {"fa_fq_minus_fa_mean_kl32": dd, "abs_le_0.005": abs(dd) <= 0.005, "tokens": int(q["kl32"].size)}
    eligible = [n for n in names if not caps[n] and n.startswith("U") and not n.endswith("x")]
    valid = bool(val.get("abs_le_0.005", False))
    pick, tie = None, []
    if eligible and valid:
        best = min(eligible, key=lambda n: R[n]["overall"]["kl32"]["mean"])
        tie = [n for n in eligible if n != best and (lambda d: d["lo"] <= 0 <= d["hi"])(
            stats.paired_diff(full[n]["kl32"], full[best]["kl32"], fa["row"], n_draws=D))]
        pick = max([best] + tie, key=lambda n: int(n[1:]))
    res = {"ts": env.now(), "pick": pick, "ties": tie, "caps_failed": caps, "harness_validity": val or "fa_fq not run", "arms": R,
           "note": "no pick unless the harness validity check ran and passed"}
    env.atomic_json(S2 / "results.json", res)
    L = ["# S2-lite results", "", f"{res['ts']}. Gates: docs/S5_GATES.md (pre-registered). Pick: **{pick}** (ties {tie}); caps failed {caps}; validity {val or 'NOT RUN'}.", "",
         "| slice | tokens | rows | " + " | ".join(f"{n} kl32 / top1 / d vs FA [CI]" for n in ["fa"] + names) + " |", "|---|---:|---:|" + "---|" * (len(names) + 1)]
    for b in ["overall"] + list(masks):
        cells, v0 = [], None
        for n in ["fa"] + names:
            v = R[n]["overall"] if b == "overall" else R[n]["buckets"].get(b)
            if v is None:
                cells.append("-"); continue
            v0 = v
            d = v["d_vs_fa"]
            cells.append(f"{v['kl32']['mean']:.4f} / {v['top1']:.4f}" + ("" if n == "fa" else f" / {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"))
        if v0:
            L.append(f"| {b} | {v0['tokens']} | {v0['rows']} | " + " | ".join(cells) + " |")
    L += ["", "Rows in session (panel, row) order, mean kl32:", "", "| panel row | tokens | " + " | ".join(["fa"] + names) + " |", "|---|---:|" + "---:|" * (len(names) + 1)]
    for r in dict.fromkeys(fa["row"].tolist()):
        m = fa["row"] == r
        L.append(f"| {list(c['panels'])[r // 1_000_000]}:{r % 1_000_000} | {int(m.sum())} | " + " | ".join(f"{full[n]['kl32'][m].mean():.4f}" for n in ["fa"] + names) + " |")
    (REPO / "docs" / "S2LITE_RESULTS.md").write_text("\n".join(L) + "\n")
    print(f"pick {pick}; caps {caps}; validity {val}")


def cmd_selftest(a):
    import torch
    lv = Q.R.chosen_levels(); imp = Q.importance(20); ok = True
    for lvn in ("IQ2_XXS", "IQ2_XS", "IQ1_M"):
        for proj, part, qt, rows, cols, rsl, csl in Q.parts(lvn)[:1]:
            W_ = Q.master_f32(20, 7, proj)[:256]
            A = imp["in"][7]
            if lvn == "IQ1_M":
                bl = Q.gg().blocks("IQ1_M", W_, A)
            else:
                f = Q.D2_FMT[qt]
                bl = Q.R.to_ggml_blocks(Q.R.quantize_iq2(W_, f, lv[f], Q.R.load_grids(), nsig=1, imat=A)).reshape(256, -1)
            ref = Q.R.dequant_codes(Q.R.from_ggml_blocks(bl.reshape(-1), Q.D2_FMT[qt], 256, cols), lv[Q.D2_FMT[qt]], Q.R.load_grids())
            got = decode_blocks_t(torch.from_numpy(bl), qt, lv, "cpu").numpy()
            e = np.array_equal(got.astype(np.float64), ref)
            ok &= e
            print(f"{lvn}: block decoder == numpy dequant: {e}")
    # the bytes the WRITER stores (D2) dequantize to the same weights as the S2 cache bytes (ggml blocks)
    for qt in ("D2_IQ2_XXS", "D2_IQ2_XS", "D2_IQ1_M"):
        rsl = slice(0, 256)
        d2, _ = Q.quant_part(20, 7, "w1", "", qt, rsl, slice(None), imp, lv, d2=True)
        bl, _ = Q.quant_part(20, 7, "w1", "", qt, rsl, slice(None), imp, lv, d2=False)
        a_ = Q.dequant_part(d2, qt, 256, 5120, lv)
        b_ = decode_blocks_t(torch.from_numpy(np.ascontiguousarray(bl)), qt, lv, "cpu").numpy()
        e = np.array_equal(a_, b_); ok &= e
        print(f"{qt}: writer D2 bytes dequant == S2 cache dequant: {e}")
    print("selftest:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep"); p.add_argument("--arm", action="append", required=True, help="NAME=alloc.json")
    p.add_argument("--panels", nargs="+", default=list(PANELS)); p.add_argument("--confirm-tokens", type=int, default=120000)
    p.add_argument("--no-fa-fq", dest="fa_fq", action="store_false"); p.add_argument("--allow-over-cap", action="store_true")
    p.add_argument("--workers", type=int, default=12)
    p = sp.add_parser("unit"); p.add_argument("what", choices=("quant", "embed", "layer", "head")); p.add_argument("--layer", type=int, default=0)
    p.add_argument("--panel"); p.add_argument("--backend", default="cuda"); p.add_argument("--workers", type=int, default=12)
    for c in ("embed", "head", "report", "selftest"):
        sp.add_parser(c)
    p = sp.add_parser("layer"); p.add_argument("layer", type=int)
    a = ap.parse_args()
    {"prep": cmd_prep, "unit": unit, "embed": cmd_embed, "layer": cmd_layer, "head": cmd_head, "report": cmd_report, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
