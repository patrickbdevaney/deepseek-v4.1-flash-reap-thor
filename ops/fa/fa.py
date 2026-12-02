#!/usr/bin/env python3
"""F-A: the first gated build of DeepSeek-V4.1-Flash-1017 for Thor (docs/SPRINT_SCHEDULE.md milestone 1,
docs/FA_RESULTS.md). Uniform K routed experts per layer (> A192's 192), every expert Q2_K except where the
per-layer error buys a Q3_K upgrade inside A192's byte cap, on the existing CUDA engine and k_kqm kernels.

Config: ops/fa/fa_config.json (name, k, cap waiver, GPTQ tokens, panels). Outputs: $V41_WORK/fa/<name>/ (keep-set,
alloc, byte table, replay runs, results) and the build $V41_WORK/thor/<name>/ (thor-v1).

CPU (run under systemd-run --user --scope -p MemoryMax=6G nice -n 19):
  mirror     $V41_WORK/fa/src_mirror: symlinks to the teacher dir, except shards 47/48 (the Engram tables, deleted
             from the Seagate 2026-11-24, ENGRAM_RECOVERY.md), which become small safetensors holding only the four
             non-table Engram tensors of layers 1/14, copied from A192's layer files (bit-exact s07 copies of the
             source). Every replay here runs with V41_SRC=<mirror>; the tables are never read (rows come from the
             corpus Engram row files).
  select     worst-bucket keep-set: per layer, REAP-sum shares of every bucket of the old s03 bank (9 buckets) and
             the merged S1 bank (toolcall / multilingual / longsession / knowledge / general), over non-guard
             experts. Guards (drift protect lists + Super-Expert candidates over max(old, S1) fmax) always kept.
             Floors: every bucket retains at least A192's share. Greedy fill (floors first, then the worst bucket),
             then pair swaps that raise the worst bucket's retention without breaking a floor.
  alloc      per-layer imatrix-weighted RTN error of Q2_K/Q3_K (w1|w3, w2) on sampled experts, greedy upgrades
             (s07 allocate) under A192's experts+router bytes; byte table (bytes.json) with the requested-spec rows.
  bytes      print the byte table.
GPU lane (ops/zenith/gpuq.sh, exclusive):
  build      cut every layer whose alloc equals POOL384's types from the pool (Seagate reads, bytes verbatim), hard-
             link globals/vision/mtp from A192 (identical sha256), then the s07 two-phase GPTQ replay (calib split
             of the old corpus) through all 40 layers: cut layers just advance the stream, the rest are GPTQ-rounded
             from the MXFP4 source exactly as s07 thor does (gain 1.0). Then finish (manifest, sha256, a-w).
  l1 PANEL   paired replay (lib/replay, s10 machinery) of A192 and F-A: dsml50k / full_a / full_b (S1 held-out rows,
             V41_S1=<tag>), old_confirm (the 26 s10 confirm rows; A192 = the cached s10 thorA metrics).
CPU:
  report     G3 + L1 gate evaluation -> $V41_WORK/fa/<name>/results.json and the results section of docs/FA_RESULTS.md.
"""
from __future__ import annotations

import argparse
import hashlib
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

STAGE = "fa"
W = env.WORK
FA_ROOT = W / "fa"
CFGP = Path(os.environ.get("FA_CONFIG", REPO / "ops" / "fa" / "fa_config.json"))   # FA_CONFIG: smoke tests only
TEACHER = Path.home() / "models" / "DeepSeek-V4.1-Flash-1017"
MIRROR = FA_ROOT / "src_mirror"
A192 = W / "thor" / "A192"
POOL = W / "thor" / "POOL384"
N_LAYERS, E, DIM, INTER = 40, 384, 5120, 2304
QB = {"Q2_K": 84, "Q3_K": 110, "Q4_K": 144}
ROUTER_ROW = DIM * 2 + 4 + 4                    # gate.weight bf16 row + gate.bias f32 + gate.bias_vl f32
GLOBAL_FILES = ("globals.safetensors", "vision.safetensors", "mtp-0.safetensors", "mtp-1.safetensors", "mtp-2.safetensors")
ENGRAM_SMALL = ("engram.q_weight", "engram.k_weight", "engram.wkv.weight", "engram.wkv.scale")
GIB = 1 << 30
GPTQ_MIN_TOKENS = 49152


def cfg() -> dict:
    return json.load(open(CFGP))


def P(c: dict | None = None) -> dict:
    c = c or cfg()
    d = FA_ROOT / c["name"]
    return {"dir": d, "keep": d / "keepset.json", "select": d / "select.json", "alloc": d / "alloc.json",
            "errs": d / "alloc_errs.json", "bytes": d / "bytes.json", "build": W / "thor" / c["name"],
            "qreplay": d / "quant_replay", "l1": d / "l1", "results": d / "results.json"}


def shard_name(i: int) -> str:
    return f"model-{i:05d}-of-00048.safetensors"


def log(msg: str) -> None:
    env.log(msg, STAGE)


# ----------------------------------------------------------------------------- bytes
def part_bytes(t: str, part: str, n: int) -> int:
    if t == "MXFP4_SRC":
        per = 2 * INTER * DIM * 17 // 32 if part == "w13" else DIM * INTER * 17 // 32
    else:
        per = 2 * INTER * (DIM // 256) * QB[t] if part == "w13" else DIM * (INTER // 256) * QB[t]
    return n * per


def a192_ref() -> dict:
    m = json.load(open(A192 / "thor.json"))
    t = m["tensors"]
    router = sum(int(np.prod(v["stored_shape"])) * np.dtype(st_io.DT[v["dtype"]]).itemsize for n, v in t.items()
                 if n.startswith("layers.") and (n.endswith("ffn.gate.weight") or n.endswith("ffn.gate.bias")
                                                 or n.endswith("ffn.gate.bias_vl")))
    files = sum(int(f["bytes"]) for f in m["files"].values())
    return {"expert_bytes": int(m["expert_bytes"]), "router_bytes": int(router), "files_bytes": int(files),
            "cap": int(m["expert_bytes"]) + int(router), "alloc": m["alloc"], "n": m["n_routed_experts"]}


def byte_table(alloc: dict, n: int) -> dict:
    ref = a192_ref()
    rows = []
    for L in range(N_LAYERS):
        a = alloc[str(L)]
        eb = part_bytes(a["w13"], "w13", n) + part_bytes(a["w2"], "w2", n)
        rows.append({"layer": L, "n": n, "w13": a["w13"], "w2": a["w2"], "expert_bytes": eb, "router_bytes": n * ROUTER_ROW,
                     "a192_types": f"{ref['alloc'][str(L)]['w13']}/{ref['alloc'][str(L)]['w2']}",
                     "a192_expert_bytes": part_bytes(ref['alloc'][str(L)]['w13'], 'w13', 192) + part_bytes(ref['alloc'][str(L)]['w2'], 'w2', 192)})
    ex = sum(r["expert_bytes"] for r in rows)
    ro = sum(r["router_bytes"] for r in rows)
    tot = ref["files_bytes"] - ref["expert_bytes"] - ref["router_bytes"] + ex + ro

    def scen(name, per_layer):
        b = per_layer * N_LAYERS
        return {"scenario": name, "experts_plus_router": b, "vs_cap": b - ref["cap"], "fits": b <= ref["cap"]}

    q2 = lambda k: part_bytes("Q2_K", "w13", k) + part_bytes("Q2_K", "w2", k) + k * ROUTER_ROW
    mx = lambda k: part_bytes("MXFP4_SRC", "w13", k) + part_bytes("MXFP4_SRC", "w2", k) + k * ROUTER_ROW
    scen_rows = [scen("requested: K208 = 2 MXFP4_SRC + 206 Q2_K / layer", mx(2) + q2(206)),
                 scen("K208 all Q2_K", q2(208)), scen("K207 all Q2_K", q2(207)), scen("K206 all Q2_K", q2(206)),
                 scen("K205 = 2 MXFP4_SRC + 203 Q2_K", mx(2) + q2(203))]
    return {"layers": rows, "expert_bytes": ex, "router_bytes": ro, "experts_plus_router": ex + ro,
            "cap_a192_experts_plus_router": ref["cap"], "slack_bytes": ref["cap"] - (ex + ro),
            "predicted_files_bytes": tot, "a192_files_bytes": ref["files_bytes"],
            "predicted_total_gib": tot / GIB, "a192_total_gib": ref["files_bytes"] / GIB,
            "avg_expert_bpw": ex * 8 / (n * 3 * DIM * INTER * N_LAYERS), "scenarios": scen_rows,
            "note": "dense/globals/MTP/vision bytes are A192's (identical tensors); router rows scale with K; "
                    "st_io 256-byte padding may move the file total by < 1 MB"}


def print_bytes(bt: dict) -> None:
    print("| layer | K | w13 | w2 | expert bytes | A192 types | A192 expert bytes |")
    print("|---:|---:|---|---|---:|---|---:|")
    for r in bt["layers"]:
        print(f"| {r['layer']} | {r['n']} | {r['w13']} | {r['w2']} | {r['expert_bytes']:,} | {r['a192_types']} | {r['a192_expert_bytes']:,} |")
    print(f"\nexperts {bt['expert_bytes']:,} + router {bt['router_bytes']:,} = {bt['experts_plus_router']:,} B "
          f"vs A192 cap {bt['cap_a192_experts_plus_router']:,} B (slack {bt['slack_bytes']:,} B)")
    print(f"predicted build {bt['predicted_files_bytes']:,} B = {bt['predicted_total_gib']:.3f} GiB vs A192 "
          f"{bt['a192_files_bytes']:,} B = {bt['a192_total_gib']:.3f} GiB; avg expert bpw {bt['avg_expert_bpw']:.4f}")
    print("\n| scenario | experts+router bytes | vs A192 cap | fits |\n|---|---:|---:|---|")
    for s in bt["scenarios"]:
        print(f"| {s['scenario']} | {s['experts_plus_router']:,} | {s['vs_cap']:+,} | {'yes' if s['fits'] else 'NO'} |")


# ----------------------------------------------------------------------------- mirror
def cmd_mirror(a) -> None:
    MIRROR.mkdir(parents=True, exist_ok=True)
    for e in TEACHER.iterdir():
        if e.name in (shard_name(47), shard_name(48)) or e.name.startswith("."):
            continue
        d = MIRROR / e.name
        if not d.exists() and not d.is_symlink():
            os.symlink(e.resolve() if e.is_symlink() else e, d)
    m = json.load(open(A192 / "thor.json"))
    for i, L in ((47, 1), (48, 14)):
        dst = MIRROR / shard_name(i)
        if dst.exists():
            continue
        rd = st_io.Reader(A192 / TF.layer_file(L))
        items = []
        for s in ENGRAM_SMALL:
            n = f"layers.{L}.{s}"
            if m["tensors"][n]["file"] != TF.layer_file(L):
                raise SystemExit(f"{n} not in A192 {TF.layer_file(L)}")
            items.append((n, rd.dtype(n), np.asarray(rd.get(n))))
        st_io.write(dst, items, metadata={"fa_mirror": f"non-table Engram tensors of layer {L} copied from "
                                                       f"{A192}/{TF.layer_file(L)} (bit-exact s07 copy of {shard_name(i)})"})
        log(f"mirror: wrote {dst.name} ({dst.stat().st_size} B, {[x[0] for x in items]})")
    log(f"mirror ready: {MIRROR}")


# ----------------------------------------------------------------------------- select
def s1_passes(c: dict) -> list[str]:
    mj = W / "s1" / "bank" / "merged.json"
    return json.load(open(mj))["passes"] if mj.exists() else []


def solve_layer(S: np.ndarray, guard: np.ndarray, K: int, ref_keep: np.ndarray, max_swaps: int = 4000) -> tuple[np.ndarray, dict]:
    """S [B, E] non-guard shares (rows sum to 1 over non-guard experts, guards 0). -> keep bool [E], info."""
    B, En = S.shape
    keep = np.zeros(En, bool)
    keep[guard] = True
    if keep.sum() > K:
        raise SystemExit(f"{int(keep.sum())} guarded experts > K={K}")
    refm = np.zeros(En, bool)
    refm[ref_keep] = True
    floor = S[:, refm].sum(1)
    R = S[:, keep].sum(1)
    while keep.sum() < K:
        d = R - floor
        b = int(np.argmin(d)) if (d < -1e-12).any() else int(np.argmin(R))
        sc = np.where(keep, -np.inf, S[b])
        e = int(np.argmax(sc))
        keep[e] = True
        R = R + S[:, e]
    swaps = 0
    for _ in range(max_swaps):
        feas_now = bool((R >= floor - 1e-12).all())
        cur = (feas_now, R.min(), R.sum())
        b = int(np.argmin(R - floor)) if not feas_now else int(np.argmin(R))
        cin = np.flatnonzero(~keep)
        cin = cin[np.argsort(-S[b, cin], kind="stable")[:48]]
        cout = np.flatnonzero(keep)
        cout = cout[~np.isin(cout, guard)]
        Rn = R[:, None, None] + S[:, cin][:, :, None] - S[:, cout][:, None, :]
        feas = (Rn >= floor[:, None, None] - 1e-12).all(0)
        mn = Rn.min(0) if feas_now else (Rn - floor[:, None, None]).min(0)
        score = np.where(feas | (not feas_now), mn + 1e-6 * Rn.sum(0), -np.inf)
        k = np.unravel_index(int(np.argmax(score)), score.shape)
        base = (cur[1] if feas_now else (R - floor).min()) + 1e-6 * cur[2]
        if not np.isfinite(score[k]) or score[k] <= base + 1e-12:
            break
        i, o = int(cin[k[0]]), int(cout[k[1]])
        keep[i], keep[o] = True, False
        R = R + S[:, i] - S[:, o]
        swaps += 1
    return keep, {"retention": R.tolist(), "floor": floor.tolist(), "swaps": swaps,
                  "floors_met": bool((R >= floor - 1e-12).all()), "worst": float(R.min()), "worst_bucket": int(np.argmin(R))}


def cmd_select(a) -> None:
    from ops.lib import drift
    c = cfg()
    p = P(c)
    K = int(c["k"])
    if K < 192:
        raise SystemExit("K must be >= A192's 192 in every layer")
    passes = s1_passes(c) if c["use_s1_bank"] else []
    need = list(c["wait_for_s1"]) if c["use_s1_bank"] else []
    missing = [x for x in need if x not in passes]
    if missing and not a.dry_run:
        raise SystemExit(f"S1 bank lacks passes {missing} (merged: {passes}); wait, or set use_s1_bank false / wait_for_s1 []")
    use_s1 = bool(passes) and c["use_s1_bank"]
    kA, fA = keepset.load(W / "s04" / "keepset.json")
    protect = json.load(open(W / "s04" / "position_protect.json"))["protect"]
    names, Ps, fm = None, [], []
    for L in range(N_LAYERS):
        z = np.load(W / "s03" / "bank" / f"L{L}.npz")
        nm = [f"old:{b}" for b in z["buckets"]]
        Pl = [z["sum"].astype(np.float64)]
        f = z["fmax"].astype(np.float64)
        if use_s1:
            y = np.load(W / "s1" / "bank" / f"L{L}.npz")
            nm += [f"s1:{b}" for b in y["buckets"]]
            Pl.append(y["sum"].astype(np.float64))
            f = np.maximum(f, y["fmax"])
        names = names or nm
        assert nm == names, (L, nm, names)
        Ps.append(np.vstack(Pl))
        fm.append(f)
    superc = drift.super_expert_candidates(np.stack(fm))
    keep, per, guard_n = {}, [], []
    for L in range(N_LAYERS):
        g = np.union1d(np.asarray(protect.get(str(L), []), int), np.flatnonzero(superc[L])).astype(int)
        Pl = Ps[L].copy()
        Pl[:, g] = 0.0
        tot = Pl.sum(1)
        live = tot > 0
        S = Pl[live] / tot[live, None]
        k, info = solve_layer(S, g, K, np.asarray(kA[str(L)]))
        ids = np.flatnonzero(k)
        assert ids.size == K and set(g.tolist()) <= set(ids.tolist())
        keep[str(L)] = ids.tolist()
        info.update(layer=L, guards=int(g.size), overlap_a192=int(np.isin(ids, kA[str(L)]).sum()),
                    buckets=[n for n, lv in zip(names, live) if lv])
        per.append(info)
        guard_n.append(g.size)
        if a.verbose:
            wb = info["buckets"][info["worst_bucket"]]
            log(f"L{L}: guards {g.size} overlap {info['overlap_a192']} swaps {info['swaps']} worst {wb} "
                f"{info['worst']:.4f} floors_met {info['floors_met']}")
    # aggregate: mean over layers of retention and of A192's, per bucket (non-guard REAP-sum share)
    agg = {}
    for b in names:
        r = [x["retention"][x["buckets"].index(b)] for x in per if b in x["buckets"]]
        f = [x["floor"][x["buckets"].index(b)] for x in per if b in x["buckets"]]
        agg[b] = {"fa_mean": float(np.mean(r)), "a192_mean": float(np.mean(f)), "fa_min_layer": float(np.min(r)),
                  "a192_min_layer": float(np.min(f)), "layers": len(r)}
    out = p["keep"] if not a.dry_run else p["dir"] / "keepset.dryrun.json"
    p["dir"].mkdir(parents=True, exist_ok=True)
    meta = {"criterion": "worst-bucket REAP-sum share over non-guard experts; floors = A192 retention per bucket",
            "k": K, "s1_passes": passes if use_s1 else [], "buckets": names, "dry_run": bool(a.dry_run),
            "a192_keepset_sha256": fA}
    fp = keepset.save(out, keep, **meta)
    env.atomic_json(out.with_name(out.stem + ".select.json"), {"sha256": fp, **meta, "aggregate": agg, "layers": per,
                                                              "guards_total": int(sum(guard_n))})
    print(f"keep-set {out} sha {fp[:16]} K={K} s1 passes {passes if use_s1 else 'none'}")
    print("| bucket | F-A mean retention | A192 mean | F-A worst layer | A192 worst layer |\n|---|---:|---:|---:|---:|")
    for b, v in agg.items():
        print(f"| {b} | {v['fa_mean']:.4f} | {v['a192_mean']:.4f} | {v['fa_min_layer']:.4f} | {v['a192_min_layer']:.4f} |")
    print(f"floors met in {sum(x['floors_met'] for x in per)}/{N_LAYERS} layers; mean overlap with A192 "
          f"{np.mean([x['overlap_a192'] for x in per]):.1f}/192; guards total {sum(guard_n)}")


# ----------------------------------------------------------------------------- alloc
def layer_err(L: int, keep: list[int], use_s1: bool, n_sample: int = 4, seed: int = 0) -> dict:
    import ops.s07_quant as S7
    from ops.lib import ggml_quants as G
    rd = S7.src_reader(L)
    b3 = np.load(W / "s03" / "bank" / f"L{L}.npz")
    keep = list(keep)
    sal = b3["sum"].sum(0)[keep]
    order = np.argsort(-sal)
    rng = np.random.default_rng(seed + L)
    pick = sorted(set(order[: n_sample // 2].tolist()) | set(rng.choice(len(keep), n_sample - n_sample // 2, replace=False).tolist()))
    n = np.maximum(b3["n_tok"], 1)
    a_in, a_mid = b3["x2_in"] / n[:, None] + 1e-12, b3["x2_mid"] / n[:, None] + 1e-12
    if use_s1:
        y = np.load(W / "s1" / "bank" / f"L{L}.npz")
        bw = np.array([2.0 if b in ("toolcall", "multilingual") else 1.0 for b in y["buckets"]])   # plan §3.2 tool x2, ml x2
        g_in = np.einsum("b,bef->ef", bw, y["x2g_in"])
        g_mid = np.einsum("b,bef->ef", bw, y["x2g_mid"])
    err = {"w13": {t: [] for t in ("Q2_K", "Q3_K")}, "w2": {t: [] for t in ("Q2_K", "Q3_K")}}
    for j in pick:
        e = keep[j]
        A13, A2 = a_in[e] / a_in[e].mean(), a_mid[e] / a_mid[e].mean()
        if use_s1 and g_in[e].sum() > 0:
            A13 = A13 + g_in[e] / g_in[e].mean()
            A2 = A2 + g_mid[e] / max(g_mid[e].mean(), 1e-30)
        for part, projs, A in (("w13", ("w1", "w3"), A13), ("w2", ("w2",), A2)):
            for pj in projs:
                Wt = G.src_dequant(*S7.expert_src(rd, L, e, pj))
                den = float((Wt * Wt * A).sum())
                for t in ("Q2_K", "Q3_K"):
                    Wq = G.dequant(t, G.quantize_rtn(t, Wt, A))
                    err[part][t].append(float(((Wt - Wq) ** 2 * A).sum()) / max(den, 1e-30))
    return {part: {t: float(np.mean(v)) for t, v in d.items()} for part, d in err.items()} | \
        {"mass": float(b3["sum"].sum(0)[keep].sum()), "sampled": [int(keep[j]) for j in pick], "s1_importance": bool(use_s1)}


def cmd_alloc(a) -> None:
    import ops.s07_quant as S7
    c = cfg()
    p = P(c)
    kp = p["keep"] if not a.dry_run else p["dir"] / "keepset.dryrun.json"
    keep, fp = keepset.load(kp)
    K = len(keep["0"])
    assert K == int(c["k"]), (K, c["k"])
    sel = json.load(open(kp.with_name(kp.stem + ".select.json")))
    use_s1 = bool(sel["s1_passes"])
    ef = p["errs"] if not a.dry_run else p["dir"] / "alloc_errs.dryrun.json"
    errs = json.load(open(ef)) if ef.exists() else {}
    if errs.get("keepset_sha256") != fp:
        errs = {"keepset_sha256": fp, "layers": {}}
    t0 = time.time()
    for L in range(N_LAYERS):
        if str(L) in errs["layers"]:
            continue
        errs["layers"][str(L)] = layer_err(L, keep[str(L)], use_s1)
        env.atomic_json(ef, errs)
        r = errs["layers"][str(L)]
        log(f"L{L}: Q2_K w13 {r['w13']['Q2_K']:.4f} w2 {r['w2']['Q2_K']:.4f} | Q3_K w13 {r['w13']['Q3_K']:.4f} "
            f"w2 {r['w2']['Q3_K']:.4f} ({time.time() - t0:.0f}s)")
    ref = a192_ref()
    budget = ref["cap"] - K * ROUTER_ROW * N_LAYERS
    q2 = sum(part_bytes("Q2_K", pt, K) for pt in ("w13", "w2")) * N_LAYERS
    if q2 > budget:
        if not c["allow_over_cap"]:
            raise SystemExit(f"K={K} all-Q2_K experts {q2:,} B exceed the A192 cap ({budget:,} B for experts at this K) "
                             f"by {q2 - budget:,} B; lower k or set allow_over_cap (owner waiver)")
        budget = q2                 # waiver: no upgrades, all Q2_K
    E_ = {int(L): v for L, v in errs["layers"].items()}
    res = S7.allocate(E_, K, budget, [], ladder=["Q2_K", "Q3_K"])
    res.update({"keepset_sha256": fp, "k": K, "budget_rule": "A192 experts + router rows, minus this K's router rows",
                "budget_bytes": budget, "errors": errs["layers"], "over_cap_waiver": bool(c["allow_over_cap"] and q2 > ref["cap"] - K * ROUTER_ROW * N_LAYERS)})
    bt = byte_table(res["alloc"], K)
    pool = json.load(open(POOL / "thor.json"))["alloc"]
    cut = [L for L in range(N_LAYERS) if res["alloc"][str(L)] == pool[str(L)]]
    res["cut_from_pool"] = cut
    res["gptq_layers"] = [L for L in range(N_LAYERS) if L not in cut]
    if not a.dry_run:
        env.atomic_json(p["alloc"], res)
        env.atomic_json(p["bytes"], bt)
    else:
        env.atomic_json(p["dir"] / "alloc.dryrun.json", res)
        env.atomic_json(p["dir"] / "bytes.dryrun.json", bt)
    up = {L: v for L, v in res["alloc"].items() if v != {"w13": "Q2_K", "w2": "Q2_K"}}
    print(f"alloc: upgrades {up or 'none'}; cut from POOL384: {len(cut)} layers; GPTQ: {res['gptq_layers']}")
    print_bytes(bt)


def cmd_bytes(a) -> None:
    p = P()
    f = p["bytes"] if p["bytes"].exists() else p["dir"] / "bytes.dryrun.json"
    print_bytes(json.load(open(f)))


# ----------------------------------------------------------------------------- build (GPU lane)
def disk_avail() -> int:
    return shutil.disk_usage(W).free


def wait_disk(need: int, what: str, floor_gib: float) -> None:
    n = 0
    while disk_avail() - need < floor_gib * GIB:
        if n % 6 == 0:
            log(f"{what}: waiting for disk: avail {disk_avail() / GIB:.1f} GiB - need {need / GIB:.1f} GiB < floor {floor_gib} GiB")
        n += 1
        time.sleep(600)


def build_meta(c: dict, fp: str, alloc: dict) -> dict:
    tj = json.load(open(A192 / "thor.json"))
    return {"keepset_sha256": fp, "n_routed_experts": int(c["k"]), "arm": "FA", "source_revision": env.REVISION,
            "heal": {"gains": {str(L): 1.0 for L in range(N_LAYERS)}, "folded_into": "none: F-A ships unhealed (A192's adopted gains were all 1.0)"},
            "alloc": alloc["alloc"], "protected": [], "engram_tables": tj["engram_tables"],
            "fa": {"config": c["name"], "cut_from_pool": alloc["cut_from_pool"], "gptq_layers": alloc["gptq_layers"],
                   "pool": str(POOL), "pool_keepset_sha256": json.load(open(POOL / "thor.json"))["keepset_sha256"],
                   "globals_from": str(A192), "gptq_tokens": int(c["gptq_tokens"]), "damp": c["damp"], "min_tokens": c["min_tokens"]}}


def cut_layers(c, p, keep, fp, alloc) -> None:
    from ops.dom.assemble import cut_layer_file, per_expert
    pm = json.load(open(POOL / "thor.json"))
    b = TF.Build(p["build"], create=True, **build_meta(c, fp, alloc))
    for L in alloc["cut_from_pool"]:
        f = TF.layer_file(L)
        if b.has(f):
            continue
        wait_disk(3 * GIB, f"cut {f}", c["nvme_floor_gib"])
        t0 = time.time()
        r = cut_layer_file(POOL / f, p["build"] / f, L, keep[str(L)], {"keepset_sha256": fp})
        b = TF.Build(p["build"])
        for name in [t for t, v in b.m["tensors"].items() if v["file"] == f]:
            del b.m["tensors"][name]
        for name, (dt, sh) in r["tensors"].items():
            src_t = pm["tensors"][name]
            shape = list(src_t["shape"])
            if per_expert(name, L):
                shape[0] = len(keep[str(L)])
            b.m["tensors"][name] = {"file": f, "dtype": dt, "qtype": src_t.get("qtype"), "stored_shape": sh, "shape": shape}
        b.m["files"][f] = {"bytes": r["bytes"], "sha256": r["sha256"]}
        b.save()
        log(f"cut L{L} from pool: {r['bytes'] / GIB:.2f} GiB in {time.time() - t0:.0f}s")
    am = json.load(open(A192 / "thor.json"))
    for f in GLOBAL_FILES:
        if f not in am["files"]:
            continue
        if am["files"][f]["sha256"] != pm["files"][f]["sha256"]:
            raise SystemExit(f"{f}: A192 and POOL384 copies differ; refusing to link")
        dst = p["build"] / f
        if not dst.exists():
            os.link(A192 / f, dst)              # hard link: same bytes, survives a later park/delete of A192
        b = TF.Build(p["build"])
        for name, t in am["tensors"].items():
            if t["file"] == f:
                b.m["tensors"][name] = dict(t)
        b.m["files"][f] = dict(am["files"][f])
        b.save()
    for f in ("tokenizer.json", "tokenizer_config.json"):
        if (A192 / f).exists() and not (p["build"] / f).exists():
            shutil.copyfile(A192 / f, p["build"] / f)


def unit_quant(a) -> None:
    """one s07 two-phase GPTQ layer unit (or embed) into the F-A build; cut layers only advance the stream."""
    import ops.s07_quant as S7
    from ops.lib import replay
    c = cfg()
    p = P(c)
    run = replay.Run(p["qreplay"])
    if a.unit == "embed":
        return replay.unit_embed(run, a.kernels)
    keep, fp = keepset.load(p["keep"])
    alloc = json.load(open(p["alloc"]))
    keepset.require(alloc["keepset_sha256"], fp, where=str(p["alloc"]))
    b = TF.Build(p["build"], keepset_sha256=fp, n_routed_experts=int(c["k"]))
    L = a.layer
    qa = argparse.Namespace(gptq_batch=int(c["gptq_batch"]), damp=float(c["damp"]), min_tokens=int(c["min_tokens"]))

    def decide(M, blk, args, run_, cache):
        return S7.gptq_layer(M, blk, args, run_, cache, L, keep[str(L)], fp, alloc["alloc"][str(L)], 1.0, qa, b)

    replay.unit_layer_two_phase(run, L, a.kernels, a.token_chunk, "fa", measure=lambda *x: None, decide=decide,
                                cache_ffn_in=not b.has(TF.layer_file(L)))


def cmd_build(a) -> None:
    from ops import corpus_spec as spec
    from ops.lib import orchestrate, replay, rowsets
    if Path(env.SRC).resolve() != MIRROR.resolve():
        raise SystemExit(f"run with V41_SRC={MIRROR} (shards 47/48 are gone; the mirror carries their small tensors)")
    c = cfg()
    p = P(c)
    keep, fp = keepset.load(p["keep"])
    alloc = json.load(open(p["alloc"]))
    keepset.require(alloc["keepset_sha256"], fp, where=str(p["alloc"]))
    bt = json.load(open(p["bytes"]))
    if (p["build"] / "thor.json").exists() and json.load(open(p["build"] / "thor.json")).get("complete"):
        log(f"{p['build']} already complete")
        return
    # disk: the rest of the build + the GPTQ replay peak (lib/replay streams: embed + arm + cache = 3.25 x 40 KB/token)
    TF.Build(p["build"], create=True, **build_meta(c, fp, alloc))
    have = TF.Build(p["build"]).stored_bytes()
    linked = sum(json.load(open(A192 / "thor.json"))["files"][f]["bytes"] for f in GLOBAL_FILES)
    # peak = the whole build + the arm stream and layer cache (the embed stream is deleted after layer 0, while the
    # build is still short of its GPTQ layers): 2.25 x 40 KB per calibration token. If the disk cannot hold the
    # configured token count above the floor, the token count shrinks (never below GPTQ_MIN_TOKENS) instead of stalling.
    rest = max(bt["predicted_files_bytes"] - linked - have, 0)
    per_tok = int(4 * DIM * 2 * 2.25)
    tokens = int(c["gptq_tokens"])
    if alloc["gptq_layers"] and (p["qreplay"] / "run.json").exists():
        tokens = replay.Run(p["qreplay"]).T                 # resume: the run's rows were fixed at its first start
    elif alloc["gptq_layers"]:
        fit = (disk_avail() - rest - int(c["nvme_floor_gib"] * GIB) - 2 * GIB) // per_tok
        if fit < tokens:
            tokens = max(GPTQ_MIN_TOKENS, int(fit) // 4096 * 4096)
            log(f"build: disk fits {int(fit)} calibration tokens; GPTQ tokens {c['gptq_tokens']} -> {tokens}")
    need = rest + (tokens * per_tok if alloc["gptq_layers"] else 0)
    wait_disk(need, "build", c["nvme_floor_gib"])
    log(f"build {p['build']}: need {need / GIB:.1f} GiB, avail {disk_avail() / GIB:.1f} GiB")
    cut_layers(c, p, keep, fp, alloc)
    if alloc["gptq_layers"]:
        rows, man = rowsets.load_rows(W / "corpus")
        if (p["qreplay"] / "run.json").exists():          # resume: the run's rows are fixed at its first start
            ids = json.load(open(p["qreplay"] / "run.json"))["rows"]
        else:
            ids = rowsets.subset(rowsets.split_rows(rows, man["spec_hash"], "calib"), tokens, spec.TOKEN_TARGET)
        run = replay.prepare(p["qreplay"], ids, [{"name": "fa", "keep": keep}], man["spec_hash"])
        log(f"GPTQ replay: {len(ids)} calib rows, {run.T} tokens, layers {alloc['gptq_layers']}")
        me = Path(__file__)
        if not run.led.done("_embed"):
            orchestrate.run_unit(me, ["unit-quant", "embed"], stage=STAGE, gpu=True, min_avail_gib=100)
        for L in range(N_LAYERS):
            if not replay.Run(p["qreplay"]).led.done(f"fa/L{L}"):
                orchestrate.run_unit(me, ["unit-quant", "layer", "--layer", str(L)], stage=STAGE, gpu=True, min_avail_gib=100)
            if L == 0:
                for f in ("h.npy", "pre_mix.npy"):
                    (p["qreplay"] / "_embed" / f).unlink(missing_ok=True)
        replay.drop_streams(replay.Run(p["qreplay"]), "fa")
    finish(c, p, fp)


def finish(c, p, fp) -> None:
    b = TF.Build(p["build"], keepset_sha256=fp, n_routed_experts=int(c["k"]))
    miss = [L for L in range(N_LAYERS) if not b.has(TF.layer_file(L))] + [f for f in GLOBAL_FILES if f in json.load(open(A192 / "thor.json"))["files"] and not b.has(f)]
    if miss:
        raise SystemExit(f"build incomplete: {miss}")
    b.m["expert_bytes"] = int(b.expert_bytes())
    b.m["expert_bpw"] = b.m["expert_bytes"] * 8 / (int(c["k"]) * 3 * DIM * INTER * N_LAYERS)
    ref = a192_ref()
    tot = b.stored_bytes()
    b.m["fa"]["files_bytes"] = tot
    b.m["fa"]["a192_files_bytes"] = ref["files_bytes"]
    if tot > ref["files_bytes"] and not c["allow_over_cap"]:
        raise SystemExit(f"build {tot:,} B > A192 {ref['files_bytes']:,} B and no waiver")
    bad = b.verify()
    if bad:
        raise SystemExit(f"sha256 mismatch: {bad}")
    b.m["complete"] = True
    b.save()
    for f in p["build"].iterdir():
        if f.is_file():
            f.chmod(0o444)
    p["build"].chmod(0o555)
    log(f"{p['build']} complete: {tot:,} B ({tot / GIB:.3f} GiB, A192 {ref['files_bytes'] / GIB:.3f}), "
        f"experts {b.m['expert_bytes']:,} B, {b.m['expert_bpw']:.4f} bpw; read-only")


# ----------------------------------------------------------------------------- L1 (GPU lane)
def panel_spec(panel: str, c: dict, p: dict) -> dict:
    kA, fA = keepset.load(W / "s04" / "keepset.json")
    kF, fF = keepset.load(p["keep"])
    a192 = {"name": "a192", "keep": kA, "thor": str(A192)}
    fa = {"name": "fa", "keep": kF, "thor": str(p["build"])}
    if panel == "old_confirm":
        r = json.load(open(W / "s10" / "final" / "replay" / "run.json"))
        return {"s1": "", "corpus": W / "corpus", "teacher": W / "s03", "rows": r["rows"], "arms": [fa],
                "ref": (W / "s10" / "final" / "replay", "thorA")}
    corp = W / "s1" / f"corpus_{panel}"
    rows = [json.loads(l) for l in open(corp / "rows.jsonl")]
    return {"s1": panel, "corpus": corp, "teacher": W / "s1" / f"s03_{panel}", "rows": [x["row"] for x in rows if x["heldout"]],
            "arms": [a192, fa], "ref": None}


def cmd_l1(a) -> None:
    """orchestrates one panel; must run with V41_S1 matching the panel (run_fa.sh sets it). A panel whose streams do not
    fit above the NVMe floor is split into parts (row groups, fixed in parts.json at the first start), run one after the
    other; each part is a full replay run (embed, 40 layers, head) and the report concatenates them."""
    from ops.lib import orchestrate, replay, rowsets
    c = cfg()
    p = P(c)
    sp = panel_spec(a.panel, c, p)
    if os.environ.get("V41_S1", "") != sp["s1"]:
        raise SystemExit(f"panel {a.panel} needs V41_S1={sp['s1']!r}, have {os.environ.get('V41_S1', '')!r}")
    if Path(env.SRC).resolve() != MIRROR.resolve():
        raise SystemExit(f"run with V41_SRC={MIRROR}")
    if not json.load(open(p["build"] / "thor.json")).get("complete"):
        raise SystemExit(f"{p['build']} not complete")
    d = p["l1"] / a.panel
    if (d / "DONE").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    rows, man = rowsets.load_rows(sp["corpus"])
    n_arms = len(sp["arms"])
    per_tok = replay.bytes_per_arm(1) * (n_arms + 1) + int(4 * DIM * 2 * 0.25)   # embed + arms + layer cache
    pj = d / "parts.json"
    if not pj.exists():
        room = disk_avail() - int(c["nvme_floor_gib"] * GIB) - 2 * GIB
        cap = max(room // per_tok, max(rows[r]["length"] for r in sp["rows"]))
        parts, cur, used = [], [], 0
        for r in sorted(sp["rows"]):
            n = rows[r]["length"]
            if cur and used + n > cap:
                parts.append(cur); cur, used = [], 0
            cur.append(r); used += n
        parts.append(cur)
        env.atomic_json(pj, {"parts": parts, "cap_tokens": int(cap), "per_token_bytes": per_tok})
        log(f"l1 {a.panel}: {len(sp['rows'])} rows in {len(parts)} part(s), cap {int(cap)} tokens")
    parts = json.load(open(pj))["parts"]
    me = Path(__file__)
    for i, prow in enumerate(parts):
        dp = d / f"p{i}"
        if (dp / "DONE").exists():
            continue
        run = replay.prepare(dp, prow, [dict(x) for x in sp["arms"]], man.get("spec_hash") or man["tokens_sha256"])
        names = [x["name"] for x in run.arms]
        wait_disk(per_tok * run.T, f"l1 {a.panel} p{i}", c["nvme_floor_gib"])
        log(f"l1 {a.panel} p{i}: {len(run.rows)} rows, {run.T} tokens, arms {names}")
        base = ["unit-l1", a.panel, "--part", str(i)]
        if not run.led.done("_embed"):
            orchestrate.run_unit(me, base + ["--unit", "embed"], stage=STAGE, gpu=True, min_avail_gib=100)
        for L in range(N_LAYERS):
            if not all(replay.Run(dp).led.done(f"{n}/L{L}") for n in names):
                orchestrate.run_unit(me, base + ["--unit", "layer", "--layer", str(L)], stage=STAGE, gpu=True, min_avail_gib=100)
            if L == 0:
                for f in ("h.npy", "pre_mix.npy"):
                    (dp / "_embed" / f).unlink(missing_ok=True)
        orchestrate.run_unit(me, base + ["--unit", "head"], stage=STAGE, gpu=True, min_avail_gib=100)
        run = replay.Run(dp)
        for n in names:
            replay.drop_streams(run, n)
        (dp / "DONE").write_text(env.now())
        log(f"l1 {a.panel} p{i} done")
    (d / "DONE").write_text(env.now())
    log(f"l1 {a.panel} done")


def unit_l1(a) -> None:
    from ops.lib import replay
    p = P()
    run = replay.Run(p["l1"] / a.panel / f"p{a.part}")
    if a.unit == "embed":
        replay.unit_embed(run, a.kernels)
    elif a.unit == "layer":
        replay.unit_layer(run, a.layer, a.kernels, a.token_chunk, None)
    else:
        replay.unit_head(run, None)


# ----------------------------------------------------------------------------- report (CPU)
def load_panel(panel: str, c: dict, p: dict, idx: int):
    from ops.lib import metrics
    sp = panel_spec(panel, c, p)
    d = p["l1"] / panel
    if not (d / "DONE").exists():
        return None
    C, T = metrics.corpus(sp["corpus"]), metrics.teacher(sp["teacher"])
    fas, a1s = [], []
    for i, prow in enumerate(json.load(open(d / "parts.json"))["parts"]):
        dp = d / f"p{i}"
        rows = json.load(open(dp / "run.json"))["rows"]
        assert rows == sorted(prow), (panel, i)
        fas.append(metrics.load_arm(dp, "fa", rows, C, T))
        ref_root, ref_arm = sp["ref"] if sp["ref"] else (dp, "a192")
        a1s.append(metrics.load_arm(ref_root, ref_arm, rows, C, T))
    fa, a1 = cat(fas), cat(a1s)
    out = {}
    pre = "" if panel == "old_confirm" else "s1_"
    for arm, x in (("fa", fa), ("a192", a1)):
        x = dict(x)
        x["bucket"] = np.array([pre + str(b) for b in x["bucket"]], dtype=object)
        if panel == "dsml50k":
            x["bucket"] = np.array(["dsml50k"] * x["bucket"].size, dtype=object)
        x["row"] = x["row"] + idx * 1_000_000
        x["panel"] = np.full(x["row"].size, panel, dtype=object)
        if sp["s1"]:          # DSML-block decision tokens: flags bit 2 at t+1 (S1_DATA §2.3)
            fl = np.load(sp["corpus"] / "flags.npy", mmap_mode="r")
            off = np.array([C["rows"][int(r) - idx * 1_000_000]["offset"] for r in x["row"]])
            x["dsml"] = (np.asarray(fl[off + x["pos"] + 1]) & 2) > 0
        else:
            x["dsml"] = np.zeros(x["row"].size, bool)
        out[arm] = x
    return out


def cat(parts: list[dict]) -> dict:
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


def sub(x: dict, m: np.ndarray) -> dict:
    return {k: v[m] for k, v in x.items()}


def bench_result(tag: str) -> dict | None:
    f = REPO / "ops" / "logs" / "fa" / "bench" / f"{tag}.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    return {"tok_s": d.get("decode_tok_s"), "min": d.get("decode_tok_s_min"), "max": d.get("decode_tok_s_max"),
            "runs": d.get("runs"), "deterministic": d.get("deterministic"), "spec_k": d.get("spec_k"),
            "tok_per_verify": d.get("tok_per_verify"), "prefill_ms": d.get("prefill_ms"),
            "ids_md5": hashlib.md5(json.dumps(d.get("ids")).encode()).hexdigest(), "ckpt": d.get("ckpt")}


def cmd_report(a) -> None:
    from ops.lib import metrics, stats
    c = cfg()
    p = P(c)
    nm = c["name"]
    g3 = {t: bench_result(t) for t in (f"{nm}_c8k_ar", f"{nm}_c8k_spec", f"{nm}_c200k_ar", f"{nm}_c200k_spec",
                                       "A192_c8k_ar", "A192_c8k_spec")}
    gate3 = {}
    if all(g3[f"{nm}_{x}"] for x in ("c8k_ar", "c8k_spec", "c200k_ar", "c200k_spec")):
        ar8, sp8, ar200, sp200 = (g3[f"{nm}_{x}"] for x in ("c8k_ar", "c8k_spec", "c200k_ar", "c200k_spec"))
        gate3 = {"ar_8k_ge_24": ar8["tok_s"] >= 24.0, "ar_200k_ge_15": ar200["tok_s"] >= 15.0,
                 "deterministic_all": all(x["deterministic"] for x in (ar8, sp8, ar200, sp200)) and all(x["runs"] == 3 for x in (ar8, sp8, ar200, sp200)),
                 "spec_eq_ar_8k": ar8["ids_md5"] == sp8["ids_md5"], "spec_eq_ar_200k": ar200["ids_md5"] == sp200["ids_md5"],
                 "spec_k_le_7": all((x["spec_k"] or 0) <= 7 for x in (sp8, sp200)),
                 "served_identity": all(str(p["build"]) == x["ckpt"] for x in (ar8, sp8, ar200, sp200))}
        gate3["pass"] = all(gate3.values())
    parts = {}
    for i, panel in enumerate(c["l1_panels"]):
        r = load_panel(panel, c, p, i)
        if r is not None:
            parts[panel] = r
    l1 = {}
    if parts:
        fa = cat([v["fa"] for v in parts.values()])
        a1 = cat([v["a192"] for v in parts.values()])
        if not (np.array_equal(fa["row"], a1["row"]) and np.array_equal(fa["pos"], a1["pos"])):
            raise SystemExit("arms not scored on identical tokens")
        dr = 2000

        def block(m):
            x, y = sub(fa, m), sub(a1, m)
            return {"tokens": int(m.sum()), "rows": int(np.unique(x["row"]).size),
                    "fa_kl32": stats.cluster_bootstrap_mean(x["kl32"], x["row"], n_draws=dr),
                    "a192_kl32": stats.cluster_bootstrap_mean(y["kl32"], y["row"], n_draws=dr),
                    "d_kl32": stats.paired_diff(x["kl32"], y["kl32"], x["row"], n_draws=dr),
                    "fa_top1": float(x["agree"].mean()), "a192_top1": float(y["agree"].mean()),
                    "top1_mcnemar": stats.mcnemar(x["agree"], y["agree"]),
                    "d_dnll": stats.paired_diff(x["dnll"], y["dnll"], x["row"], n_draws=dr)}

        allm = np.ones(fa["row"].size, bool)
        l1["overall"] = block(allm)
        l1["by_bucket"] = {b: block(fa["bucket"] == b) for b in sorted(set(fa["bucket"].tolist()))}
        if fa["dsml"].any():
            l1["by_bucket"]["dsml_block_tokens"] = block(fa["dsml"])
        ml = np.isin(fa["bucket"], ["multilingual", "s1_multilingual"])
        if ml.any():
            l1["by_bucket"]["multilingual_pooled"] = block(ml)
        l1["by_panel"] = {pn: block(fa["panel"] == pn) for pn in parts}
        l1["panels_missing"] = [x for x in c["l1_panels"] if x not in parts]
        worse = [b for b, v in l1["by_bucket"].items() if v["d_kl32"]["lo"] > 0]
        l1["gate"] = {"overall_d_kl32_hi_lt_0": l1["overall"]["d_kl32"]["hi"] < 0, "buckets_worse_beyond_ci": worse,
                      "no_bucket_worse": not worse, "all_panels": not l1["panels_missing"]}
        l1["gate"]["pass"] = l1["gate"]["overall_d_kl32_hi_lt_0"] and l1["gate"]["no_bucket_worse"] and l1["gate"]["all_panels"]
    verdict = "PENDING"
    if gate3 and l1.get("gate"):
        verdict = "PASS" if gate3["pass"] and l1["gate"]["pass"] else "FAIL"
    res = {"name": nm, "ts": env.now(), "build": str(p["build"]), "g3": g3, "g3_gate": gate3, "l1": l1, "verdict": verdict,
           "keepset_sha256": json.load(open(p["keep"]))["sha256"] if p["keep"].exists() else None,
           "binary_md5": hashlib.md5(open(REPO / "cuda" / "build" / "v41_decode", "rb").read()).hexdigest()}
    env.atomic_json(p["results"], res)
    write_results_md(res)
    print(f"verdict {verdict}; results {p['results']}")


def write_results_md(res: dict) -> None:
    doc = Path(os.environ.get("FA_RESULTS_MD", REPO / "docs" / "FA_RESULTS.md"))
    txt = doc.read_text()
    mark = "<!-- RESULTS BELOW: written by ops/fa/fa.py report -->"
    head = txt.split(mark)[0]
    L = [mark, "", f"## Results ({res['ts']}, `ops/fa/fa.py report`)", "", f"**Verdict: {res['verdict']}**  ",
         f"Build `{res['build']}`, keep-set `{(res['keepset_sha256'] or '')[:16]}`, v41_decode md5 `{res['binary_md5'][:12]}`.", ""]
    L += ["### G3 speed and determinism (seqmax 524288, 256 tokens, 3 runs)", "",
          "| arm | tok/s mean | min | max | runs | deterministic | spec K | tok/verify | ids md5 |", "|---|---:|---:|---:|---:|---|---:|---:|---|"]
    for t, v in res["g3"].items():
        if v:
            L.append(f"| {t} | {v['tok_s']:.2f} | {v['min']:.2f} | {v['max']:.2f} | {v['runs']} | {v['deterministic']} | "
                     f"{v['spec_k'] or 0} | {(v['tok_per_verify'] or 0):.3f} | `{v['ids_md5'][:12]}` |")
        else:
            L.append(f"| {t} | not run | | | | | | | |")
    if res["g3_gate"]:
        L += ["", "G3 gate: " + ", ".join(f"{k} = {v}" for k, v in res["g3_gate"].items())]
    l1 = res["l1"]
    if l1:
        L += ["", "### L1 kl32 / top-1, F-A vs A192 on identical held-out tokens (95% row-cluster bootstrap)", "",
              "| slice | tokens | rows | F-A kl32 | A192 kl32 | d kl32 (F-A - A192) [95% CI] | F-A top-1 | A192 top-1 | McNemar z |",
              "|---|---:|---:|---:|---:|---|---:|---:|---:|"]

        def row(n, v):
            d = v["d_kl32"]
            return (f"| {n} | {v['tokens']} | {v['rows']} | {v['fa_kl32']['mean']:.4f} | {v['a192_kl32']['mean']:.4f} | "
                    f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] | {v['fa_top1']:.4f} | {v['a192_top1']:.4f} | {v['top1_mcnemar']['z']:+.2f} |")
        L.append(row("**overall**", l1["overall"]))
        for b, v in l1["by_bucket"].items():
            L.append(row(b, v))
        for b, v in l1["by_panel"].items():
            L.append(row(f"panel {b}", v))
        L += ["", "L1 gate: " + ", ".join(f"{k} = {v}" for k, v in l1["gate"].items())]
        if l1["panels_missing"]:
            L.append(f"Panels not yet scored: {l1['panels_missing']}.")
    doc.write_text(head + "\n".join(L) + "\n")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["mirror", "select", "alloc", "bytes", "build", "unit-quant", "l1", "unit-l1", "report"])
    ap.add_argument("arg1", nargs="?")
    ap.add_argument("arg2", nargs="?")
    ap.add_argument("--layer", type=int)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--unit", choices=["embed", "layer", "head"])
    ap.add_argument("--dry-run", action="store_true", help="select/alloc: allow a partial S1 bank, write *.dryrun.json")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--kernels", choices=["tilelang", "torch"], default="tilelang")
    ap.add_argument("--token-chunk", type=int, default=8192)
    a = ap.parse_args()
    if a.cmd == "unit-quant":
        a.unit = a.arg1 or a.unit
        return unit_quant(a)
    if a.cmd in ("l1", "unit-l1"):
        a.panel = a.arg1
        if a.panel not in ("dsml50k", "full_a", "full_b", "full_c", "full_d", "full_e", "old_confirm"):
            raise SystemExit(f"unknown panel {a.panel}")
        return (cmd_l1 if a.cmd == "l1" else unit_l1)(a)
    {"mirror": cmd_mirror, "select": cmd_select, "alloc": cmd_alloc, "bytes": cmd_bytes, "build": cmd_build,
     "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
