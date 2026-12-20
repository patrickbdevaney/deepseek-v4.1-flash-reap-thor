#!/usr/bin/env python3
"""C2-384 runtime demote list (owner go 2026-12-17; SPRINT_LOG 2026-12-17 U297 resolve review). CPU only, read-only
on every model input; the one output is a new file under $W/c384/demote/.

The C2-384 gate (result NEEDS_RESOLVE) left 5.7 GiB after load; the k16 per-layer LRU cache needs 9.4 GiB. Instead of
a KU(312-D) rebuild, the engine (V41_DEMOTE=<json>, cuda/include/lf_demote.h) skips D resident D2 IQ1_M experts per
layer at load and serves them through the tail path, reading their records IN PLACE from the KU312 layer files.

Candidates: per layer, residents (keepset.json) sorted by x1214 S1 calibration routing count (counts summed over the
14 buckets; ties by expert id, the c384_mem_solve.py order), restricted to experts that are IQ1_M in plan_U312.json AND
sit in the layer's last D2_IQ1_M pool of thor.json (the pool the tail slots extend). MXFP4 / Q3_K / IQ2_* residents are
skipped (demoting them would mean a requant = a fidelity change); the next least-routed IQ1_M is taken instead.

Layout check (STOPs on any mismatch): the pool's w1 / w3 / w2 are three stacked U8 [n, 2580480] tensors (NOT one
contiguous w1|w3|w2 record), part bytes == the tail files' part (header) and 3 x part == the tail record (7,741,440);
q13 == q2 == D2_IQ1_M, no rung split, first == 0, n == hi - lo; slot_of[e] == lo + teacher.index(e); tail384 manifest
verify.equal (the tail writer re-quantized one kept IQ1_M expert per layer and matched the build bytes) on all layers.
Per record: the three absolute file offsets + sha256 of each part (read through the tensor's own header offsets).

  c384_demote.py [--D 15] [--out $W/c384/demote/demote_U312_D15.json] [--no-sha]
"""
from __future__ import annotations
import argparse, hashlib, json, os, struct, sys, time
from pathlib import Path
import numpy as np

W = Path.home() / "models/v41-work"; W14 = W / "1214"
BUILD = W14 / "thor" / "KU312"; TAIL = W14 / "tail384"
FREQ = W14 / "s1" / "routing_freq_x1214.npz"; PLAN = W14 / "s5" / "plan_U312.json"
PART = 2580480; REC = 3 * PART; LAYERS = 40


def st_header(p: Path):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stop(msg: str):
    print(f"[demote] STOP: {msg}", file=sys.stderr); sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=15)
    ap.add_argument("--out", default="")
    ap.add_argument("--no-sha", action="store_true", help="skip the per-part sha256 (reads ~4.6 GB)")
    a = ap.parse_args()
    D = a.D
    out = Path(a.out or W / "c384" / "demote" / f"demote_U312_D{D}.json")
    z = np.load(FREQ)
    cnt = z["counts"].sum(axis=1) if z["counts"].ndim == 3 else z["counts"]          # [L, E] calibration
    held = z["counts_heldout"] if "counts_heldout" in z.files else None
    plan = json.load(open(PLAN))["layers"]
    ks = json.load(open(BUILD / "keepset.json")); keep = ks["keep"]
    thor = json.load(open(BUILD / "thor.json"))
    man = json.load(open(TAIL / "manifest.json"))
    if thor["keepset_sha256"] != ks["sha256"] or man["keepset_sha256"] != ks["sha256"]:
        stop("keepset sha mismatch between keepset.json / thor.json / tail384 manifest")
    layers, stats, solver_orig = {}, {"per_layer": {}}, {}
    tot = {"cal": 0, "cal_dem": 0, "cal_orig": 0, "cal_tail": 0, "held": 0, "held_dem": 0, "held_tail": 0}
    skipped = {}
    for L in range(LAYERS):
        res = sorted(int(e) for e in keep[str(L)])
        order = sorted(res, key=lambda e: cnt[L, e])               # stable: ties by id (c384_mem_solve.py)
        solver_orig[str(L)] = order[:D]
        spec = thor["pools"][str(L)]; last = spec["pools"][-1]
        if last["q13"] != "D2_IQ1_M" or last["q2"] != "D2_IQ1_M" or last.get("split13", 0) or last.get("split2", 0):
            stop(f"L{L}: last pool is not plain D2_IQ1_M")
        lo, hi = last["lo"], last["hi"]; teach = last["teacher"]
        if hi != spec["n_slots"] or len(teach) != hi - lo:
            stop(f"L{L}: last pool [{lo},{hi}) does not end at n_slots {spec['n_slots']} / teacher list size")
        lf = BUILD / f"layer-{L:02d}.safetensors"
        h, base = st_header(lf)
        so_t = h[f"layers.{L}.ffn.gate.slot_of"]
        with open(lf, "rb") as f:
            f.seek(base + so_t["data_offsets"][0]); so = np.frombuffer(f.read(so_t["data_offsets"][1] - so_t["data_offsets"][0]), "<i4")
        if sorted(np.flatnonzero(so >= 0).tolist()) != res:
            stop(f"L{L}: slot_of residents != keepset")
        tens = []
        for j, k in enumerate(("w1", "w3", "w2")):
            src = last["src"][k]; t = h[src["t"]]
            if t["dtype"] != "U8" or t["shape"] != [hi - lo, PART] or src.get("first", 0) != 0:
                stop(f"L{L}: {src['t']} is {t['dtype']} {t['shape']} first {src.get('first', 0)}, expected U8 [{hi - lo}, {PART}] first 0")
            if t["data_offsets"][1] - t["data_offsets"][0] != (hi - lo) * PART:
                stop(f"L{L}: {src['t']} byte size")
            tens.append((src["t"], base + t["data_offsets"][0]))
        # tail file header: part / rec / qtype equal to the pool's (same record format)
        with open(TAIL / f"L{L:02d}.v41tail", "rb") as f:
            th = f.read(112)
        if th[:8] != b"V41TAIL1" or struct.unpack("<IIIIQ", th[8:32])[3:] != (PART, REC) or th[32:48].rstrip(b"\0") != b"D2_IQ1_M":
            stop(f"L{L}: tail header record format != D2_IQ1_M {PART} x 3")
        if not man["layers"][str(L)].get("verify", {}).get("equal"):
            stop(f"L{L}: tail384 manifest verify.equal is not true (tail quant != build pool bytes)")
        pick, sk = [], []
        for e in order:
            if len(pick) == D:
                break
            lv = plan[str(L)].get(str(e))
            s = int(so[e])
            if lv != "IQ1_M" or not (lo <= s < hi):
                sk.append({"row": e, "level": lv, "slot": s}); continue
            if teach[s - lo] != e:
                stop(f"L{L}: slot_of[{e}] = {s} but pool teacher[{s - lo}] = {teach[s - lo]}")
            stacked = s - lo
            pick.append({"row": e, "slot": s, "stacked": stacked, "count": int(cnt[L, e]),
                         "off": [tens[j][1] + stacked * PART for j in range(3)]})
        if len(pick) != D:
            stop(f"L{L}: only {len(pick)} IQ1_M candidates")
        if sk:
            skipped[str(L)] = sk
        layers[str(L)] = {"file": lf.name, "tensors": [t for t, _ in tens], "pool_lo": lo, "pool_hi": hi, "records": pick}
        rows = [p["row"] for p in pick]; tail = np.flatnonzero(so < 0)
        c_all = int(cnt[L].sum()); c_dem = int(cnt[L, rows].sum()); c_tail = int(cnt[L, tail].sum())
        c_orig = int(cnt[L, solver_orig[str(L)]].sum())
        tot["cal"] += c_all; tot["cal_dem"] += c_dem; tot["cal_tail"] += c_tail; tot["cal_orig"] += c_orig
        pl = {"mass_cal": c_dem / c_all, "mass_tail_cal": c_tail / c_all, "skipped_non_iq1m": len(sk)}
        if held is not None:
            hh = int(held[L].sum()); tot["held"] += hh; tot["held_dem"] += int(held[L, rows].sum()); tot["held_tail"] += int(held[L, tail].sum())
            pl["mass_heldout"] = int(held[L, rows].sum()) / hh if hh else None
        stats["per_layer"][str(L)] = pl
    stats["mass_cal"] = tot["cal_dem"] / tot["cal"]
    stats["mass_cal_solver_original"] = tot["cal_orig"] / tot["cal"]
    stats["mass_tail_cal"] = tot["cal_tail"] / tot["cal"]
    if held is not None:
        stats["mass_heldout"] = tot["held_dem"] / tot["held"]; stats["mass_tail_heldout"] = tot["held_tail"] / tot["held"]
    stats["max_layer_mass_cal"] = max(v["mass_cal"] for v in stats["per_layer"].values())
    stats["max_layer_mass_cal_L"] = int(max(stats["per_layer"], key=lambda k: stats["per_layer"][k]["mass_cal"]))
    stats["relative_miss_stream_growth"] = stats["mass_cal"] / stats["mass_tail_cal"]
    stats["non_iq1m_skipped"] = sum(len(v) for v in skipped.values())
    stats["replaced_vs_solver_original"] = sum(len(set(solver_orig[k]) - {p["row"] for p in layers[k]["records"]}) for k in layers)
    stats["freed_gib"] = LAYERS * D * REC / 2**30
    # per-part sha256, read through the tensor header offsets (the engine reads the same bytes via "off")
    if not a.no_sha:
        t0 = time.time()
        for L in range(LAYERS):
            ent = layers[str(L)]
            fd = os.open(BUILD / ent["file"], os.O_RDONLY)
            try:
                for p in ent["records"]:
                    p["sha256"] = []
                    for j in range(3):
                        b = os.pread(fd, PART, p["off"][j])
                        if len(b) != PART:
                            stop(f"L{L} row {p['row']}: short read")
                        p["sha256"].append(hashlib.sha256(b).hexdigest())
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        print(f"[demote] sha256 of {LAYERS * D * 3} parts in {time.time() - t0:.0f} s", flush=True)
    canon = json.dumps({k: [p["row"] for p in v["records"]] for k, v in sorted(layers.items(), key=lambda x: int(x[0]))},
                       sort_keys=True, separators=(",", ":"))
    doc = {"format": "v41-demote-1", "writer": "ops/c2/c384_demote.py", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "build": str(BUILD), "keepset_sha256": ks["sha256"], "thor_json_sha256": sha_file(BUILD / "thor.json"),
           "criterion": "least-routed residents by x1214 S1 calib counts (14 buckets summed, ties by id), IQ1_M in plan_U312 "
                        "and in the last D2_IQ1_M pool only",
           "inputs": {"freq": str(FREQ), "freq_sha256": sha_file(FREQ), "plan": str(PLAN), "plan_sha256": sha_file(PLAN),
                      "keepset": str(BUILD / "keepset.json")},
           "D": D, "part": PART, "rec": REC, "qtype": "D2_IQ1_M",
           "layout": {"contiguous_record": False, "note": "w1, w3, w2 are separate stacked tensors: three reads per record; "
                      "part bytes == tail part, file offsets are not 4 KiB aligned (engine uses aligned bounce reads)"},
           "list_sha256": hashlib.sha256(canon.encode()).hexdigest(), "stats": stats, "skipped": skipped,
           "solver_original": solver_orig, "layers": layers}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp"); json.dump(doc, open(tmp, "w"), indent=1); os.replace(tmp, out)
    Path(str(out) + ".sha256").write_text(f"{sha_file(out)}  {out.name}\n")
    print(json.dumps({"out": str(out), "list_sha256": doc["list_sha256"], **{k: stats[k] for k in stats if k != "per_layer"}}))


if __name__ == "__main__":
    main()
