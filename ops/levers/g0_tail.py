#!/usr/bin/env python3
"""Wave B1 Gate 0 prep (CPU): the 72 PRUNED experts of every layer at U312's expert quant (the "tail" of U384).

Why not POOL384's bytes: POOL384 ($W/thor/POOL384, files on the Seagate v41_staging/thor/POOL384) holds all 384
experts as GPTQ Q2_K / Q3_K ggml blocks (2.83 bpw, thor.json alloc: Q3_K on 0-2 and protected layers, Q2_K
elsewhere). It has NO IQ1_M bytes. U312's routed experts are D2 IQ1_M (312/312 slots on most layers; a few
protected slots at IQ2_XS / MXFP4). An oracle built from POOL384's Q2_K bytes would give the 72 returning experts
~1.6x U312's bits and overstate the headroom. So the tail is quantized here with EXACTLY the S5 quantizer U312's IQ1_M
pools were written with: ops/s5/quant.quant_part(L, e, proj, "", "D2_IQ1_M", ...) = ggml C IQ1_M
(llamacpp/llama.cpp/build-thor libggml-base) on the MXFP4 master, with quant.importance(L) (s03 bank x2 + S1 g^2 bank,
toolcall/multilingual x2, shrink n0 5120), converted to D2 bytes with the converter's own round-trip assert.
`verify` proves the claim: it re-quantizes kept IQ1_M experts of KU312 through the same call and asserts the bytes
equal KU312's stored pool bytes, bit for bit.

OUTPUT  <out>/L<LL>.safetensors per layer: tail.w1 / tail.w3 / tail.w2 U8 [72, d2 bytes], tail.teacher I32 [72]
        (teacher expert ids, ascending = the complement of keepset.json's layer keep list), metadata {qtype D2_IQ1_M,
        keepset sha256, writer}. <out>/tail.json: per-layer sha256 + bytes + quantizer provenance + verify result.
        Size ~20.8 GiB (72 x 40 x 7.74 MB). Each layer file is written atomically and fsynced (st_io.write): no
        bulk dirty pages on the Seagate for gpuq's `sync`.

  verify [--layers 0,20,39] [--per-layer 2]        bit-equality vs KU312 (CPU, ~1-3 min)
  build  --out DIR [--layers ...] [--workers 4]    resumable (a layer whose file + sha in tail.json exist is skipped)
  check  --out DIR                                 every layer present, ids == complement of keep, shapes, sha256
  selftest                                         complement/ids/shapes logic on a fake keep-set (no quantizer)

CPU only, run under: systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/levers/g0_tail.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
W = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
BUILD = W / "thor" / "KU312"
N_LAYERS, E_ALL, K_KEEP = 40, 384, 312
QT = "D2_IQ1_M"
PROJ = ("w1", "w3", "w2")
WRITER = "g0-tail-1"
SG_DEFAULT = Path("/media/patrickd/Seagate Portable Drive/v41_staging/gate0/tail384")


def log(m):
    print(f"[g0-tail] {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {m}", flush=True)


def keep_of(build: Path = BUILD) -> tuple[dict, str]:
    from ops.lib import keepset
    keep, fp = keepset.load(build / "keepset.json")
    m = json.load(open(build / "thor.json"))
    if m["keepset_sha256"] != fp:
        raise SystemExit("KU312 thor.json keepset sha != keepset.json")
    return keep, fp


def pruned(keep: dict, L: int) -> list[int]:
    k = set(int(i) for i in keep[str(L)])
    out = [e for e in range(E_ALL) if e not in k]
    if len(k) != K_KEEP or len(out) != E_ALL - K_KEEP:
        raise SystemExit(f"L{L}: keep {len(k)} / pruned {len(out)} (expected {K_KEEP} / {E_ALL - K_KEEP})")
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- quantizer (S5's, unchanged)
_IMP: dict = {}


def _imp(L: int):
    from ops.s5 import quant as Q
    if L not in _IMP:
        _IMP.clear()
        _IMP[L] = Q.importance(L)
    return _IMP[L]


def quant_expert(args) -> tuple[int, dict, dict]:
    """(L, e) -> (e, {proj: D2 bytes U8 1-D}, {proj: source tag})"""
    L, e = args
    from ops.s5 import quant as Q
    imp = _imp(L)
    out, src = {}, {}
    for proj in PROJ:
        b, s = Q.quant_part(L, e, proj, "", QT, slice(None), slice(None), imp)
        out[proj] = np.ascontiguousarray(np.asarray(b, np.uint8).reshape(-1))
        src[proj] = s
    return e, out, src


def ku312_iq1m_slots(L: int) -> list[tuple[dict, int, int]]:
    """[(pool, j, teacher id)] of KU312's IQ1_M pool on layer L"""
    m = json.load(open(BUILD / "thor.json"))
    out = []
    for P in m["pools"][str(L)]["pools"]:
        if P["level"] != "IQ1_M":
            continue
        for j in range(int(P["hi"]) - int(P["lo"])):
            out.append((P, j, int(P["teacher"][j])))
    return out


def cmd_verify(a) -> bool:
    from ops.lib import st_io
    from ops.s5 import quant as Q
    res = {"layers": [], "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ggml_lib": str(Q.GGML_LIB)}
    ok = True
    for L in [int(x) for x in a.layers.split(",")]:
        slots = ku312_iq1m_slots(L)
        rd = st_io.Reader(BUILD / f"layer-{L:02d}.safetensors")
        rng = np.random.default_rng(7000 + L)
        pick = sorted(rng.choice(len(slots), min(a.per_layer, len(slots)), replace=False).tolist())
        for i in pick:
            P, j, e = slots[i]
            t0 = time.time()
            _, got, src = quant_expert((L, e))
            eq = {}
            for proj in PROJ:
                s = P["src"][proj]
                ref = np.ascontiguousarray(np.asarray(rd.get(s["t"])[int(s.get("first", 0)) + j])).reshape(-1)
                eq[proj] = bool(ref.shape == got[proj].shape and np.array_equal(ref, got[proj]))
            good = all(eq.values())
            ok &= good
            res["layers"].append({"L": L, "teacher": e, "equal": eq, "src": src, "s": round(time.time() - t0, 1)})
            log(f"verify L{L} e{e}: {'EQUAL' if good else 'DIFFERENT'} {eq} ({time.time() - t0:.0f}s)")
    res["pass"] = bool(ok)
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(res, indent=1))
    log(f"verify {'PASS' if ok else 'FAIL'}")
    return ok


def _init_worker():
    os.nice(0)


def cmd_build(a) -> bool:
    from ops.lib import st_io
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keep, fp = keep_of()
    vj = W / "gate0" / "tail_verify.json"
    if not (vj.exists() and json.load(open(vj)).get("pass") is True):
        raise SystemExit(f"STOP: {vj} missing or not pass (run verify first)")
    man_p = out / "tail.json"
    man = json.load(open(man_p)) if man_p.exists() else {"writer": WRITER, "qtype": QT, "keepset_sha256": fp,
                                                         "build": str(BUILD), "verify": str(vj), "layers": {}}
    if man["keepset_sha256"] != fp:
        raise SystemExit("tail.json keepset sha != KU312's")
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(N_LAYERS))
    ctx = mp.get_context("fork")
    for L in layers:
        f = out / f"L{L:02d}.safetensors"
        rec = man["layers"].get(str(L))
        if rec and f.exists() and f.stat().st_size == rec["bytes"]:
            continue
        ids = pruned(keep, L)
        t0 = time.time()
        _IMP.clear()
        with ctx.Pool(a.workers, initializer=_init_worker) as pool:
            res = sorted(pool.map(quant_expert, [(L, e) for e in ids], chunksize=1), key=lambda r: r[0])
        assert [r[0] for r in res] == ids
        tens = [(f"tail.{p}", "U8", np.stack([r[1][p] for r in res])) for p in PROJ]
        tens.append(("tail.teacher", "I32", np.asarray(ids, np.int32)))
        st_io.write(f, tens, {"qtype": QT, "keepset_sha256": fp, "writer": WRITER, "layer": str(L)})
        srcs = sorted({s for r in res for s in r[2].values()})
        man["layers"][str(L)] = {"bytes": f.stat().st_size, "sha256": sha256_file(f), "n": len(ids),
                                 "sources": srcs, "s": round(time.time() - t0, 1)}
        tmp = man_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(man, indent=1))
        os.replace(tmp, man_p)
        log(f"L{L}: {len(ids)} experts {srcs} {f.stat().st_size / 2**20:.0f} MiB in {time.time() - t0:.0f}s")
    return cmd_check(a)


def cmd_check(a) -> bool:
    from ops.lib import st_io
    from ops.s5 import quant as Q
    out = Path(a.out)
    keep, fp = keep_of()
    man = json.load(open(out / "tail.json"))
    ok = man["keepset_sha256"] == fp
    nb = Q.part_bytes(QT, *Q.SHAPE["w1"])
    nb2 = Q.part_bytes(QT, *Q.SHAPE["w2"])
    for L in range(N_LAYERS):
        f = out / f"L{L:02d}.safetensors"
        rec = man["layers"].get(str(L))
        if not (rec and f.exists()):
            log(f"check L{L}: MISSING"); ok = False; continue
        rd = st_io.Reader(f)
        ids = rd.get("tail.teacher").tolist()
        good = (ids == pruned(keep, L) and tuple(rd.get("tail.w1").shape) == (72, nb)
                and tuple(rd.get("tail.w3").shape) == (72, nb) and tuple(rd.get("tail.w2").shape) == (72, nb2)
                and f.stat().st_size == rec["bytes"] and (not a.sha or sha256_file(f) == rec["sha256"]))
        if not good:
            log(f"check L{L}: BAD"); ok = False
    log(f"check {'PASS' if ok else 'FAIL'} ({out})")
    return ok


def selftest() -> bool:
    from ops.s5 import quant as Q
    rng = np.random.default_rng(0)
    keep = {str(L): sorted(rng.choice(E_ALL, K_KEEP, replace=False).tolist()) for L in range(N_LAYERS)}
    ok = True
    for L in (0, 39):
        p = pruned(keep, L)
        ok &= len(p) == 72 and sorted(set(p) | set(keep[str(L)])) == list(range(E_ALL)) and p == sorted(p)
    try:
        pruned({"0": list(range(300))}, 0)
        ok = False
    except SystemExit:
        pass
    # tail bytes per expert == KU312 IQ1_M slot bytes (the same pool type)
    nb = sum(Q.part_bytes(QT, *Q.SHAPE[p]) for p in PROJ)
    ok &= nb == Q.expert_bytes("IQ1_M")
    log(f"selftest {'PASS' if ok else 'FAIL'} (bytes/expert {nb}, tail GiB {nb * 72 * 40 / 2**30:.2f})")
    return bool(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    v = sp.add_parser("verify")
    v.add_argument("--layers", default="0,20,39")
    v.add_argument("--per-layer", type=int, default=2)
    v.add_argument("--out-json", default=str(W / "gate0" / "tail_verify.json"))
    b = sp.add_parser("build")
    b.add_argument("--out", default=str(SG_DEFAULT))
    b.add_argument("--layers", default="")
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--sha", action="store_true")
    c = sp.add_parser("check")
    c.add_argument("--out", default=str(SG_DEFAULT))
    c.add_argument("--sha", action="store_true")
    sp.add_parser("selftest")
    a = ap.parse_args()
    ok = {"verify": cmd_verify, "build": cmd_build, "check": cmd_check, "selftest": lambda _: selftest()}[a.cmd](a)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
