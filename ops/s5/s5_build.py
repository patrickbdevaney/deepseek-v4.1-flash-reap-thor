#!/usr/bin/env python3
"""S5 builder writer (D2 open item 5): a pooled K-expert thor-v1 build from a per-(layer, expert) level plan.

Every layer file carries (ops/lib/thor_format.md):
  - the dense tensors, byte for byte from A192's layer file (bit-exact source copies);
  - the 384-row TEACHER gate (weight / bias / bias_vl from the master, cross-checked against A192's rows at
    A192's keep-set) and `ffn.gate.slot_of` I32 [384] (teacher row -> resident slot, -1 = not resident);
  - the routed experts as typed pools, one pool per level in quant.LEVELS order, teacher ids ascending inside a
    pool: `layers.L.ffn.experts.p<i>.<proj>.{qweight | d2 | weight + scale}` (+ `.lo.d2` for tier rungs).
thor.json carries `pools` (the loader's spec, plus `level` and `teacher` per pool), `d2` (levels, tables),
`alloc` (level counts per layer), `s5` (plan sha, quantizer settings, per-part source tags).

Modes:
  --emit d2    (default) the final build: D2 bytes written directly, each expert's ggml -> D2 -> ggml round trip
               asserted (d2_convert.ggml_to_d2, the converter's own gate).
  --emit ggml  the converter's INPUT: IQ parts as ggml blocks (`.qweight`, qtype IQ2_XXS / IQ2_XS / IQ1_M);
               `d2_convert.py convert` turns it into the final build.

  plan     --alloc ALLOC.json --out PLAN.json     solver allocation (ops/s5/solver.py) -> plan
  testplan --out PLAN.json --layers L ..          a small plan covering every level (the CPU gate)
  write    --plan PLAN --out DIR [--emit d2|ggml] [--layers ..] [--workers N] [--no-globals]
  check    --build DIR [--keepset K.json] [--ggml-src DIR] [--sample N]
           CPU mirror of the engine loader (cuda/src/v41_model.cu Store / load_model / bind_layer / bind_pools)
           + a semantic check: sampled slots dequantized from the build against their teacher expert in the master
  gate     --work DIR --layers L ..               the tiny-build CPU gate (testplan, both emits, convert, verify x2,
                                                  byte equality, check)

CPU only. Run under: systemd-run --user --scope -p MemoryMax=6G nice -n 19 (workers <= 4 there). The full K288
build is an exclusive lane job (gpuq, MemoryMax 40G, --workers 12): ~12,300 CPU-s per K288 layer (IQ2_XXS
python nsig 5 ~66 s, IQ1_M ggml ~27 s per expert), ~11-12 h for 40 layers at 12 workers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import keepset, st_io  # noqa: E402
from ops.lib import thor_format as TF  # noqa: E402
from ops.s5 import quant as Q  # noqa: E402

R, DC = Q.R, Q.DC
WORK = Q.WORK
A192 = WORK / "thor" / "A192"
# 1214 SHIP (no A192 for 1214): S5_DENSE_FROM=src takes each layer's dense tensors + 384 gate rows straight from source
# shard L+3 (s07_quant.thor_layer_parts: the code that wrote A192, same names/order/bytes) and the globals from
# S5_GLOBALS_DIR (s07_quant.py globals --out DIR). Unset = a192 = the 1017 behaviour, byte for byte.
DENSE_FROM = os.environ.get("S5_DENSE_FROM", "a192")
if DENSE_FROM not in ("a192", "src"):
    raise SystemExit(f"S5_DENSE_FROM={DENSE_FROM!r}: a192 | src")
GLOBALS_DIR = Path(os.environ.get("S5_GLOBALS_DIR", str(A192)))
N_LAYERS, E_ALL = 40, 384
GLOBAL_FILES = ("globals.safetensors", "vision.safetensors", "mtp-0.safetensors", "mtp-1.safetensors", "mtp-2.safetensors")
MAX_POOLS = 8                                  # cuda/include/v41_kernels.h
WRITER = "s5-build-1"
IQ_QT = {"D2_IQ2_XXS": "IQ2_XXS", "D2_IQ2_XS": "IQ2_XS", "D2_IQ1_M": "IQ1_M"}


def sha256_file(p: Path) -> str:
    return TF.sha256_file(p)


def sha_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ----------------------------------------------------------------------------- plan
def load_plan(p: Path) -> dict:
    d = json.load(open(p))
    if d.get("format") != "s5-plan-1":
        raise SystemExit(f"{p}: not an s5-plan-1 file")
    for L, lay in d["layers"].items():
        for e, lv in lay.items():
            Q.level_name(lv)
            if not 0 <= int(e) < E_ALL:
                raise SystemExit(f"plan L{L}: expert id {e} out of range")
    return d


def plan_sha(d: dict) -> str:
    return sha_obj({"layers": d["layers"]})


def layer_pools(lay: dict) -> list[tuple[str, list[int]]]:
    """plan layer {teacher id: level} -> [(level, ascending teacher ids)] in pool order"""
    by = {}
    for e, lv in lay.items():
        by.setdefault(Q.level_name(lv), []).append(int(e))
    out = [(lv, sorted(by[lv])) for lv in Q.LEVELS if lv in by]
    if len(out) > MAX_POOLS:
        raise SystemExit(f"{len(out)} pools > MAX_POOLS {MAX_POOLS}")
    return out


def cmd_plan(a) -> None:
    al = json.load(open(a.alloc))
    layers = {}
    for L, v in al["alloc"].items():
        layers[str(int(L))] = {str(int(e)): Q.level_name(lv) for e, lv in v["level"].items()}
    d = {"format": "s5-plan-1", "from": str(a.alloc), "alloc_sha256": al.get("sha256"), "layers": layers}
    d["sha256"] = plan_sha(d)
    Path(a.out).write_text(json.dumps(d, indent=1))
    ks = {L: len(v) for L, v in layers.items()}
    print(f"plan {a.out}: {len(layers)} layers, K {min(ks.values())}-{max(ks.values())}, sha {d['sha256'][:16]}")


def cmd_testplan(a) -> None:
    """every level at least once per layer: 1 expert per level (2 for IQ2_XXS / IQ1_M, the bulk levels),
    preferring A192-kept experts so the gate cross-check sees resident ids; one level per layer is skipped in
    the second layer so pool tiling with a missing level is exercised."""
    kA, _ = keepset.load(WORK / "s04" / "keepset.json")
    rng = np.random.default_rng(a.seed)
    layers = {}
    for j, L in enumerate(a.layers):
        ids = rng.permutation(np.asarray(kA[str(L)]))
        lay, k = {}, 0
        for lv in Q.LEVELS:
            if j == 1 and lv == "Q3_K":
                continue
            for _ in range(2 if lv in ("IQ2_XXS", "IQ1_M") else 1):
                lay[str(int(ids[k]))] = lv
                k += 1
        layers[str(L)] = lay
    d = {"format": "s5-plan-1", "from": "testplan", "seed": a.seed, "layers": layers}
    d["sha256"] = plan_sha(d)
    Path(a.out).write_text(json.dumps(d, indent=1))
    print(f"testplan {a.out}: " + ", ".join(f"L{L} {len(v)} experts" for L, v in layers.items()))


# ----------------------------------------------------------------------------- safetensors layout (st_io.write's)
def st_layout(specs: list[tuple[str, str, list[int]]], metadata: dict, align: int = st_io.ALIGN):
    """specs (name, dtype, shape) -> (header bytes incl. length prefix, {name: absolute offset}, total size).
    Mirrors st_io.write exactly (padding tensors __pad.<n>, header space-padded to `align`)."""
    entries, off, pad_i, order = {}, 0, 0, []
    for name, dt, shape in specs:
        nb = int(np.prod(shape)) * np.dtype(st_io.DT[dt]).itemsize
        if align > 1 and off % align:
            k = align - off % align
            pn = f"__pad.{pad_i}"; pad_i += 1
            entries[pn] = {"dtype": "U8", "shape": [k], "data_offsets": [off, off + k]}
            off += k
        entries[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + nb]}
        order.append(name)
        off += nb
    hdr = dict(entries)
    if metadata:
        hdr["__metadata__"] = {k: (v if isinstance(v, str) else json.dumps(v)) for k, v in metadata.items()}
    hj = json.dumps(hdr, separators=(",", ":")).encode()
    total = 8 + len(hj)
    hj += b" " * ((-total) % max(align, 8))
    base = 8 + len(hj)
    return struct.pack("<Q", len(hj)) + hj, {n: base + entries[n]["data_offsets"][0] for n in order}, base + off


class LazyFile:
    """a safetensors file written by offset (pwrite), committed atomically like st_io.write"""

    def __init__(self, path: Path, specs, metadata):
        self.path = Path(path)
        self.tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        head, self.off, self.size = st_layout(specs, metadata)
        self.spec = {n: (dt, list(sh)) for n, dt, sh in specs}
        self.fd = os.open(self.tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(self.fd, self.size)
        os.pwrite(self.fd, head, 0)
        self.filled: dict[str, int] = {n: 0 for n, _, _ in specs}

    def put(self, name: str, arr: np.ndarray, at: int = 0) -> None:
        b = np.ascontiguousarray(arr)
        mv = memoryview(b).cast("B")
        o = self.off[name] + at
        while len(mv):
            n = os.pwrite(self.fd, mv, o)
            mv, o = mv[n:], o + n
        self.filled[name] += b.nbytes

    def commit(self) -> None:
        bad = {n: (self.filled[n], int(np.prod(sh)) * np.dtype(st_io.DT[dt]).itemsize)
               for n, (dt, sh) in self.spec.items()
               if self.filled[n] != int(np.prod(sh)) * np.dtype(st_io.DT[dt]).itemsize}
        if bad:
            raise SystemExit(f"{self.path.name}: tensors not fully written: {list(bad.items())[:4]}")
        os.fsync(self.fd)
        os.close(self.fd)
        os.replace(self.tmp, self.path)


# ----------------------------------------------------------------------------- one layer
_IMP = None
_LEVELS = None
_EMIT_D2 = True


def _work(task):
    """worker: (tensor name, stacked index, L, e, proj, part, qt, rsl, csl) -> (name, index, bytes, src)"""
    name, j, L, e, proj, part, qt, rsl, csl = task
    t0 = time.time()
    b, src = Q.quant_part(L, e, proj, part, qt, rsl, csl, _IMP, _LEVELS, d2=_EMIT_D2)
    return name, j, b, src, time.time() - t0


def _init(L, levels, emit_d2):
    """spawned worker (cuda backend: the parent holds a CUDA context, so no fork)"""
    global _IMP, _LEVELS, _EMIT_D2
    _IMP, _LEVELS, _EMIT_D2 = Q.importance(L), levels, emit_d2


def _pack(task):
    name, j, blocks, fmt, rows, cols, emit_d2, src = task
    b = DC.ggml_to_d2(blocks[None], fmt, rows, cols, verify=True)[0] if emit_d2 else blocks
    return name, j, b, src, 0.0


def tensor_specs(L: int, pools: list[tuple[str, list[int]]], emit_d2: bool):
    """-> (specs [(name, dtype, stored shape, meta)], tasks, pools json, slot order)"""
    base = f"layers.{L}.ffn.experts."
    specs, tasks, pj, slots, lo = [], [], [], [], 0
    for i, (lv, ids) in enumerate(pools):
        n = len(ids)
        s = Q.LEVELS[lv]
        src = {}
        for proj, part, qt, rows, cols, rsl, csl in Q.parts(lv):
            key = proj + (".lo" if part == "lo" else "")
            stem = f"{base}p{i}.{proj}" + (".lo" if part == "lo" else "")
            logical = [n, rows, cols]
            if qt == "MXFP4_SRC":
                specs.append((stem + ".weight", "U8", [n, rows, cols // 2], {"qtype": qt, "shape": logical}))
                specs.append((stem + ".scale", "F8_E8M0", [n, rows, cols // 32], {"qtype": qt, "shape": [n, rows, cols // 32]}))
                src[key] = {"t": stem + ".weight", "first": 0}
                src[key + "s"] = {"t": stem + ".scale", "first": 0}
                for j, e in enumerate(ids):
                    tasks.append(("mx", stem, j, L, e, proj))
                continue
            if qt in Q.KQ_BB:
                nm, st = stem + ".qweight", [n, rows, Q.part_bytes(qt, 1, cols)]
                meta = {"qtype": qt, "shape": logical}
            elif emit_d2:
                nm, st = stem + ".d2", [n, Q.part_bytes(qt, rows, cols)]
                meta = {"qtype": qt, "shape": logical, "src": stem + ".qweight", "src_qtype": IQ_QT[qt]}
            else:
                nm, st = stem + ".qweight", [n, rows, (cols // Q.QK) * Q.D2_SB[qt]]
                meta = {"qtype": IQ_QT[qt], "shape": logical}
            specs.append((nm, "U8", st, meta))
            src[key] = {"t": nm, "first": 0}
            for j, e in enumerate(ids):
                tasks.append((nm, j, L, e, proj, part, qt, rsl, csl))
        p = {"lo": lo, "hi": lo + n, "q13": s["q13"], "q2": s["q2"], "src": src, "level": lv, "teacher": ids}
        if "split" in s:
            p.update(split13=s["split"], lo13=s["lo"], split2=s["split"], lo2=s["lo"])
        if not emit_d2:                         # converter input: IQ pool qtypes are the ggml names until convert
            for k in ("q13", "q2", "lo13", "lo2"):
                if p.get(k) in IQ_QT:
                    p[k] = IQ_QT[p[k]]
        pj.append(p)
        slots += ids
        lo += n
    return specs, tasks, {"n_slots": lo, "pools": pj}, slots


def require_src_master() -> None:
    """src mode: the experts / gates (d2_ref.MASTER, V41_D2_MASTER) and the dense tensors (V41_SRC) must be one checkpoint."""
    from ops.lib import env
    if DENSE_FROM == "src" and Path(R.MASTER).resolve() != Path(env.SRC).resolve():
        raise SystemExit(f"S5_DENSE_FROM=src: V41_D2_MASTER {R.MASTER} != V41_SRC {env.SRC} (set both to the same checkpoint)")


def layer_dense(L: int) -> tuple[list[tuple[str, str, list[int], object]], list[tuple[str, str, np.ndarray]]]:
    """-> (dense [(name, dtype, shape, array-or-getter)] in file order, gate [(name, dtype, the teacher's 384 rows)])"""
    wm = json.load(open(R.MASTER / "model.safetensors.index.json"))["weight_map"]
    gate = []
    if DENSE_FROM == "src":
        require_src_master()
        from ops import s07_quant as S7
        dl, gd = S7.thor_layer_parts(L)
        dense = [(n, dt, list(np.shape(a)), a) for n, dt, a in dl]
        for t in ("weight", "bias", "bias_vl"):
            n, dt, a = gd[t]
            full = np.asarray(R.STReader(R.MASTER / wm[n]).get(n))
            if full.tobytes() != np.asarray(a).tobytes():
                raise SystemExit(f"{n}: source shard rows != d2_ref.MASTER rows (refusing)")
            gate.append((n, dt, full))
        return dense, gate
    # dense: every A192 layer tensor except its gate rows and routed experts
    ard = st_io.Reader(A192 / TF.layer_file(L))
    dense = [(n, ard.dtype(n), list(ard.h[n]["shape"]), (lambda n=n: ard.get(n)))
             for n in sorted(ard.names(), key=ard.offset) if ".ffn.experts." not in n and ".ffn.gate." not in n]
    # gate: the teacher's 384 rows; A192's rows must be the teacher's rows at A192's keep-set
    kA, _ = keepset.load(WORK / "s04" / "keepset.json")
    for t in ("weight", "bias", "bias_vl"):
        n = f"layers.{L}.ffn.gate.{t}"
        full = np.asarray(R.STReader(R.MASTER / wm[n]).get(n))
        if not np.array_equal(full[kA[str(L)]], np.asarray(ard.get(n))):
            raise SystemExit(f"{n}: A192's rows are not the teacher's rows at A192's keep-set (refusing)")
        gate.append((n, ard.dtype(n), full))
    return dense, gate


def write_layer(L: int, lay: dict, out: Path, emit_d2: bool, workers: int, levels: dict, log, iq2: str = "numpy",
                reuse: Path | None = None) -> dict:
    global _IMP, _LEVELS, _EMIT_D2
    pools = layer_pools(lay)
    specs, tasks, pj, slots = tensor_specs(L, pools, emit_d2)
    fname = TF.layer_file(L)
    dense, gate = layer_dense(L)
    so = np.full(E_ALL, -1, np.int32)
    so[np.asarray(slots)] = np.arange(len(slots), dtype=np.int32)
    allspecs = [(n, dt, sh) for n, dt, sh, _ in dense]
    allspecs += [(n, dt, list(arr.shape)) for n, dt, arr in gate]
    allspecs += [(f"layers.{L}.ffn.gate.slot_of", "I32", [E_ALL])]
    allspecs += [(n, dt, st) for n, dt, st, _ in specs]
    lf = LazyFile(out / fname, allspecs, {"format": TF.FORMAT, "layer": str(L), "s5": WRITER, "emit": "d2" if emit_d2 else "ggml"})
    for n, _, _, a in dense:
        lf.put(n, np.asarray(a() if callable(a) else a))
    for n, _, arr in gate:
        lf.put(n, arr)
    lf.put(f"layers.{L}.ffn.gate.slot_of", so)
    stride = {n: int(np.prod(st[1:])) for n, _, st, _ in specs}
    srcs: dict[str, dict] = {}
    # MXFP4: master bytes verbatim (main process, I/O only)
    qt_tasks = []
    for t in tasks:
        if t[0] == "mx":
            _, stem, j, L_, e, proj = t
            w, s = Q.master_raw(L_, e, proj)
            lf.put(stem + ".weight", w, j * stride[stem + ".weight"])
            lf.put(stem + ".scale", s, j * stride[stem + ".scale"])
            srcs.setdefault("master", {"n": 0, "s": 0.0})["n"] += 1
        else:
            qt_tasks.append(t)
    if reuse is not None:
        qt_tasks = reuse_parts(L, lay, reuse, fname, qt_tasks, stride, lf, srcs, emit_d2, levels)
    _IMP = imp = Q.importance(L)
    _LEVELS, _EMIT_D2 = levels, emit_d2
    t0 = time.time()
    done = 0
    ctx = mp.get_context("fork" if iq2 == "numpy" else "spawn")
    dev_tasks = [] if iq2 == "numpy" else [t for t in qt_tasks if t[6] in ("D2_IQ2_XXS", "D2_IQ2_XS")]
    qt_tasks = [t for t in qt_tasks if t not in dev_tasks]
    # longest first: IQ2 python tasks dominate, so the pool drains evenly
    order = sorted(qt_tasks, key=lambda t: {"D2_IQ2_XXS": 0, "D2_IQ2_XS": 0, "D2_IQ1_M": 1}.get(t[6], 2))
    def results(pool):
        it = pool.imap_unordered(_work, order)
        if dev_tasks:                                      # IQ2 search on the device, packing + round trip in the pool
            from ops.s5 import quant_torch as QT
            pend = []
            for name, j, L_, e, proj, part, qt, rsl, csl in dev_tasks:
                W = Q.master_f32(L_, e, proj)[rsl, csl]
                f = Q.D2_FMT[qt]
                c = QT.quantize_iq2_t(W, f, levels[f], Q.NSIG[f], (imp["mid"][e] if proj == "w2" else imp["in"][e])[csl], iq2)
                pend.append(pool.apply_async(_pack, ((name, j, R.to_ggml_blocks(c).reshape(W.shape[0], -1), f, *W.shape, emit_d2, f"torch_{iq2}_{f}"),)))
                while len(pend) > 2 * max(1, workers):
                    yield pend.pop(0).get()
            for r in pend:
                yield r.get()
        yield from it

    with ctx.Pool(max(1, workers), **({} if iq2 == "numpy" else {"initializer": _init, "initargs": (L, levels, emit_d2)})) as pool:
        for name, j, b, src, dt in results(pool):
            exp = stride[name]
            if b.nbytes != exp:
                raise SystemExit(f"{name}[{j}]: {b.nbytes} B != stride {exp}")
            lf.put(name, b, j * exp)
            s = srcs.setdefault(src, {"n": 0, "s": 0.0})
            s["n"] += 1
            s["s"] += dt
            done += 1
            if done % max(1, len(order) // 10) == 0:
                log(f"L{L}: {done}/{len(order)} parts, {time.time() - t0:.0f} s")
    lf.commit()
    meta = {n: m for n, _, _, m in specs}
    tensors = {}
    for n, dt, sh in allspecs:
        m = meta.get(n, {})
        tensors[n] = {"file": fname, "dtype": dt, "qtype": m.get("qtype"), "stored_shape": sh,
                      "shape": m.get("shape", sh), **{k: v for k, v in m.items() if k in ("src", "src_qtype")}}
    return {"file": fname, "tensors": tensors, "pools": pj, "slots": slots, "sources": srcs,
            "levels": {lv: len(ids) for lv, ids in pools}, "seconds": time.time() - t0}


def reuse_parts(L, lay, reuse: Path, fname, qt_tasks, stride, lf, srcs, emit_d2, levels):
    """Patch build (lever 2): every part of an expert whose level is the SAME in the reuse build is copied byte for
    byte from that build's pool (no re-quantization); the rest is returned to be quantized as usual.
    Requires the reuse build to be a complete d2 build with identical D2 levels."""
    rm = json.load(open(reuse / "thor.json"))
    if not emit_d2 or rm["s5"]["emit"] != "d2":
        raise SystemExit("--reuse-from needs --emit d2 and a d2 reuse build")
    for k in ("iq2_xxs", "iq2_xs"):
        if [float(x) for x in rm["d2"]["levels"][k]] != [float(x) for x in levels[k]]:
            raise SystemExit(f"reuse build D2 levels {k} differ: refusing")
    where = {}
    for p in rm["pools"][str(L)]["pools"]:
        for j, e in enumerate(p["teacher"]):
            where[int(e)] = (p, j)
    rd = st_io.Reader(reuse / fname)
    rest = []
    for t in qt_tasks:
        name, j, _L, e, proj, part = t[:6]
        hit = where.get(int(e))
        if hit is None or Q.level_name(hit[0]["level"]) != Q.level_name(lay[str(e)]):
            rest.append(t)
            continue
        p, jo = hit
        key = proj + (".lo" if part == "lo" else "")
        b = np.ascontiguousarray(rd.get(p["src"][key]["t"])[jo])
        if b.nbytes != stride[name]:
            raise SystemExit(f"reuse {name}[{j}] <- {p['src'][key]['t']}[{jo}]: {b.nbytes} B != stride {stride[name]}")
        lf.put(name, b, j * stride[name])
        s = srcs.setdefault("reuse", {"n": 0, "s": 0.0})
        s["n"] += 1
    return rest


# ----------------------------------------------------------------------------- write
def cmd_write(a) -> None:
    plan = load_plan(Path(a.plan))
    out = Path(a.out)
    layers = sorted(int(L) for L in plan["layers"]) if not a.layers else a.layers
    full = layers == list(range(N_LAYERS))
    only = a.only                     # 1214 sweep: write just these layers of the (full) recipe, no finalize
    emit_d2 = a.emit == "d2"
    levels = R.chosen_levels()
    keep = {str(L): sorted(int(e) for e in plan["layers"][str(L)]) for L in layers}
    fp = keepset.fingerprint(keep)
    if DENSE_FROM == "src":
        require_src_master()
        from ops import s07_quant as S7
        from ops.lib import env as _env
        am = {"source_revision": _env.REVISION, "engram_tables": S7.engram_tables()}
    else:
        am = json.load(open(A192 / "thor.json"))
    ks = [len(keep[str(L)]) for L in layers]
    meta = {"keepset_sha256": fp, "n_routed_experts": max(ks), "arm": "S5", "source_revision": am.get("source_revision"),
            "heal": {"gains": {}, "folded_into": "none: S5 v1 is unhealed (S6 recovery is a separate gate)"},
            "protected": [], "engram_tables": am.get("engram_tables"),
            "s5": {"writer": WRITER, "plan": str(a.plan), "plan_sha256": plan["sha256"], "emit": a.emit,
                   "layers": layers, "full": full, "k_per_layer": {str(L): k for L, k in zip(layers, ks)},
                   "quantizer": {"iq2_backend": a.iq2, "nsig": Q.NSIG, "iq1_m": "ggml C (llama.cpp build-thor libggml-base)",
                                 "kquant": "POOL384 GPTQ bytes when the pool type matches the projection, else ggml imatrix RTN",
                                 "importance": "s03 x2 + S1 g2 (toolcall, multilingual x2), shrink n0=5120",
                                 "rung_split": Q.RUNG_SPLIT, "rung_neuron_order": "as stored (no permutation)"}},
            "d2": {"levels": {"iq2_xxs": list(levels["iq2_xxs"]), "iq2_xs": list(levels["iq2_xs"])}}}
    if a.reuse_from:
        meta["s5"]["reuse_from"] = str(a.reuse_from)
    if DENSE_FROM == "src":
        meta["s5"]["dense_from"] = "source shards (s07_quant.thor_layer_parts)"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "thor.json").exists() and json.load(open(out / "thor.json")).get("complete"):
        print(f"[s5] {out} already complete")
        return
    if (out / "thor.json").exists():      # resume: per-layer `sources` is written during the run, not part of the recipe
        old_src = json.load(open(out / "thor.json")).get("s5", {}).get("sources")
        if old_src is not None:
            meta["s5"]["sources"] = old_src
    b = TF.Build(out, create=True, **meta)
    log = lambda m: print(f"[s5] {time.strftime('%H:%M:%S')} {m}", flush=True)
    keepset.save(out / "keepset.json", keep, source="s5 plan " + plan["sha256"][:16])
    for L in (only if only else layers):
        if only and L not in layers:
            raise SystemExit(f"--only {L}: not a layer of the plan")
        f = TF.layer_file(L)
        b = TF.Build(out)
        if b.has(f) and str(L) in b.m.get("pools", {}):
            log(f"L{L}: present, skipped")
            continue
        r = write_layer(L, plan["layers"][str(L)], out, emit_d2, a.workers, levels, log, a.iq2,
                        Path(a.reuse_from) if a.reuse_from else None)
        b = TF.Build(out)
        for n in [n for n, t in b.m["tensors"].items() if t["file"] == f]:
            del b.m["tensors"][n]
        b.m["tensors"].update(r["tensors"])
        b.m["files"][f] = {"bytes": (out / f).stat().st_size, "sha256": sha256_file(out / f)}
        b.m.setdefault("pools", {})[str(L)] = r["pools"]
        b.m.setdefault("alloc", {})[str(L)] = {"w13": "POOLS", "w2": "POOLS", "levels": r["levels"]}
        b.m["s5"].setdefault("sources", {})[str(L)] = r["sources"]
        b.save()
        log(f"L{L}: K={len(r['slots'])} pools {[(p['level'], p['hi'] - p['lo']) for p in r['pools']['pools']]} "
            f"{(out / f).stat().st_size / 2**30:.2f} GiB in {r['seconds']:.0f} s; sources {r['sources']}")
    if only:
        log(f"--only {only}: written; finalize with the same write command without --only")
        return
    b = TF.Build(out)
    missing = [L for L in layers if not (b.has(TF.layer_file(L)) and str(L) in b.m.get("pools", {}))]
    if missing:
        raise SystemExit(f"layers missing after write: {missing}")
    if emit_d2:
        tf = "d2-tables.safetensors"
        items = DC.table_items(levels)
        st_io.write(out / tf, items, metadata={"format": TF.FORMAT, "d2": DC.VERSION, "s5": WRITER})
        b.m["files"][tf] = {"bytes": (out / tf).stat().st_size, "sha256": sha256_file(out / tf)}
        for k, _, arr in items:
            b.m["tensors"][k] = {"file": tf, "dtype": "U8" if k.startswith("d2.table") else "F32", "qtype": None,
                                 "stored_shape": list(arr.shape), "shape": list(arr.shape)}
        b.m["d2"].update(converter=DC.VERSION, tables=tf, writer=WRITER)
    if full and not a.no_globals:
        gdir = A192 if DENSE_FROM == "a192" else GLOBALS_DIR
        gm = json.load(open(gdir / "thor.json"))
        if DENSE_FROM == "src" and (not gm.get("complete") or gm.get("source_revision") != am["source_revision"]):
            raise SystemExit(f"{gdir}: globals not complete or not revision {am['source_revision']} (s07_quant.py globals --out)")
        for f in GLOBAL_FILES:
            if f not in gm["files"]:
                if DENSE_FROM == "src":
                    raise SystemExit(f"{gdir}: {f} missing")
                continue
            if not (out / f).exists():
                try:
                    os.link(gdir / f, out / f)
                except OSError:                    # other filesystem (patch build on the Seagate): symlink
                    os.symlink(gdir / f, out / f)
            for n, t in gm["tensors"].items():
                if t["file"] == f:
                    b.m["tensors"][n] = dict(t)
            b.m["files"][f] = dict(gm["files"][f])
        for f in ("tokenizer.json", "tokenizer_config.json"):
            if (gdir / f).exists() and not (out / f).exists():
                shutil.copyfile(gdir / f, out / f)
    b.m["expert_bytes"] = int(b.expert_bytes())
    nk = sum(ks)
    b.m["expert_bpw"] = b.m["expert_bytes"] * 8 / (nk * 3 * Q.DIM * Q.INTER)
    if not full:
        b.m["s5"]["test_build"] = f"layers {layers} only: not servable as a model, loader-check input"
    bad = b.verify()
    if bad:
        raise SystemExit(f"sha256 mismatch after write: {bad}")
    b.m["complete"] = True
    b.save()
    log(f"wrote {out}: keep-set {fp[:16]}, experts {b.m['expert_bytes']:,} B ({b.m['expert_bpw']:.4f} bpw), "
        f"files {b.stored_bytes():,} B")


# ----------------------------------------------------------------------------- engine-loader mirror
D2_TAB_BYTES = {"iq2_xxs": 32768, "iq2_xs": 65536, "iq1_m": 32768}    # v41k::d2_tab_bytes_of (header-checked below)
LOADER = REPO / "cuda" / "src" / "v41_model.cu"


def check_build(build: Path, keep_path: Path | None, sample: int, ggml_src: Path | None, log,
                layers: list[int] | None = None, partial: bool = False, master: bool = True) -> list[str]:
    """CPU mirror of the loader path for a pooled build. Returns a list of failures (empty = PASS).
    1214 sweep: layers = check only these layers; partial = the build is still being written (no complete flag, no
    D2 tables yet); master=False skips every comparison that reads the source shards (dense / gate equality and the
    sampled-slot semantic check), for the final check after the streamed shards were deleted."""
    fails: list[str] = []
    F = lambda m: fails.append(m)
    m = json.load(open(build / "thor.json"))
    # Store: format / complete; consumer obligations 1-4
    if m.get("format") != "thor-v1":
        F("format != thor-v1")
    if m.get("complete") is not True and not partial:
        F("complete != true")
    known = {None, "Q2_K", "Q3_K", "Q4_K", "MXFP4_SRC", "KT2", "KT3", "D2_IQ2_XXS", "D2_IQ2_XS", "D2_IQ1_M"}
    unk = sorted({str(t.get("qtype")) for t in m["tensors"].values() if t.get("qtype") not in known})
    if unk:
        F(f"unknown qtypes in the final build: {unk}")
    if keep_path:
        _, fp = keepset.load(keep_path)
        if fp != m.get("keepset_sha256"):
            F(f"keepset mismatch {fp[:16]} != {str(m.get('keepset_sha256'))[:16]}")
    bad = [f for f, r in m["files"].items() if not (build / f).exists() or sha256_file(build / f) != r["sha256"]]
    if bad:
        F(f"file sha256 mismatch: {bad}")
    # every tensor the manifest lists exists in its file with the listed dtype / stored shape; alignment
    T: dict[str, dict] = {}
    for f in m["files"]:
        if not f.endswith(".safetensors"):
            continue
        h, base = st_io.header(build / f)
        h.pop("__metadata__", None)
        for n, e in h.items():
            if n.startswith("__pad."):
                continue
            off = base + e["data_offsets"][0]
            if off % 256:
                F(f"{f}:{n} starts at {off}, not 256-byte aligned")
            T[n] = {"dtype": e["dtype"], "shape": e["shape"], "nbytes": e["data_offsets"][1] - e["data_offsets"][0], "file": f}
    for n, t in m["tensors"].items():
        if n not in T:
            F(f"manifest tensor {n} missing from {t['file']}")
        elif T[n]["dtype"] != t["dtype"] or list(T[n]["shape"]) != list(t["stored_shape"]):
            F(f"{n}: header {T[n]['dtype']} {T[n]['shape']} != manifest {t['dtype']} {t['stored_shape']}")
    # load_model: pools from thor.json
    pools_all = m.get("pools") or {}
    if not pools_all:
        F("thor.json has no pools")
    src = open(LOADER).read()
    if "static constexpr int MAX_POOLS = 8;" not in open(REPO / "cuda" / "include" / "v41_kernels.h").read():
        F("MAX_POOLS in v41_kernels.h is no longer 8: update this mirror")
    for needle in ('spec.at("n_slots")', '"pools: ranges must tile [0, n_slots) in order"', "ffn.gate.slot_of",
                   'tens(std::string(nm[j]) + "s")', "s13 % 256 || s13 >= MOE_INTER"):
        if needle not in src:
            F(f"loader source changed (missing {needle!r}): re-audit this mirror against {LOADER.name}")
    levels = {"iq2_xxs": tuple(m["d2"]["levels"]["iq2_xxs"]), "iq2_xs": tuple(m["d2"]["levels"]["iq2_xs"]), "iq1_m": None}
    d2_used = set()
    for Ls, spec in sorted(pools_all.items(), key=lambda kv: int(kv[0])):
        L = int(Ls)
        if layers is not None and L not in layers:
            continue
        p = f"layers.{L}."
        S = int(spec["n_slots"])
        pools = spec["pools"]
        if not 0 < S <= 512:
            F(f"L{L}: n_slots {S} out of range")
        if len(pools) > MAX_POOLS:
            F(f"L{L}: {len(pools)} pools > MAX_POOLS")
        cover = 0
        for P in pools:
            lo, hi = int(P["lo"]), int(P["hi"])
            if lo != cover or hi <= lo or hi > S:
                F(f"L{L}: pools must tile [0, n_slots) in order ({lo}, {hi}, cover {cover})")
            cover = hi
            s13, s2 = int(P.get("split13", 0)), int(P.get("split2", 0))

            def tens(k):
                if k not in P["src"]:
                    F(f"L{L} pool [{lo},{hi}) lacks src.{k}")
                    return None, 0
                nm, first = P["src"][k]["t"], int(P["src"][k].get("first", 0))
                if nm not in T:
                    F(f"L{L}: weight not found: {nm}")
                    return None, 0
                if not T[nm]["shape"] or first < 0 or first + (hi - lo) > T[nm]["shape"][0]:
                    F(f"L{L}: {nm} has too few stacked experts")
                return T[nm], first

            def bind(j, q, rows, K, lo_part):
                k = ("w1", "w3", "w2")[j] + (".lo" if lo_part else "")
                t, _ = tens(k)
                if t is None:
                    return
                stride = t["nbytes"] // t["shape"][0]
                if q in Q.D2_SB:
                    d2_used.add(Q.D2_FMT[q])
                    if stride != Q.part_bytes(q, rows, K) or stride % 16:
                        F(f"L{L} {k}: D2 bytes per expert {stride} != {q} {rows}x{K}")
                elif q in Q.KQ_BB:
                    if stride != rows * (K // 256) * Q.KQ_BB[q] or rows % 16 or K % 256 or stride % 16:
                        F(f"L{L} {k}: row bytes {stride} do not match {q} {rows}x{K}")
                elif q == "MXFP4_SRC":
                    if stride != rows * K // 2:
                        F(f"L{L} {k}: MXFP4_SRC shape mismatch")
                    sc, _ = tens(("w1", "w3", "w2")[j] + "s")
                    if sc is not None and sc["nbytes"] // sc["shape"][0] != rows * K // 32:
                        F(f"L{L} {k}s: MXFP4 scale stride mismatch")
                else:
                    F(f"L{L} {k}: unknown pool qtype {q!r}")

            q13, q2 = P["q13"], P["q2"]
            for q in (q13, q2):
                if q not in Q.KQ_BB and q not in Q.D2_SB and q != "MXFP4_SRC":
                    F(f"L{L}: unknown qtype {q!r}")
            if s13 > 0:
                if q13 not in Q.KQ_BB or s13 % 256 or s13 >= Q.INTER or P.get("lo13") not in Q.D2_SB:
                    F(f"L{L}: bad gate|up rung {P}")
                else:
                    d2_used.add(Q.D2_FMT[P["lo13"]])
                    bind(0, q13, s13, Q.DIM, False); bind(1, q13, s13, Q.DIM, False)
                    bind(0, P["lo13"], Q.INTER - s13, Q.DIM, True); bind(1, P["lo13"], Q.INTER - s13, Q.DIM, True)
            else:
                bind(0, q13, Q.INTER, Q.DIM, False); bind(1, q13, Q.INTER, Q.DIM, False)
            if s2 > 0:
                if q2 not in Q.KQ_BB or s2 % 256 or s2 >= Q.INTER or P.get("lo2") not in Q.D2_SB:
                    F(f"L{L}: bad down rung {P}")
                else:
                    d2_used.add(Q.D2_FMT[P["lo2"]])
                    bind(2, q2, Q.DIM, s2, False); bind(2, P["lo2"], Q.DIM, Q.INTER - s2, True)
            else:
                bind(2, q2, Q.DIM, Q.INTER, False)
        if cover != S:
            F(f"L{L}: pools do not cover n_slots")
        # gate + resident mask (bind_layer)
        gw, gb = T.get(p + "ffn.gate.weight"), T.get(p + "ffn.gate.bias")
        if gw is None or gb is None:
            F(f"L{L}: gate weight / bias missing")
            continue
        rows_all = gw["shape"][0]
        if gw["dtype"] != "BF16" or gw["shape"] != [rows_all, Q.DIM] or gb["shape"] != [rows_all]:
            F(f"L{L}: gate shapes {gw['shape']} {gb['shape']}")
        so_t = T.get(p + "ffn.gate.slot_of")
        if so_t is None:
            if rows_all != S:
                F(f"L{L}: pooled layer: gate rows != n_slots and no ffn.gate.slot_of")
            continue
        if so_t["dtype"] != "I32" or so_t["nbytes"] != rows_all * 4:
            F(f"L{L}: ffn.gate.slot_of: expected I32 [gate rows]")
            continue
        so = np.asarray(st_io.Reader(build / so_t["file"]).get(p + "ffn.gate.slot_of"))
        res = so[so >= 0]
        if (res >= S).any() or len(set(res.tolist())) != len(res):
            F(f"L{L}: slot_of slots must be unique and < n_slots")
        if len(res) != S:
            F(f"L{L}: {len(res)} resident rows != n_slots {S}")
        # slot_of agrees with the pools' teacher lists, the keep-set and the manifest
        teach = [e for P in pools for e in P.get("teacher", [])]
        if teach and not all(int(so[e]) == s for s, e in enumerate(teach)):
            F(f"L{L}: slot_of does not map each pool's teacher ids to its slots")
        if keep_path:
            kk, _ = keepset.load(keep_path)
            if str(L) in kk and sorted(kk[str(L)]) != sorted(np.flatnonzero(so >= 0).tolist()):
                F(f"L{L}: resident rows != keep-set")
        # dense passthrough == A192 (src mode: == the source shard), gate == master, gate bias/weight dtypes
        brd = st_io.Reader(build / TF.layer_file(L))
        if not master:
            continue
        for n, _, _, a in layer_dense(L)[0]:
            if n not in T:
                F(f"L{L}: dense tensor {n} missing (bind_layer would throw)")
            elif not np.array_equal(np.asarray(a() if callable(a) else a), np.asarray(brd.get(n))):
                F(f"L{L}: dense tensor {n} differs from {'A192' if DENSE_FROM == 'a192' else 'the source shard'}")
        wm = json.load(open(R.MASTER / "model.safetensors.index.json"))["weight_map"]
        for t in ("weight", "bias", "bias_vl"):
            n = p + "ffn.gate." + t
            if not np.array_equal(np.asarray(R.STReader(R.MASTER / wm[n]).get(n)), np.asarray(brd.get(n))):
                F(f"L{L}: {n} != the teacher's 384 rows")
        # semantic: sampled slots dequantized vs their teacher expert in the master
        rng = np.random.default_rng(L)
        imp = Q.importance(L)
        picks = []
        for P in pools:
            ids = P.get("teacher", [])
            for j in sorted(rng.choice(len(ids), min(sample, len(ids)), replace=False).tolist()):
                picks.append((P, j, ids[j]))
        bound = {"MXFP4": 0.0, "Q3_K": 0.06, "Q2_K": 0.16, "T(Q3_K|IQ2_XXS)": 0.2, "IQ2_XS": 0.2,
                 "T(Q2_K|IQ1_M)": 0.3, "IQ2_XXS": 0.25, "IQ1_M": 0.4}
        for P, j, e in picks:
            lv = P["level"]
            errs, pool_eq = {}, []
            for proj in Q.PROJ:
                o, i = Q.SHAPE[proj]
                Wm = Q.master_f32(L, e, proj)
                A = (imp["mid"][e] if proj == "w2" else imp["in"][e]).astype(np.float64)
                Wd = np.zeros((o, i), np.float32)
                for pr, part, qt, rows, cols, rsl, csl in Q.parts(lv):
                    if pr != proj:
                        continue
                    k = proj + (".lo" if part == "lo" else "")
                    nm = P["src"][k]["t"]
                    first = int(P["src"][k].get("first", 0))
                    arr = np.asarray(brd.get(nm)[first + j])
                    if qt == "MXFP4_SRC":
                        sc = np.asarray(brd.get(P["src"][proj + "s"]["t"])[first + j])
                        Wd = R.mxfp4_dequant(arr, sc)
                    else:
                        pb = Q.pool_bytes(L, e, proj, qt) if not part and qt in Q.KQ_BB else None
                        if pb is not None:                  # GPTQ bytes: judged by identity (see docs/S5_GATES.md amendment)
                            pool_eq.append(np.array_equal(pb, arr))
                        Wd[rsl, csl] = Q.dequant_part(arr, qt, rows, cols, levels)
                d = (Wm - Wd).astype(np.float64)
                errs[proj] = float((d * d * A).sum() / max(float((Wm.astype(np.float64) ** 2 * A).sum()), 1e-30))
            worst = max(errs.values())
            ok = all(pool_eq) if len(pool_eq) == 3 else worst <= bound[lv] + (1e-12 if lv == "MXFP4" else 0)
            if len(pool_eq) == 3:                            # and still the right expert (a different expert scores ~2)
                ok = ok and worst < 0.5
            log(f"L{L} slot {P['lo'] + j} teacher {e} {lv}: eps " + " ".join(f"{k} {v:.4f}" for k, v in errs.items())
                + (f"  POOL384 bytes equal {all(pool_eq)}" if pool_eq else "")
                + ("" if ok else f"  FAIL (bound {bound[lv]} or pool identity)"))
            if not ok:
                F(f"L{L} slot {P['lo'] + j} (teacher {e}, {lv}): eps {worst:.4f}, bound {bound[lv]}, pool identity {pool_eq}: wrong expert or bad bytes")
    # D2 tables: present, sized as the kernel expects, equal to a rebuild at the recorded levels
    hdr = open(REPO / "cuda" / "kernels" / "v41" / "v41_d2_mma.cuh").read()
    for f in ([] if partial else sorted(d2_used)):
        n = f"d2.table.{f}"
        if n not in T:
            F(f"{n} missing")
            continue
        if T[n]["nbytes"] != D2_TAB_BYTES[f]:
            F(f"{n}: {T[n]['nbytes']} B != d2_tab_bytes_of {D2_TAB_BYTES[f]}")
        tab = np.asarray(st_io.Reader(build / T[n]["file"]).get(n))
        want = dict((k, v) for k, _, v in DC.table_items(levels))[n]
        if not np.array_equal(tab, want):
            F(f"{n}: differs from a rebuild at the recorded levels")
    if "d2_tab_bytes_of" not in hdr and "d2_tab_bytes_of" not in open(REPO / "cuda" / "include" / "v41_kernels.h").read():
        F("d2_tab_bytes_of not found: re-audit D2_TAB_BYTES")
    return fails


def cmd_check(a) -> None:
    log = lambda m: print(f"[check] {m}", flush=True)
    fails = check_build(Path(a.build), Path(a.keepset) if a.keepset else None, a.sample, None, log,
                        layers=a.layers, partial=a.partial, master=not a.no_master)
    for f in fails:
        print(f"FAIL: {f}")
    print(f"loader-mirror check of {a.build}: {'PASS' if not fails else f'FAIL ({len(fails)})'}")
    sys.exit(1 if fails else 0)


# ----------------------------------------------------------------------------- the CPU gate
def tensors_equal(b1: Path, b2: Path, log) -> list[str]:
    m1, m2 = json.load(open(b1 / "thor.json")), json.load(open(b2 / "thor.json"))
    diff = []
    if set(m1["tensors"]) != set(m2["tensors"]):
        diff.append(f"tensor sets differ: {sorted(set(m1['tensors']) ^ set(m2['tensors']))[:6]}")
    for n in sorted(set(m1["tensors"]) & set(m2["tensors"])):
        t1, t2 = m1["tensors"][n], m2["tensors"][n]
        for k in ("dtype", "qtype", "stored_shape", "shape"):
            if t1.get(k) != t2.get(k):
                diff.append(f"{n}: {k} {t1.get(k)} != {t2.get(k)}")
        a1 = np.asarray(st_io.Reader(b1 / t1["file"]).get(n))
        a2 = np.asarray(st_io.Reader(b2 / t2["file"]).get(n))
        if a1.tobytes() != a2.tobytes():
            diff.append(f"{n}: bytes differ")
    strip = lambda pj: json.loads(json.dumps(pj))
    if strip(m1.get("pools")) != strip(m2.get("pools")):
        diff.append("pools specs differ")
    log(f"byte equality {b1.name} vs {b2.name}: {len(m1['tensors'])} tensors, {len(diff)} differences")
    return diff


def cmd_gate(a) -> None:
    w = Path(a.work)
    w.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(f"[gate] {time.strftime('%H:%M:%S')} {m}", flush=True)
    py = sys.executable
    me = str(Path(__file__).resolve())
    conv = str(REPO / "cuda" / "tools" / "d2" / "d2_convert.py")
    res = {"layers": a.layers, "steps": {}}

    def run(tag, cmd):
        t0 = time.time()
        r = subprocess.run([py, "-I"] + cmd, capture_output=True, text=True)
        (w / f"{tag}.log").write_text(r.stdout + r.stderr)
        res["steps"][tag] = {"rc": r.returncode, "s": round(time.time() - t0, 1), "tail": (r.stdout + r.stderr).strip().splitlines()[-1:]}
        log(f"{tag}: rc {r.returncode} ({time.time() - t0:.0f} s) {res['steps'][tag]['tail']}")
        return r.returncode
    plan = w / "plan.json"
    run("testplan", [me, "testplan", "--out", str(plan), "--layers", *map(str, a.layers)])
    for emit in ("ggml", "d2"):
        d = w / f"B_{emit}"
        if d.exists() and not json.load(open(d / "thor.json")).get("complete"):
            shutil.rmtree(d)
        run(f"write_{emit}", [me, "write", "--plan", str(plan), "--out", str(d), "--emit", emit, "--workers", str(a.workers)])
    conv_dir = w / "B_conv"
    if conv_dir.exists():
        shutil.rmtree(conv_dir)
    run("convert", [conv, "convert", "--src", str(w / "B_ggml"), "--dst", str(conv_dir)])
    run("verify_conv", [conv, "verify", "--src", str(w / "B_ggml"), "--dst", str(conv_dir)])
    run("verify_direct", [conv, "verify", "--src", str(w / "B_ggml"), "--dst", str(w / "B_d2")])
    diff = tensors_equal(conv_dir, w / "B_d2", log)
    res["converter_vs_direct_differences"] = diff[:20]
    res["converter_vs_direct_equal"] = not diff
    fails = check_build(w / "B_d2", w / "B_d2" / "keepset.json", a.sample, w / "B_ggml", log)
    res["loader_mirror_failures"] = fails
    fails_conv = check_build(conv_dir, None, 0, None, log)
    res["loader_mirror_failures_converted"] = fails_conv
    ok = (all(s["rc"] == 0 for s in res["steps"].values()) and not diff and not fails and not fails_conv)
    res["verdict"] = "PASS" if ok else "FAIL"
    (w / "gate.json").write_text(json.dumps(res, indent=1))
    log(f"S5 writer CPU gate: {res['verdict']} -> {w / 'gate.json'}")
    sys.exit(0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan"); p.add_argument("--alloc", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("testplan"); p.add_argument("--out", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[5, 39]); p.add_argument("--seed", type=int, default=11)
    p = sp.add_parser("write"); p.add_argument("--plan", required=True); p.add_argument("--out", required=True)
    p.add_argument("--emit", choices=("d2", "ggml"), default="d2"); p.add_argument("--layers", type=int, nargs="*")
    p.add_argument("--workers", type=int, default=4); p.add_argument("--no-globals", action="store_true")
    p.add_argument("--reuse-from", help="patch build: copy unchanged-level expert parts from this complete d2 build")
    p.add_argument("--iq2", choices=("numpy", "cpu", "cuda"), default="numpy", help="IQ2 search backend (S2-lite uses cuda; the K288 build must match it)")
    p.add_argument("--only", type=int, nargs="*", help="1214 sweep: write only these layers of the full recipe; no finalize")
    p = sp.add_parser("check"); p.add_argument("--build", required=True); p.add_argument("--keepset")
    p.add_argument("--sample", type=int, default=1)
    p.add_argument("--layers", type=int, nargs="*", help="check only these layers")
    p.add_argument("--partial", action="store_true", help="build still being written: no complete flag / D2 tables yet")
    p.add_argument("--no-master", action="store_true", help="skip comparisons that read the source shards")
    p = sp.add_parser("gate"); p.add_argument("--work", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[5, 39]); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--sample", type=int, default=2)
    a = ap.parse_args()
    {"plan": cmd_plan, "testplan": cmd_testplan, "write": cmd_write, "check": cmd_check, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    main()
