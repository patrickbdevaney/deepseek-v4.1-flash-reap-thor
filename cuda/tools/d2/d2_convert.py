#!/usr/bin/env python3
"""D2 converter (integration item 1): ggml IQ blocks -> D2 tensors + one table blob per format.  python3 -I.

INPUT is a thor-v1 build directory whose routed-expert tensors carry ggml block bytes (U8 [n, out, row_bytes],
the thor-v1 `qweight` convention) with qtype IQ2_XXS / IQ2_XS / IQ1_M in thor.json. The blocks are ggml's
byte layout exactly; for the IQ2 types the MAGNITUDES they decode to are the build's D2 levels
(thor.json `d2.levels`, the levels the S5 quantizer searched with), not ggml's {8, 25, 43}. IQ1_M is ggml
IQ1_M bit for bit.

OUTPUT is a thor-v1 build: every IQ tensor `<base>.qweight` becomes `<base>.d2` U8 [n, d2_bytes] (qtype
D2_IQ2_XXS / D2_IQ2_XS / D2_IQ1_M, logical shape unchanged), every other tensor is copied byte for byte, a
pooled build's `pools` specs are rewritten to the converted names and D2 qtypes (S5 writer, --emit ggml), and
`d2-tables.safetensors` holds `d2.table.<fmt>` (the shared-memory table, U8) and `d2.levels.<fmt>` (F32 [3]).
The server uses the build's table, so a level change is a re-convert, not a server rebuild. Every tensor
starts 256-byte aligned (st_io; the 4-byte safetensors alignment trap), every per-expert D2 slice is a
multiple of 16 bytes (asserted), and every D2 plane of a slice starts 16-byte aligned (format property).

GATE (round trip, every expert): D2 -> codes -> ggml blocks must equal the input bytes; the converter
refuses to write a tensor otherwise.

Subcommands
  convert  --src BUILD --dst OUT [--levels-from-header]   transcode a build (round trip checked per expert)
  verify   --src BUILD --dst OUT                          re-check every expert of a converted build
  testbuild --out DIR [--layers ..] [--experts N]         real experts (MXFP4 master, s03 imatrix) quantized to
                                                          IQ2_XXS / IQ2_XS / IQ1_M blocks: a small source build
  golden   --dst OUT --out DIR [--per-layer N]            per (layer, format) gate_d2 golden dirs from a build
  sidecar  --build A192 --out DIR [--d2-layers L ..]      a V41_D2_SIDECAR dir (pools.json + 384-row gates + slot_of,
                                                          optional D2 / tier-rung slots) for the item 5 wiring test
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d2_ref as R  # noqa: E402

ROOT = HERE.parents[2]                                   # worktree root (ops/lib lives there)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


st_io = _load("st_io", ROOT / "ops" / "lib" / "st_io.py")

QT2F = {"IQ2_XXS": "iq2_xxs", "IQ2_XS": "iq2_xs", "IQ1_M": "iq1_m"}
D2QT = {v: "D2_" + k for k, v in QT2F.items()}          # fmt -> D2 qtype
VERSION = "d2-convert-1"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------ transcode
def ggml_to_d2(blocks: np.ndarray, fmt: str, out_f: int, in_f: int, verify: bool = True) -> np.ndarray:
    """stacked ggml blocks U8 [n, out, row_bytes] -> D2 U8 [n, d2_bytes]; round trip asserted per expert"""
    n = blocks.shape[0]
    nb = R.d2_bytes(fmt, out_f, in_f)
    assert blocks.shape[1:] == (out_f, in_f // R.QK * R.ROW_SB_BYTES[fmt]), (blocks.shape, fmt, out_f, in_f)
    assert nb % 16 == 0, f"{fmt} {out_f}x{in_f}: per-expert D2 bytes {nb} not a multiple of 16"
    out = np.empty((n, nb), np.uint8)
    for e in range(n):
        src = np.ascontiguousarray(blocks[e]).reshape(-1)
        c = R.from_ggml_blocks(src, fmt, out_f, in_f)
        d2 = R.d2_pack(c)
        assert d2.size == nb
        if verify:
            back = R.to_ggml_blocks(R.d2_unpack(d2, fmt, out_f, in_f)).reshape(-1)
            if not np.array_equal(back, src):
                raise SystemExit(f"round trip ggml -> D2 -> ggml FAILED on expert {e} ({fmt} {out_f}x{in_f}): "
                                 f"{int((back != src).sum())} bytes differ")
        out[e] = d2
    return out


def d2_to_ggml(d2: np.ndarray, fmt: str, out_f: int, in_f: int) -> np.ndarray:
    n = d2.shape[0]
    return np.stack([R.to_ggml_blocks(R.d2_unpack(np.ascontiguousarray(d2[e]), fmt, out_f, in_f))
                     .reshape(out_f, -1) for e in range(n)])


def table_items(levels: dict) -> list:
    grids = R.load_grids()
    items = []
    for fmt in R.FMTS:
        tab = R.d2_table(fmt, levels.get(fmt), grids).astype("<u4").view(np.uint8)
        items.append((f"d2.table.{fmt}", "U8", np.ascontiguousarray(tab)))
        lv = np.asarray(levels.get(fmt) or (0.0, 0.0, 0.0), np.float32)
        items.append((f"d2.levels.{fmt}", "F32", lv))
    return items


def shape_of(m: dict, name: str):
    t = m["tensors"][name]
    return t.get("shape") or t["stored_shape"]


# -------------------------------------------------------------------------------------------- convert
def build_levels(m: dict) -> dict:
    lv = (m.get("d2") or {}).get("levels")
    if not lv:
        raise SystemExit("source thor.json has no d2.levels: the IQ2 blocks' magnitudes are unknown (refusing)")
    return {"iq2_xxs": tuple(lv["iq2_xxs"]), "iq2_xs": tuple(lv["iq2_xs"]), "iq1_m": None}


def cmd_convert(a):
    src, dst = Path(a.src), Path(a.dst)
    m = json.load(open(src / "thor.json"))
    if m.get("format") != "thor-v1":
        raise SystemExit(f"{src}: not a thor-v1 build")
    levels = build_levels(m)
    dst.mkdir(parents=True, exist_ok=True)
    out_m = {k: v for k, v in m.items() if k not in ("files", "tensors")}
    out_m["files"], out_m["tensors"] = {}, {}
    by_file: dict[str, list[str]] = {}
    for n, t in m["tensors"].items():
        by_file.setdefault(t["file"], []).append(n)
    t0 = time.time()
    n_conv = 0
    for fname in sorted(m["files"]):
        rd = R.STReader(src / fname)
        items, meta = [], []
        for n in sorted(by_file.get(fname, []), key=lambda x: rd.h[x]["data_offsets"][0]):
            t = m["tensors"][n]
            arr = rd.get(n)
            qt = t.get("qtype")
            if qt in QT2F:
                fmt = QT2F[qt]
                shp = shape_of(m, n)
                d2 = ggml_to_d2(arr, fmt, int(shp[1]), int(shp[2]), verify=True)
                nn = n[: -len(".qweight")] + ".d2" if n.endswith(".qweight") else n + ".d2"
                items.append((nn, "U8", d2))
                meta.append((nn, {"dtype": "U8", "qtype": D2QT[fmt], "stored_shape": list(d2.shape), "shape": list(shp),
                                  "src": n, "src_qtype": qt}))
                n_conv += d2.shape[0]
            else:
                items.append((n, t["dtype"], np.asarray(arr)))
                meta.append((n, {k: v for k, v in t.items() if k != "file"}))
        st_io.write(dst / fname, items, metadata={"format": "thor-v1", "d2": VERSION})
        for nn, t in meta:
            out_m["tensors"][nn] = {"file": fname, **t}
        out_m["files"][fname] = {"bytes": (dst / fname).stat().st_size, "sha256": sha256_file(dst / fname)}
        print(f"{fname}: {len(items)} tensors, {time.time() - t0:.0f} s", flush=True)
    tf = "d2-tables.safetensors"
    st_io.write(dst / tf, table_items(levels), metadata={"format": "thor-v1", "d2": VERSION})
    out_m["files"][tf] = {"bytes": (dst / tf).stat().st_size, "sha256": sha256_file(dst / tf)}
    for k, _, arr in table_items(levels):
        out_m["tensors"][k] = {"file": tf, "dtype": "U8" if k.startswith("d2.table") else "F32", "qtype": None,
                               "stored_shape": list(arr.shape), "shape": list(arr.shape)}
    # pooled builds (S5 writer, --emit ggml): the pool specs name the converted tensors and the D2 qtypes
    ren = {t["src"]: n for n, t in out_m["tensors"].items() if t.get("src")}
    for spec in (out_m.get("pools") or {}).values():
        for P in spec["pools"]:
            for v in P["src"].values():
                v["t"] = ren.get(v["t"], v["t"])
            for k in ("q13", "q2", "lo13", "lo2"):
                if P.get(k) in QT2F:
                    P[k] = D2QT[QT2F[P[k]]]
            missing = [v["t"] for v in P["src"].values() if v["t"] not in out_m["tensors"]]
            if missing:
                raise SystemExit(f"pool spec names tensors that are not in the converted build: {missing[:4]}")
    out_m["d2"] = {**(m.get("d2") or {}), "converter": VERSION, "tables": tf,
                   "src_thor_json_sha256": sha256_file(src / "thor.json"),
                   "levels": {"iq2_xxs": list(levels["iq2_xxs"]), "iq2_xs": list(levels["iq2_xs"])}}
    (dst / "thor.json.tmp").write_text(json.dumps(out_m, indent=1))
    (dst / "thor.json.tmp").replace(dst / "thor.json")
    print(f"converted {n_conv} expert matrices, every round trip ggml -> D2 -> ggml bit-exact; wrote {dst}")


def cmd_verify(a):
    src, dst = Path(a.src), Path(a.dst)
    ms, md = json.load(open(src / "thor.json")), json.load(open(dst / "thor.json"))
    bad, n = 0, 0
    for name, t in md["tensors"].items():
        if not str(t.get("qtype") or "").startswith("D2_"):
            continue
        fmt = QT2F[t["src_qtype"]]
        shp = t["shape"]
        d2 = R.STReader(dst / t["file"]).get(name)
        g = R.STReader(src / ms["tensors"][t["src"]]["file"]).get(t["src"])
        for e in range(d2.shape[0]):
            back = R.to_ggml_blocks(R.d2_unpack(np.ascontiguousarray(d2[e]), fmt, shp[1], shp[2])).reshape(-1)
            bad += not np.array_equal(back, np.ascontiguousarray(g[e]).reshape(-1))
            n += 1
    # tables: the blob equals a fresh build from the recorded levels
    lv = build_levels(md)
    tr = R.STReader(dst / md["d2"]["tables"])
    for k, _, arr in table_items(lv):
        if not np.array_equal(tr.get(k), arr):
            print(f"{k}: differs from a rebuild at the recorded levels"); bad += 1
    print(f"verify: {n} expert matrices, {bad} round-trip / table failures -> {'PASS' if not bad else 'FAIL'}")
    sys.exit(1 if bad else 0)


# ---------------------------------------------------------------------------------------- test build
def cmd_testbuild(a):
    """Real experts quantized to the three IQ formats (python ggml-semantics quantizer, D2 levels, s03
    imatrix): pool tensors `layers.L.ffn.experts.<fmt>.wX.qweight` [n, out, row_bytes] per layer. A test
    input for the converter and the GPU gates, not a model build."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    grids = R.load_grids()
    levels = R.chosen_levels()
    rng = np.random.default_rng(a.seed)
    m = {"format": "thor-v1", "arm": "d2-test", "complete": True, "files": {}, "tensors": {},
         "d2": {"levels": {"iq2_xxs": list(levels["iq2_xxs"]), "iq2_xs": list(levels["iq2_xs"])}, "test_build": True}}
    t0 = time.time()
    for L in a.layers:
        a_in, a_mid, sal, ntok = R.bank_imatrix(L)
        ok = np.where(ntok >= 64)[0]
        experts = sorted(int(x) for x in rng.choice(ok, a.experts, replace=False))
        items, meta = [], []
        for fmt in R.FMTS:
            for proj in ("w1", "w3", "w2"):
                N, K = R.V41_SHAPES[proj]
                blocks = []
                for e in experts:
                    W = R.master_expert(L, e, proj)
                    if a.rows:
                        W = W[: a.rows]
                    A = ((a_mid if proj == "w2" else a_in)[e] + 1e-12).astype(np.float32)
                    if fmt == "iq1_m":
                        c = R.quantize_iq1m(W, grids, nsig=a.nsig, imat=A)
                    else:
                        c = R.quantize_iq2(W, fmt, levels[fmt], grids, nsig=a.nsig, imat=A)
                    blocks.append(R.to_ggml_blocks(c).reshape(W.shape[0], -1))
                arr = np.stack(blocks)
                qt = {v: k for k, v in QT2F.items()}[fmt]
                name = f"layers.{L}.ffn.experts.{fmt}.{proj}.qweight"
                items.append((name, "U8", arr))
                meta.append((name, {"dtype": "U8", "qtype": qt, "stored_shape": list(arr.shape),
                                    "shape": [len(experts), arr.shape[1], K], "teacher_ids": experts}))
                print(f"L{L} {fmt} {proj}: {arr.shape} {time.time() - t0:.0f} s", flush=True)
        fname = f"layer-{L:02d}.safetensors"
        st_io.write(out / fname, items, metadata={"format": "thor-v1", "d2": "testbuild"})
        for n, t in meta:
            m["tensors"][n] = {"file": fname, **t}
        m["files"][fname] = {"bytes": (out / fname).stat().st_size, "sha256": sha256_file(out / fname)}
    (out / "thor.json").write_text(json.dumps(m, indent=1))
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


def cmd_golden(a):
    """gate_d2 golden dirs (fmt.{w1,w3,w2}.d2.bin + .deq.f32 + fmt.table.bin) for sampled experts of a
    converted build: one dir per (layer, expert pick), the tables from the build's own blob."""
    dst, out = Path(a.dst), Path(a.out)
    md = json.load(open(dst / "thor.json"))
    lv = build_levels(md)
    grids = R.load_grids()
    tr = R.STReader(dst / md["d2"]["tables"])
    groups: dict[tuple, dict] = {}
    for name, t in md["tensors"].items():
        if not str(t.get("qtype") or "").startswith("D2_"):
            continue
        L = int(name.split(".")[1])
        proj = name.split(".")[-2]
        groups.setdefault((L, t["src_qtype"]), {})[proj] = (name, t)
    for (L, qt), projs in sorted(groups.items()):
        fmt = QT2F[qt]
        n = next(iter(projs.values()))[1]["stored_shape"][0]
        for e in list(range(n))[: a.per_layer]:
            d = out / f"L{L:02d}_e{e}"
            d.mkdir(parents=True, exist_ok=True)
            tr.get(f"d2.table.{fmt}").tofile(d / f"{fmt}.table.bin")
            for proj in ("w1", "w3", "w2"):
                name, t = projs[proj]
                shp = t["shape"]
                b = np.ascontiguousarray(R.STReader(dst / t["file"]).get(name)[e])
                b.tofile(d / f"{fmt}.{proj}.d2.bin")
                w = R.dequant_codes(R.d2_unpack(b, fmt, shp[1], shp[2]), lv[fmt], grids).astype(np.float32)
                w.tofile(d / f"{fmt}.{proj}.deq.f32")
            print(f"golden {d} ({fmt})", flush=True)


# -------------------------------------------------------------------------------------------- sidecar
KQ_ROW = {"Q2_K": 84, "Q3_K": 110}


def cmd_sidecar(a):
    """Item 5 wiring test without a 112 GB copy: a V41_D2_SIDECAR directory over a thor-v1 K-quant build (A192).
    Every layer gets the 384-row TEACHER gate (+ bias, bias_vl; asserted byte-equal to the build's rows at the
    keepset) and ffn.gate.slot_of (keep[i] -> slot i, the rest -1), and its experts split into --pools contiguous
    pools of the build's own stacked tensors. arm 1 (--d2-layers empty) must be md5-identical to the build.
    arm 2 (--d2-layers L..): the last 4 slots of those layers are replaced by the SAME teacher experts quantized
    to D2_IQ2_XXS / D2_IQ2_XS / D2_IQ1_M and one tier rung (w1/w3: build K-quant rows [0, R) + IQ1_M rest;
    w2: build K-quant columns [0, R) + IQ2_XXS rest), so every pool kind runs in the real graph."""
    build, out = Path(a.build), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "thor.json").exists():
        raise SystemExit(f"{out}: a sidecar must not carry thor.json (the Store would read it as a build)")
    bm = json.load(open(build / "thor.json"))
    keep = json.load(open(a.keepset))["keep"]
    wm = json.load(open(R.MASTER / "model.safetensors.index.json"))["weight_map"]
    grids = R.load_grids() if a.d2_layers else None
    levels = R.chosen_levels()
    E = bm["n_routed_experts"]
    pools_all, t0 = {}, time.time()
    for L in range(40):
        kl = [int(x) for x in keep[str(L)]]
        assert kl == sorted(kl) and len(kl) == E, f"L{L}: keepset rows must be ascending (tie order) and {E} long"
        bf = R.STReader(build / f"layer-{L:02d}.safetensors")
        items = []
        for t in ("weight", "bias", "bias_vl"):
            n = f"layers.{L}.ffn.gate.{t}"
            full = np.asarray(R.STReader(R.MASTER / wm[n]).get(n))
            own = np.asarray(bf.get(n))
            if not np.array_equal(full[kl], own):
                raise SystemExit(f"{n}: the build's rows are not the teacher's rows at the keepset (refusing)")
            items.append((n, bf.h[n]["dtype"], full))
        so = np.full(384, -1, np.int32); so[kl] = np.arange(E, dtype=np.int32)
        items.append((f"layers.{L}.ffn.gate.slot_of", "I32", so))
        qt = bm["alloc"][str(L)]
        q13, q2 = qt["w13"], qt["w2"]
        base = f"layers.{L}.ffn.experts."
        src_kq = lambda first: {k: {"t": base + k + ".qweight", "first": first} for k in ("w1", "w3", "w2")}
        n_kq = E - (4 if L in a.d2_layers else 0)
        cuts = [round(i * n_kq / a.pools) for i in range(a.pools + 1)]
        pl = [{"lo": cuts[i], "hi": cuts[i + 1], "q13": q13, "q2": q2, "src": src_kq(cuts[i])}
              for i in range(a.pools) if cuts[i + 1] > cuts[i]]
        if L in a.d2_layers:
            assert q13 == q2 and q13 in KQ_ROW, f"L{L}: arm 2 layers must be one K-quant ({qt})"
            a_in, a_mid, _, _ = R.bank_imatrix(L)
            Rr = a.rung_split
            def quant(W, fmt, A):
                c = (R.quantize_iq1m(W, grids, nsig=a.nsig, imat=A) if fmt == "iq1_m"
                     else R.quantize_iq2(W, fmt, levels[fmt], grids, nsig=a.nsig, imat=A))
                d2 = R.d2_pack(c)
                assert d2.size == R.d2_bytes(fmt, *W.shape) and d2.size % 16 == 0
                return d2
            for i, fmt in enumerate(R.FMTS):            # slots n_kq + 0..2: whole experts
                slot = n_kq + i; e = kl[slot]
                src = {}
                for proj in ("w1", "w3", "w2"):
                    W = R.master_expert(L, e, proj)
                    A = ((a_mid if proj == "w2" else a_in)[e] + 1e-12).astype(np.float32)
                    nm = f"{base}d2side.{fmt}.{proj}.d2"
                    items.append((nm, "U8", quant(W, fmt, A)[None]))
                    src[proj] = {"t": nm, "first": 0}
                    print(f"L{L} slot {slot} (teacher {e}) {fmt} {proj} {time.time() - t0:.0f} s", flush=True)
                pl.append({"lo": slot, "hi": slot + 1, "q13": D2QT[fmt], "q2": D2QT[fmt], "src": src})
            slot = n_kq + 3; e = kl[slot]                 # the rung
            rb = KQ_ROW[q13]
            src = {}
            for proj in ("w1", "w3"):
                kq = np.asarray(bf.get(base + proj + ".qweight")[slot])          # ggml order on disk [2304, 20 * rb]
                nm = f"{base}rung.{proj}.hi"
                items.append((nm, "U8", np.ascontiguousarray(kq[:Rr])[None])); src[proj] = {"t": nm, "first": 0}
                W = R.master_expert(L, e, proj)[Rr:]
                nm = f"{base}rung.{proj}.lo"
                items.append((nm, "U8", quant(W, "iq1_m", (a_in[e] + 1e-12).astype(np.float32))[None]))
                src[proj + ".lo"] = {"t": nm, "first": 0}
                print(f"L{L} slot {slot} rung {proj} {time.time() - t0:.0f} s", flush=True)
            kq = np.asarray(bf.get(base + "w2.qweight")[slot])                  # [5120, 9 * rb]
            nm = f"{base}rung.w2.hi"
            items.append((nm, "U8", np.ascontiguousarray(kq[:, : Rr // 256 * rb])[None])); src["w2"] = {"t": nm, "first": 0}
            W = R.master_expert(L, e, "w2")[:, Rr:]
            nm = f"{base}rung.w2.lo"
            items.append((nm, "U8", quant(np.ascontiguousarray(W), "iq2_xxs", (a_mid[e][Rr:] + 1e-12).astype(np.float32))[None]))
            src["w2.lo"] = {"t": nm, "first": 0}
            pl.append({"lo": slot, "hi": slot + 1, "q13": q13, "q2": q2, "split13": Rr, "lo13": "D2_IQ1_M",
                       "split2": Rr, "lo2": "D2_IQ2_XXS", "src": src, "teacher": e})
        pools_all[str(L)] = {"n_slots": E, "pools": pl}
        st_io.write(out / f"layer-{L:02d}.safetensors", items, metadata={"d2": "sidecar"})
        print(f"L{L}: {len(pl)} pools {[(p['lo'], p['hi'], p['q13']) for p in pl]}", flush=True)
    st_io.write(out / "d2-tables.safetensors", table_items({"iq2_xxs": levels["iq2_xxs"], "iq2_xs": levels["iq2_xs"]}),
                metadata={"d2": "sidecar"})
    (out / "pools.json").write_text(json.dumps(pools_all, indent=1))
    (out / "sidecar.json").write_text(json.dumps({"build": str(build), "keepset_sha256": bm["keepset_sha256"],
                                                  "d2_layers": a.d2_layers, "pools": a.pools, "nsig": a.nsig,
                                                  "rung_split": a.rung_split, "levels": {k: list(v) for k, v in levels.items() if v},
                                                  "converter": VERSION}, indent=1))
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("convert"); p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
    p = sp.add_parser("verify"); p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
    p = sp.add_parser("testbuild"); p.add_argument("--out", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[5, 35]); p.add_argument("--experts", type=int, default=2)
    p.add_argument("--rows", type=int, default=0); p.add_argument("--nsig", type=int, default=5)
    p.add_argument("--seed", type=int, default=3)
    p = sp.add_parser("golden"); p.add_argument("--dst", required=True); p.add_argument("--out", required=True)
    p.add_argument("--per-layer", type=int, default=1)
    p = sp.add_parser("sidecar"); p.add_argument("--build", required=True); p.add_argument("--out", required=True)
    p.add_argument("--keepset", default=str(Path.home() / "models/v41-work/s04/keepset.json"))
    p.add_argument("--pools", type=int, default=3); p.add_argument("--d2-layers", type=int, nargs="*", default=[])
    p.add_argument("--rung-split", type=int, default=768); p.add_argument("--nsig", type=int, default=1)
    a = ap.parse_args()
    {"convert": cmd_convert, "verify": cmd_verify, "testbuild": cmd_testbuild, "golden": cmd_golden,
     "sidecar": cmd_sidecar}[a.cmd](a)


if __name__ == "__main__":
    main()
