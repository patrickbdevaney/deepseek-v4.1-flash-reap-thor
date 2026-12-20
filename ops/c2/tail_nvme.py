#!/usr/bin/env python3
"""C2 lazy-fill: copy the Gate 0 tail384 experts (D2 IQ1_M, the 72 pruned experts per layer) from the Seagate to an
O_DIRECT-friendly NVMe layout the engine (cuda/src/v41_lazy.cpp) reads one record per fetch.

  build  [--src DIR] [--out DIR] [--layers 0,1,..]   resumable: a layer whose file + manifest sha exist is skipped
  check  [--out DIR]                                  headers, ids == complement of KU312 slot_of >= 0, sha256
  selftest                                            header pack/parse round trip on a fake layer (no model data)

File  <out>/L<LL>.v41tail : 4096 B header, then n records of REC = 3 x PART bytes (w1 | w3 | w2, the exact D2 bytes
of tail.w1/w3/w2[i] of the source), record i at 4096 + i*REC. REC = 7,741,440 = 1890 x 4096, so every record is an
aligned O_DIRECT read. Header (little endian): magic b"V41TAIL1", u32 version 1, u32 layer, u32 n, u32 part_bytes,
u64 rec_bytes, char[16] qtype, char[64] keepset sha256 hex, i32[n] teacher ids (gate rows), zero padding.
<out>/manifest.json: per layer bytes + sha256 + source file sha256 (from tail.json) + ids.
Runs on CPU only (systemd-run --scope -p MemoryMax=6G). Model inputs are read-only; nothing in the source is modified.
"""
from __future__ import annotations
import argparse, hashlib, json, os, struct, sys, time
from pathlib import Path
import numpy as np

W = Path.home() / "models" / "v41-work"
SRC = Path(os.environ.get("V41_TAIL_SRC", "tail384_src"))   # the build sweep's tail output
OUT = W / "c2" / "tail_nvme"
BUILD = W / "thor" / "KU312"
HDR = 4096
MAGIC = b"V41TAIL1"


def st_header(p: Path):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def pack_header(layer: int, ids: np.ndarray, part: int, qtype: str, ksha: str) -> bytes:
    n = len(ids)
    b = MAGIC + struct.pack("<IIIIQ", 1, layer, n, part, 3 * part) + qtype.encode().ljust(16, b"\0")[:16] \
        + ksha.encode().ljust(64, b"\0")[:64] + np.asarray(ids, "<i4").tobytes()
    if len(b) > HDR:
        raise ValueError("header too large")
    return b.ljust(HDR, b"\0")


def parse_header(b: bytes) -> dict:
    if b[:8] != MAGIC:
        raise ValueError("bad magic")
    ver, layer, n, part, rec = struct.unpack("<IIIIQ", b[8:32])
    qt = b[32:48].rstrip(b"\0").decode(); ks = b[48:112].rstrip(b"\0").decode()
    ids = np.frombuffer(b[112:112 + 4 * n], "<i4").copy()
    return {"version": ver, "layer": layer, "n": n, "part": part, "rec": rec, "qtype": qt, "keepset": ks, "ids": ids}


def resident_rows(L: int) -> np.ndarray:
    h, base = st_header(BUILD / f"layer-{L:02d}.safetensors")
    t = h[f"layers.{L}.ffn.gate.slot_of"]
    a, b = t["data_offsets"]
    with open(BUILD / f"layer-{L:02d}.safetensors", "rb") as f:
        f.seek(base + a); so = np.frombuffer(f.read(b - a), "<i4")
    return so


def build_layer(L: int, src: Path, out: Path, man: dict) -> None:
    f_src = src / f"L{L:02d}.safetensors"
    h, base = st_header(f_src)
    md = h["__metadata__"]
    if md["qtype"] != "D2_IQ1_M" or int(md["layer"]) != L:
        raise SystemExit(f"L{L}: unexpected source metadata {md}")
    n, part = h["tail.w1"]["shape"]
    for k in ("tail.w1", "tail.w3", "tail.w2"):
        if h[k]["shape"] != [n, part] or h[k]["dtype"] != "U8":
            raise SystemExit(f"L{L}: {k} shape {h[k]['shape']}")
    with open(f_src, "rb") as f:
        a, b = h["tail.teacher"]["data_offsets"]; f.seek(base + a); ids = np.frombuffer(f.read(b - a), "<i4").copy()
    so = resident_rows(L)
    comp = np.flatnonzero(so < 0)
    if not np.array_equal(np.sort(ids), comp) or len(ids) != n:
        raise SystemExit(f"L{L}: tail ids are not the complement of KU312 slot_of >= 0")
    rec = 3 * part
    if rec % 4096:
        raise SystemExit("record not 4 KiB aligned")
    dst = out / f"L{L:02d}.v41tail"; tmp = dst.with_suffix(".tmp")
    sha = hashlib.sha256()
    hdr = pack_header(L, ids, part, "D2_IQ1_M", md["keepset_sha256"])
    with open(f_src, "rb") as fs, open(tmp, "wb") as fo:
        fo.write(hdr); sha.update(hdr)
        for i in range(n):
            for k in ("tail.w1", "tail.w3", "tail.w2"):
                a = h[k]["data_offsets"][0] + i * part
                fs.seek(base + a); buf = fs.read(part)
                if len(buf) != part:
                    raise SystemExit(f"L{L} short read")
                fo.write(buf); sha.update(buf)
        fo.flush(); os.fsync(fo.fileno())
    os.replace(tmp, dst)
    os.chmod(dst, 0o444)
    man["layers"][str(L)] = {"bytes": dst.stat().st_size, "sha256": sha.hexdigest(), "n": int(n), "rec": rec,
                             "ids": ids.tolist(), "src": str(f_src)}


def cmd_build(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mp = out / "manifest.json"
    man = json.load(open(mp)) if mp.exists() else {"writer": "c2-tail-nvme-1", "src": str(a.src), "layers": {}}
    src_tail = json.load(open(Path(a.src) / "tail.json"))
    man["src_tail_json"] = {k: src_tail[k] for k in ("writer", "qtype", "keepset_sha256")}
    for L in [int(x) for x in a.layers.split(",")] if a.layers else range(40):
        if str(L) in man["layers"] and (out / f"L{L:02d}.v41tail").exists():
            continue
        t0 = time.time(); build_layer(L, Path(a.src), out, man)
        tmp = mp.with_suffix(".tmp"); json.dump(man, open(tmp, "w"), indent=1); os.replace(tmp, mp)
        print(f"[tail_nvme] L{L:02d} {man['layers'][str(L)]['bytes']} B in {time.time() - t0:.0f}s", flush=True)
    print("[tail_nvme] build done", flush=True)


def cmd_check(a):
    out = Path(a.out); man = json.load(open(out / "manifest.json")); bad = 0
    for L in range(40):
        e = man["layers"].get(str(L))
        p = out / f"L{L:02d}.v41tail"
        if not e or not p.exists():
            print(f"L{L}: missing"); bad += 1; continue
        with open(p, "rb") as f:
            hd = parse_header(f.read(HDR)); f.seek(0); sha = hashlib.sha256()
            for blk in iter(lambda: f.read(1 << 24), b""):
                sha.update(blk)
        so = resident_rows(L)
        ok = (sha.hexdigest() == e["sha256"] and hd["layer"] == L and hd["n"] == 72 and hd["rec"] == 7741440
              and np.array_equal(np.sort(hd["ids"]), np.flatnonzero(so < 0)) and p.stat().st_size == HDR + 72 * 7741440)
        bad += not ok
        print(f"L{L:02d}: {'OK' if ok else 'FAIL'}", flush=True)
    print(f"[tail_nvme] check {'PASS' if bad == 0 else 'FAIL'} ({bad} bad)")
    mk = out / "CHECK_PASS"
    if bad == 0:
        mk.write_text(json.dumps({"checked": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "layers": 40}) + "\n")
    elif mk.exists():
        mk.unlink()
    sys.exit(1 if bad else 0)


def selftest():
    ids = np.array([5, 9, 300], "<i4")
    b = pack_header(7, ids, 2580480, "D2_IQ1_M", "ab" * 32)
    h = parse_header(b)
    assert len(b) == HDR and h["layer"] == 7 and h["n"] == 3 and h["rec"] == 7741440 and h["qtype"] == "D2_IQ1_M"
    assert np.array_equal(h["ids"], ids) and h["keepset"] == "ab" * 32
    assert 7741440 % 4096 == 0
    print("[tail_nvme] selftest PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd")
    ap.add_argument("--src", default=str(SRC)); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--layers", default="")
    a = ap.parse_args()
    {"build": cmd_build, "check": cmd_check, "selftest": lambda a: selftest()}[a.cmd](a)
