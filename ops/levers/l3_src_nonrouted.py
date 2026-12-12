"""Lever 3 check 3: NVMe cache of the replay source WITHOUT the routed-expert tensors (2026-12-06, tick 153).

The replay source $W/fa/src_mirror symlinks 46/48 shards to the Seagate; per decoder layer it holds 6.72 GiB of routed
experts and 0.16-0.32 GiB of everything else (measured from headers). A lever-3 training arm takes its experts from the
Thor typed pools (replay build_block skip_routed=True), so it only needs the non-routed tensors. This builds
$W/lever3/src_nonrouted: decoder-layer shards (model-00003..00042) rewritten with ONLY non-routed tensors (raw byte copy,
dtype-agnostic, sha256 checked on read-back from NVMe), a filtered model.safetensors.index.json (routed names REMOVED, so
a default replay against this source fails loudly instead of silently reading nothing), and symlinks for every other
entry of src_mirror. Resumable: a finished shard has a .done marker. Reads the Seagate, writes only the NVMe.

Usage: python -I ops/levers/l3_src_nonrouted.py <src_mirror> <out_dir>
"""
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

ROUTED = ".ffn.experts."
CHUNK = 64 << 20


def header(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return n, json.loads(f.read(n))


def copy_shard(src: Path, dst: Path) -> dict:
    n, h = header(src)
    keep = sorted((k for k in h if k != "__metadata__" and ROUTED not in k), key=lambda k: h[k]["data_offsets"][0])
    new, off = {}, 0
    if "__metadata__" in h:
        new["__metadata__"] = h["__metadata__"]
    for k in keep:
        a, b = h[k]["data_offsets"]
        new[k] = {"dtype": h[k]["dtype"], "shape": h[k]["shape"], "data_offsets": [off, off + (b - a)]}
        off += b - a
    hb = json.dumps(new, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    sums = {}
    tmp = dst.with_suffix(".partial")
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        fo.write(struct.pack("<Q", len(hb)))
        fo.write(hb)
        for k in keep:
            a, b = h[k]["data_offsets"]
            fi.seek(8 + n + a)
            left, s = b - a, hashlib.sha256()
            while left:
                buf = fi.read(min(CHUNK, left))
                if not buf:
                    raise SystemExit(f"{src}: short read on {k}")
                s.update(buf)
                fo.write(buf)
                left -= len(buf)
            sums[k] = s.hexdigest()
        fo.flush()
        os.fsync(fo.fileno())
    n2, h2 = header(tmp)                                      # read-back check from the NVMe copy
    with open(tmp, "rb") as f:
        for k in keep:
            a, b = h2[k]["data_offsets"]
            f.seek(8 + n2 + a)
            if hashlib.sha256(f.read(b - a)).hexdigest() != sums[k]:
                raise SystemExit(f"{dst}: read-back sha mismatch on {k}")
            if h2[k]["dtype"] != h[k]["dtype"] or h2[k]["shape"] != h[k]["shape"]:
                raise SystemExit(f"{dst}: header mismatch on {k}")
    tmp.rename(dst)
    return {"tensors": len(keep), "bytes": off, "dropped": sum(1 for k in h if ROUTED in k)}


def main(src: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    idx = json.load(open(src / "model.safetensors.index.json"))
    layer_shards = {f"model-{L + 3:05d}-of-00048.safetensors" for L in range(40)}
    for e in sorted(os.listdir(src)):
        if e in layer_shards or e == "model.safetensors.index.json":
            continue
        d = out / e
        if not d.exists() and not d.is_symlink():
            d.symlink_to(os.path.realpath(src / e))
    stats = {}
    for sh in sorted(layer_shards):
        done = out / (sh + ".done")
        if done.exists():
            stats[sh] = json.load(open(done))
            continue
        r = copy_shard(src / sh, out / sh)
        json.dump(r, open(done, "w"))
        stats[sh] = r
        print(f"[l3-src] {sh} {r['tensors']} tensors {r['bytes'] / 2**30:.3f} GiB (dropped {r['dropped']} routed)", flush=True)
    wm = {k: v for k, v in idx["weight_map"].items() if not (v in layer_shards and ROUTED in k)}
    json.dump({"metadata": idx.get("metadata", {}), "weight_map": wm}, open(out / "model.safetensors.index.json", "w"), indent=1)
    tot = sum(s["bytes"] for s in stats.values())
    print(f"[l3-src] done: 40 layer shards, {tot / 2**30:.2f} GiB, index {len(wm)} of {len(idx['weight_map'])} names", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
