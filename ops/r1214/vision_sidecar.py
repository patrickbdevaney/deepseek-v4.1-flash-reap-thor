"""Range-fetch the vision.* / aligner.* tensors that live inside decoder shards 3..34 of the pinned 1214 revision into
WORK/engram_small/<shard> sidecars (ops/lib/shards.py falls back to that dir when a shard is not on disk), so the s03
embed unit and the globals writer can build the ViT while decoder shards stream through the ring. Header offsets come
from the shard's own safetensors header; sizes are checked against it. Resumable (existing sidecars skipped).
  python -I vision_sidecar.py"""
import json, os, struct, sys, urllib.request
from pathlib import Path
REPO, REV = os.environ["V41_BASE_REPO"], os.environ["V41_REV"]
SRC = Path(os.environ["V41_SRC"]); OUT = Path(os.environ["V41_WORK"]) / "engram_small"; OUT.mkdir(parents=True, exist_ok=True)
tok = (Path.home() / ".cache/huggingface/token").read_text().strip() if (Path.home() / ".cache/huggingface/token").exists() else None
m = json.load(open(SRC / "model.safetensors.index.json"))["weight_map"]
by = {}
for k, v in m.items():
    if k.startswith(("vision.", "aligner.")) and v not in ("model-00001-of-00048.safetensors",):
        by.setdefault(v, []).append(k)
def rng(shard, a, b):
    req = urllib.request.Request(f"https://huggingface.co/{REPO}/resolve/{REV}/{shard}", headers={"Range": f"bytes={a}-{b - 1}"})
    if tok: req.add_header("Authorization", f"Bearer {tok}")
    for t in range(5):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = r.read()
            if len(d) == b - a: return d
        except Exception as e:  # noqa: BLE001
            print("retry", shard, a, e, flush=True)
    raise SystemExit(f"FATAL range fetch {shard} {a}-{b}")
for shard, names in sorted(by.items()):
    dst = OUT / shard
    if dst.exists(): continue
    n, = struct.unpack("<Q", rng(shard, 0, 8)); hdr = json.loads(rng(shard, 8, 8 + n)); base = 8 + n
    meta, blobs, off = {}, [], 0
    for k in sorted(names):
        t = hdr[k]; a, b = t["data_offsets"]; d = rng(shard, base + a, base + b)
        meta[k] = {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [off, off + len(d)]}; blobs.append(d); off += len(d)
    h = json.dumps(meta, separators=(",", ":")).encode(); h += b" " * ((8 - len(h) % 8) % 8)
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h); [f.write(x) for x in blobs]
    os.replace(tmp, dst); print(f"{shard}: {len(names)} tensors {off} B", flush=True)
print("vision sidecars DONE", len(by))
