"""Copy the small (non-embed) Engram tensors of one shard into WORK/engram_small/<shard> (ops/lib/shards.py fallback)
so the 101 GB shard can be deleted once its embed table is in the rowfile."""
import sys
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
out = {}
with safe_open(str(src), framework="pt", device="cpu") as f:
    for k in f.keys():
        if ".engram.embed." not in k:
            out[k] = f.get_tensor(k).contiguous()
assert len(out) == 4, list(out)
save_file(out, str(dst / src.name), metadata={"format": "pt"})
with safe_open(str(dst / src.name), framework="pt", device="cpu") as g, safe_open(str(src), framework="pt", device="cpu") as f:
    for k in out:
        a, b = g.get_tensor(k), f.get_tensor(k)
        assert a.dtype == b.dtype and a.shape == b.shape and a.view(-1).view(__import__("torch").uint8).equal(b.view(-1).view(__import__("torch").uint8)), k
print("engram_small ok", src.name, {k: tuple(v.shape) for k, v in out.items()})
