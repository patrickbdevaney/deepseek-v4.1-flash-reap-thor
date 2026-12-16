"""Re-check the uploaded U312 GGUF shards against the source (tick 224). The registered check is "union of shard tensor
infos (name/type/shape) == source". release_shards.py compared raw n_dims, but llama-gguf-split writes ggml_n_dims(),
which drops trailing size-1 dims: the 90 single-expert pools (5120,2304,1) became (5120,2304). ggml pads ne[] with 1s
on load, so these are the same shape; here both sides are normalised that way and everything else is unchanged.
Adds: exact n_bytes per tensor, and random 4 KiB content slices Hub vs source. Reads only; no GPU."""
import json, os, random, sys, tempfile
from pathlib import Path
R = Path(__file__).resolve().parents[2]; W = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
sys.path.insert(0, str(R / "llamacpp" / "fork-pub" / "gguf-py"))
import gguf  # noqa: E402
from huggingface_hub import HfApi, HfFileSystem  # noqa: E402
# 1214 SHIP: V41_WORK / V41_GGUF_OUT (the unsplit source, as release_shards.py); defaults = the 1017 release
SRC = Path(os.environ.get("V41_GGUF_OUT", str(Path.home() / "models/v41-work/gguf/full/DeepSeek-V4.1-Flash-1017-U312-GPTQ.gguf")))
REL = W / "gguf/release_shards/release.json"
rel = json.load(open(REL)); repo = rel["repo"]; fs = HfFileSystem(); info = HfApi().model_info(repo, files_metadata=True)
hub = {s.rfilename: s for s in info.siblings}


def key(x):
    d = [int(v) for v in x.shape]
    while len(d) > 1 and d[-1] == 1:
        d.pop()
    return int(x.tensor_type), tuple(d), int(x.n_bytes)


src = {x.name: x for x in gguf.GGUFReader(str(SRC)).tensors}
u, counts, slices, bad, sha_ok = {}, set(), 0, 0, True
random.seed(20261209)
with tempfile.TemporaryDirectory(dir="/tmp") as td, open(SRC, "rb") as sf:
    for i, (n, m) in enumerate(sorted(rel["shards"].items())):
        sha_ok &= hub[n].lfs.sha256 == m["sha256"] and hub[n].size == m["bytes"]
        p = os.path.join(td, n)
        with fs.open(f"{repo}/{n}", "rb", block_size=1 << 20) as f, open(p, "wb") as o:
            o.write(f.read((32 if i == 0 else 2) << 20)); o.truncate(m["bytes"])
        r = gguf.GGUFReader(p); c = r.fields["split.count"]; counts.add(int(c.parts[c.data[0]][0]))
        with fs.open(f"{repo}/{n}", "rb", block_size=1 << 16, cache_type="none") as f:
            for x in random.sample(list(r.tensors), 12):
                off = random.randrange(0, max(1, int(x.n_bytes) - 4096)); l = min(4096, int(x.n_bytes) - off)
                f.seek(int(x.data_offset) + off); a = f.read(l)
                sf.seek(int(src[x.name].data_offset) + off); slices += 1; bad += a != sf.read(l)
        for x in r.tensors:
            assert x.name not in u, x.name
            u[x.name] = key(x)
infos = u == {k: key(v) for k, v in src.items()}
ok = bool(infos and sha_ok and bad == 0 and counts == {len(rel["shards"])})
rel.update(verdict="PASS" if ok else "FAIL", verify={"by": "ops/gguf/release_verify.py", "tensor_infos_equal": infos,
           "hub_sha_size_equal": sha_ok, "content_slices": slices, "slice_mismatches": bad, "split_counts": sorted(counts),
           "first_verdict": "FAIL (checker compared trailing size-1 dims)"})
rel["private"] = info.private
json.dump(rel, open(REL, "w"), indent=1); print(json.dumps({k: rel[k] for k in ("verdict", "private", "verify")}, indent=1))
sys.exit(0 if ok else 1)
