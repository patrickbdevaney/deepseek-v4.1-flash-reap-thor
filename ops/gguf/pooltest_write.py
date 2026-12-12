"""FP-9 pooltest: write 2-layer GGUF slices of U312 layers 0-1 (+ globals) for the patch-B pooled-vs-unpooled test.
(2 layers, not 1: the fork requires >= 1 Engram layer; layer 1 is Engram, read from $W/engram_rows via
LLAMA_ENGRAM_ROWFILE_DIR. Layer 1 is the real layer, identical bytes in every arm; only layer 0 differs.)

Arms (all: donor KVs, block_count 2, every per-layer KV array of length 40 cut to layers 0-1, engram KVs cut to L1):
  U  unpooled: blk.0.ffn_*_exps.weight, 312 IQ1_M slots = [pool1 slot 0 copy] + pool1's 311 slots; no pool KV
  S  same bytes as U, written as ONE pool (pool0, bounds [0, 312]) -> loader single-pool path
  P  same bytes as U, written as TWO pools (pool0 = slot 0, pool1 = slots 1..311, bounds [0, 1, 312]), both IQ1_M
  R  the real layer: pool0 IQ2_XS (requant, inexact) + pool1 IQ1_M (smoke only)
U/S/P hold byte-identical expert data, so any output difference is the graph (patch B), not the weights.
  python3 -I ops/gguf/pooltest_write.py <outdir> [arms]
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thor2gguf as t  # noqa: E402

OUT = Path(sys.argv[1])
ARMS = sys.argv[2] if len(sys.argv) > 2 else "USPR"
W, O = Path(str(t.DEF_W)), Path(str(t.DEF_O))
plan, meta, issues = t.build_plan(W, O)
base = [x for x in plan if not x.name.startswith("blk.") or x.name.startswith(("blk.0.", "blk.1."))]
pool1 = {x.name.split(".")[2]: x for x in base if x.name.startswith("blk.0.") and ".pool1." in x.name}
assert set(pool1) == {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"} and all(p.gtype == "IQ1_M" for p in pool1.values())
assert meta["pools"]["0"]["pools"][0]["hi"] == 1 and meta["pools"]["0"]["pools"][1]["hi"] == 312

_produce = t.produce


def produce(x, W_, O_, meta_, max_experts=None):
    if x.src != "synth":
        yield from _produce(x, W_, O_, meta_, max_experts)
        return
    src = pool1[x.args["kind"]]
    if x.args["first"]:                       # slot 0 = copy of pool1 expert 0
        one = copy.copy(src)
        one.ne = src.ne[:2] + [1]
        yield from _produce(one, W_, O_, meta_, None)
    if x.args["rest"]:
        yield from _produce(src, W_, O_, meta_, None)


t.produce = produce


def donor_kv_1layer(w, gguf, path):
    r = gguf.GGUFReader(str(path))
    cut = []
    for k, f in r.fields.items():
        if k in t.DONOR_SKIP or k.startswith("deepseek41.candidate."):   # optional mask; source layer 20 not in slice
            continue
        vt = f.types[0]
        val = f.contents()
        if k == "deepseek41.block_count":
            val = 2
        elif k == "deepseek41.engram.layer_ids":
            assert list(val) == [1, 14], val
            val = [1]
        elif k == "deepseek41.engram.multipliers":
            assert len(val) == 8, len(val)
            val = val[:4]
        elif k in ("deepseek41.engram.primes", "deepseek41.engram.offsets"):
            assert len(val) == 48, len(val)
            val = val[:24]
        if vt == gguf.GGUFValueType.ARRAY:
            if isinstance(val, list) and len(val) == 40:
                val = val[:2]
                cut.append(k)
            w.add_key_value(k, val, vt, sub_type=f.types[-1])
        else:
            w.add_key_value(k, val, vt)
    print(f"[pooltest] per-layer arrays cut to layers 0-1: {cut}", flush=True)
    return 0


t.copy_donor_kv = donor_kv_1layer
t.N_LAYER = 2                                   # write_reap_kv keep_ids + expert_pool_count for layers 0-1

nonexp = [x for x in base if "_exps." not in x.name or x.name.startswith("blk.1.")]   # layer 1 real, all arms


def synth(kind, name, first, rest):
    src = pool1[kind]
    return t.T(name, "IQ1_M", src.ne[:2] + [int(first) + (311 if rest else 0)], "synth",
               dict(kind=kind, first=first, rest=rest))


OUT.mkdir(parents=True, exist_ok=True)
for arm in ARMS:
    m = copy.deepcopy(meta)
    if arm == "U":
        exps = [synth(k, f"blk.0.{k}.weight", True, True) for k in pool1]
        layers = [1]
    elif arm == "S":
        exps = [synth(k, f"blk.0.{k}.pool0.weight", True, True) for k in pool1]
        m["pools"]["0"]["pools"] = [{"hi": 312}]
        layers = [0, 1]
    elif arm == "P":
        exps = [synth(k, f"blk.0.{k}.pool0.weight", True, False) for k in pool1] + \
               [synth(k, f"blk.0.{k}.pool1.weight", False, True) for k in pool1]
        layers = [0, 1]
    elif arm == "R":
        exps = [x for x in base if x.name.startswith("blk.0.") and "_exps." in x.name]
        layers = [0, 1]
    else:
        raise SystemExit(f"arm {arm}?")
    out = OUT / f"slice_{arm}.gguf"
    t.write_gguf(str(out), nonexp + exps, m, W, O, layers, None, full_kv=True)
    print(f"[pooltest] wrote {out} ({out.stat().st_size} B, {len(nonexp) + len(exps)} tensors)", flush=True)
