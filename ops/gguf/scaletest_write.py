"""FP-9 scaletest (patch A, NVFP4 per-tensor .scale): write 2 GGUF slices of U312 layers 0-1 (+ globals).
Registered SPRINT_LOG 2026-12-07 tick 177 before any data.

Both arms: layer-0 routed experts unpooled (exactly pooltest arm U), layer 1 = the real layer (identical bytes).
  N  layer-0 dense overlay tensors as the converter writes them: GGML NVFP4 blocks + "<name>.scale" F32 [1] (patch A
     multiplies the matmul result by it)
  F  layer-0 dense overlay tensors as F32 = E2M1 x E4M3 x weight_scale_2, decoded INDEPENDENTLY from the ModelOpt
     overlay safetensors (not from the GGML blocks), no .scale tensor -> plain F32 matmul
The writer asserts the independent decode equals gguf-py's NVFP4 dequant of the packed blocks times s2 (bit-exact)
for every layer-0 tensor, so the repack and the reference agree before the graph is tested.
  python3 -I ops/gguf/scaletest_write.py <outdir> [arms]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1])
ARMS = sys.argv[2] if len(sys.argv) > 2 else "NF"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "llamacpp" / "fork-pub" / "gguf-py"))
import thor2gguf as t  # noqa: E402
from gguf.quants import dequantize  # noqa: E402
from gguf.constants import GGMLQuantizationType  # noqa: E402

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def e4m3(b):
    b = b.astype(np.int32)
    e, m = (b >> 3) & 0xF, (b & 7).astype(np.float32)
    v = np.where(e == 0, m * 2.0 ** -9, (1 + m / 8) * 2.0 ** (e - 7)).astype(np.float32)
    return np.where(b & 0x80, -v, v)


def decode(L, m, O, rows):
    f = O / f"L{L:02d}.safetensors"
    w = t.read_st(f, f"{m}.weight").view(np.uint8).reshape(rows, -1)
    sc = t.read_st(f, f"{m}.weight_scale").view(np.uint8).reshape(rows, -1)
    s2 = t.read_st(f, f"{m}.weight_scale_2").view(np.float32).reshape(())
    cols = w.shape[1] * 2
    q = np.stack([w & 0x0F, w >> 4], axis=-1).reshape(rows, cols)      # low nibble = even element (ModelOpt)
    v = E2M1[q] * np.repeat(e4m3(sc), 16, axis=1)                     # exact in f32 (<= 2+4 mantissa bits)
    ref = (v * s2).astype(np.float32)                                  # one fp32 rounding
    blk = t.nvfp4_pack(w, sc)
    g = dequantize(blk.reshape(-1), GGMLQuantizationType.NVFP4).reshape(rows, cols).astype(np.float32)
    assert np.array_equal(g, v), f"L{L} {m}: gguf-py NVFP4 dequant != independent ModelOpt decode"
    return ref


# reuse pooltest_write's slice machinery (plan, donor KV cut to layers 0-1, synth unpooled experts) without its
# arm loop: exec the module source up to the loop
src = (HERE / "pooltest_write.py").read_text()
cut = src.index("OUT.mkdir(parents=True, exist_ok=True)")
ns = {"__name__": "pw", "__file__": str(HERE / "pooltest_write.py")}
_argv = sys.argv
sys.argv = [str(HERE / "pooltest_write.py"), str(OUT), "U"]
exec(compile(src[:cut], str(HERE / "pooltest_write.py"), "exec"), ns)
sys.argv = _argv
W, O, meta = ns["W"], ns["O"], ns["meta"]
nonexp, synth, pool1 = ns["nonexp"], ns["synth"], ns["pool1"]
produce_pw = t.produce

ov0 = {x.name: x for x in nonexp if x.name.startswith("blk.0.") and x.src in ("nvfp4", "nvfp4_s2")}
assert ov0, "no layer-0 NVFP4 overlay tensors in plan"
print(f"[scaletest] layer-0 overlay tensors: {sorted(n for n, x in ov0.items() if x.src == 'nvfp4')}", flush=True)


def produce(x, W_, O_, meta_, max_experts=None):
    if x.src == "deq":
        yield decode(x.args["L"], x.args["m"], O_, x.ne[1]).view(np.uint8)
        return
    yield from produce_pw(x, W_, O_, meta_, max_experts)


t.produce = produce
exps = [synth(k, f"blk.0.{k}.weight", True, True) for k in pool1]
OUT.mkdir(parents=True, exist_ok=True)
for arm in ARMS:
    if arm == "N":
        dense = nonexp
    elif arm == "F":
        dense = []
        for x in nonexp:
            if x.name in ov0 and x.src == "nvfp4_s2":
                continue
            if x.name in ov0 and x.src == "nvfp4":
                dense.append(t.T(x.name, "F32", list(x.ne), "deq", dict(x.args)))
            else:
                dense.append(x)
    else:
        raise SystemExit(f"arm {arm}?")
    out = OUT / f"slice_{arm}.gguf"
    t.write_gguf(str(out), dense + exps, meta, W, O, [1], None, full_kv=True)
    print(f"[scaletest] wrote {out} ({out.stat().st_size} B, {len(dense) + len(exps)} tensors)", flush=True)
