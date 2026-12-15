# NVIDIA RTX 3090 / 4090 (sm_86 / sm_89), 1–4 cards

Researched 2026-12-15. Hardware and runtime support move fast; check the linked sources. Nothing here has been run on
these cards for this model.

## 1. Verdict

- **Does not fit in VRAM** on 1–4 cards: U312 is 97.6 GiB of GGUF weights; 4x 24 GB gives about 92 GiB usable. It
  runs with **llama.cpp expert offload** (`-ot`) to system RAM, on our fork. **Hours** of agent time.
- **Expected decode:** 2x 3090 + desktop RAM **4–10 tok/s**; 4x 3090/4090 with 2–4 layers offloaded **8–18 tok/s**
  [estimate, section 6].
- **Honest alternative:** on an offload rig the expert bytes read per token are set by the 6 active experts, not by how
  many experts exist. An unpruned upstream quant at ~2.2 bpw reads only ~25% more expert bytes per token than U312
  and needs no fork. **If you have 192 GB+ of system RAM, try upstream first** ([cpu-hybrid.md](cpu-hybrid.md) has the
  numbers).
- **Porting the CUDA engine** to sm_86/89 is a multi-week rewrite (no FP8/FP4 tensor cores on sm_86, no TMA/PDL/
  clusters, and the engine is single-GPU while the model is 4x a card). Not recommended.

## 2. What you need

| | |
|---|---|
| GPUs | RTX 3090 (sm_86, 24 GB, ~936 GB/s, no FP8/FP4 MMA) or RTX 4090 (sm_89, 24 GB, ~1 TB/s, FP8 MMA, no FP4) [documented, platforms §4] |
| System RAM | Enough for the offloaded experts plus OS: 2 cards → ≥ 96 GB (128 GB recommended); 4 cards → ≥ 32 GB |
| NVMe | ~203 GB free for Engram row files on a local NVMe (ext4/xfs), plus ~110 GB for the GGUF |
| Software | Linux, driver + CUDA 12.x/13.x (CUDA 13 still compiles sm_86; it drops < 7.5 only), CMake |

## 3. Route A: stock runtime

**U312 on our fork** [untested on sm_86/89]:

```bash
git clone -b deepseek-v4.1-reap-thor https://github.com/patrickbdevaney/llama.cpp && cd llama.cpp
CUDA_ARCH="86;89" thor/build.sh            # needs 9d19db67f or later
build-thor/bin/test-backend-ops test -b CUDA0 -o MUL_MAT_ID   # the repeated-expert cases must pass first
export LLAMA_ENGRAM_ROWFILE_DIR=$ROWS       # build: dgx-spark.md section 4

# 2x 3090: dense path + experts of layers 0-16 on GPU, layers 17-39 experts in RAM
build-thor/bin/llama-server -m $M/DeepSeek-V4.1-Flash-1017-U312-GPTQ-00001-of-00006.gguf -ngl 999 \
  --split-mode layer -c 16384 -np 1 --jinja -ot 'blk\.(1[7-9]|[23][0-9])\.ffn_(gate|up|down)_exps\..*=CPU'

# 4x 3090/4090: offload 3 layers' experts
build-thor/bin/llama-server -m ... -ngl 999 --split-mode layer -c 16384 -np 1 --jinja \
  -ot 'blk\.(3[7-9])\.ffn_(gate|up|down)_exps\..*=CPU'
```

Tune the offload range until every GPU keeps ~1.5 GB free at your context length. Leave the mmproj (0.9 GiB) and the
DSpark drafter (7.4 GiB) off at first.

**NVFP4 on sm_86/89.** U312's dense path is `GGML_TYPE_NVFP4` with a per-tensor F32 scale. ggml runs NVFP4 on sm_89
and below through dp4a/MMQ emulation: it saves memory, with at best a small speedup on Ada
[documented, [insiderllm guide](https://insiderllm.com/guides/fp4-inference-llamacpp-nvfp4-mxfp4/)]. Whether the fork's
base (Sep 2026) has that path for every op U312 uses (including `GET_ROWS`) is unverified: run
`test-backend-ops -b CUDA0 -o MUL_MAT` and `-o GET_ROWS` for `nvfp4`. If anything is unsupported it silently runs on
CPU; see Route B.

**Unpruned, upstream llama.cpp** (b11870+): only with lots of system RAM, e.g. Unsloth UD-IQ1_M (~130 GiB) or
UD-IQ2_XXS (~177 GiB) with `-ot 'exps=CPU'`, dense and attention on the GPUs, Engram mmap'd from SSD. See
[cpu-hybrid.md](cpu-hybrid.md).

## 4. Route B: convert the weights (only if NVFP4 fails on your card)

Re-emit the dense path in a type sm_86 handles natively, **from the original FP8 tensors**, which the `thor-v1`
download contains (`layer-NN.safetensors`):

- Start from [`ops/gguf/thor2gguf.py`](../../ops/gguf/thor2gguf.py), which writes the U312 GGUF from the `thor-v1`
  build. Its NVFP4 producer reads `overlay_nvfp4_gptq/`; replace it, for the dense tensors (`attn_q_a`, `attn_q_b`,
  `attn_kv`, `attn_output_a/b`, `indexer.attn_q_b`, `ffn_{gate,up,down}_shexp`), with: decode FP8 E4M3 x E8M0 (32x32
  blocks) from `layer-NN.safetensors` to f32, then quantize with ggml to Q8_0 (near-lossless) or Q6_K/Q5_K. Drop the
  `.scale` tensors.
- Cost: Q8_0 dense is ~2x the NVFP4 bytes (+~3.4 GiB resident, +~3.4 GB/token). Q5_K is ~+1.2x. The GPTQ rounding of
  the overlay is lost; Q8_0 from FP8 should be at least as accurate [estimate], Q5_K is a trade-off you measure.
- Expert pools are untouched (IQ1_M, MXFP4, Q3_K copied bit-exact; IQ2 slots already re-quantized by the writer).
- Gate: VERIFY T3 against the original U312 GGUF on the CPU backend.

## 5. Route C: port the CUDA engine (not recommended)

For the record, what it takes, from the inventory:

| Area | sm_89 (4090) | sm_86 (3090) |
|---|---|---|
| tcgen05 prefill (`v41_tc5.cu`, `v41_kqt.cu`) | remove (as on Spark) | remove |
| fp8 `mma.sync` decode (`v41_d2_mma.cuh`, `v41_nv_mma.cuh`, `v41_f8_mma.cuh`, `v41_kq_mma.cuh`, `v41_is_mma.cuh`) | available | **absent**: decode e4m3 in software, feed f16 `mma.sync` m16n8k16. The D2 tables are built as e4m3 bytes for direct MMA use; they would become f16 tables |
| `cvt.rn.f16x2.e2m1x2` (`include/v41_dev.cuh:59-62`) | `cuda_fp4.h` emulates | emulated; a 16-entry LUT is faster |
| `cp.async.bulk` + mbarrier (TMA, `v41_nv_mma.cuh:172-179`) | absent: replace with `cp.async` | same |
| PDL `griddepcontrol` (`v41_dense.cu`, `v41_moe.cu`, `v41_nv_mma.cuh`) | absent: drop the attribute and the asm | same |
| `__cluster_dims__(8)` (`v41_dense.cu:745,789`) | absent: use the non-cluster path | same |
| Shared memory | ~99 KB per block: shrink as on Spark | ~99 KB |
| Capacity | multi-GPU layer split + host expert arena: new code | same |

Estimated **3–6 weeks** of agent time, and the result would still be PCIe- and RAM-bound. The llama.cpp route gets
most of the achievable speed for a fraction of the work.

## 6. Memory and speed arithmetic

GGUF: 97.6 GiB weights, ~2.27 GiB of experts per layer (90.9 GiB / 40), ~7 GiB of non-expert weights (dense NVFP4
3.4 GiB, BF16 embedding and output head 1.2 GiB each, the rest small). Bytes per token ≈ 7.5 GB: routed experts
~47 MB per layer, dense ~3.67 GB, BF16 head 1.32 GB [estimate from the measured engine ledger,
[`docs/levers/PROF_U312.md`](../../docs/levers/PROF_U312.md)].

| Rig | Experts in RAM | RAM bytes/token | RAM time (at ~70 GB/s desktop DDR5) | GPU bytes/token, time (at ~0.9 TB/s, layer split = sequential) | Ceiling | Realistic |
|---|---:|---:|---:|---:|---:|---:|
| 2x 3090, 96–128 GB RAM | 23 layers, 52 GiB | 1.08 GB | 15 ms | 6.4 GB, 7 ms | ~45 tok/s | **4–10 tok/s** |
| 4x 3090/4090 | 3 layers, 6.8 GiB | 0.14 GB | 2 ms | 7.4 GB, 8 ms | ~100 tok/s | **8–18 tok/s** |

The realistic band is 10–25% of the ceiling because the fork's DSV4 graph is op-bound (Thor: 9.0 tok/s, 24% of its
ceiling [measured]) and the CPU runs IQ1_M `mul_mat_id` for the offloaded layers. On a workstation board with 8 memory
channels, the RAM column improves ~3x.

**Unpruned comparison** [estimate]: active routed experts per token = 6 x 40 x 3 x 5120 x 2304 = 8.49 B weights. At
U312's 1.77 bpw that is 1.88 GB; at ~2.2 bpw (UD-IQ2_XXS class) ~2.3 GB. On an all-experts-in-RAM rig the unpruned
quant is therefore only ~25% slower per token, while keeping all 384 experts.

## 7. Known traps

- **No FP8 on sm_86.** Any path that assumes fp8 MMA must dequantize in the GEMV.
- **Silent CPU fallback** of unsupported types makes everything slow without an error; check `GGML_SCHED_DEBUG=2`.
- **PCIe topology:** layer split sends activations between cards once per boundary; fine on x8/x16. Tensor split
  (`--split-mode row`) is a different, untested story for this graph.
- **Repeated-expert `mul_mat_id`** is fixed in the fork's CUDA code; verify on your arch with
  `test-backend-ops -o MUL_MAT_ID` before anything else.
- **NUMA / dual-socket hosts:** pin llama-server to the socket that owns the RAM holding the offloaded experts.

## Sources

- Research inputs: platforms §4 and §10, kernels_runtimes §2 and §3, models §1.
- [insiderllm: FP4 in llama.cpp (updated 2026-11-24)](https://insiderllm.com/guides/fp4-inference-llamacpp-nvfp4-mxfp4/)
- [llama.cpp PR #31086](https://github.com/ggml-org/llama.cpp/pull/31086), [Unsloth 1214 GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)
- [U312 GGUF card](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF)
