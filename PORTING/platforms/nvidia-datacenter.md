# NVIDIA datacentre: H100 / H200 (sm_90), B200 / B300 (sm_100 / sm_103)

Researched 2026-12-15. Hardware and runtime support move fast; check the linked sources. Nothing here has been run on
these GPUs for this model.

## 1. Verdict

- **Use the unpruned model on vLLM or SGLang.** It is officially supported on Hopper and Blackwell, with FP8
  checkpoints for 1017 and 1214, Engram offload to host memory, DSpark speculative decoding and batching
  ([vLLM recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)). That gives you the full 384-expert model.
  U312 is a 128 GB-box build; on datacentre hardware it only makes sense if you need **one GPU** per replica.
- **U312 on one H200 (141 GB) or one B200/B300: fits.** Not on one H100 80 GB (two with the fork's layer split).
- **Fastest U312 path:** the llama.cpp fork, `CUDA_ARCH=90` or `100`. Hours.
- **Fastest U312 engine:** port `cuda/` to **sm_100a** (B200): tcgen05 and 227 KB shared memory exist there, so it is
  mostly a retarget plus discrete-GPU memory checks. **Days.** To sm_90a (H100/H200): remove or rewrite the tcgen05
  prefill, **1–2 weeks**.
- Expected single-stream decode on the ported engine: **60–150 tok/s on B200** [estimate]; the engine is single
  stream, so for throughput use vLLM.

## 2. What you need

| | |
|---|---|
| GPU | H200 141 GB / 4.8 TB/s; B200 180–192 GB / ~8 TB/s; B300 288 GB [documented, platforms §7] |
| Host | Linux, recent driver, CUDA 13 for sm_100a/sm_103a. Host RAM ≥ 256 GB lets the Engram row files (2 x ~101 GB) sit in page cache |
| NVMe | Local NVMe for the row files (O_DIRECT path) or enough RAM to cache them |
| Software | vLLM ≥ 0.31.0 for the unpruned route; CUTLASS checkout at `$HOME/cutlass` for the engine (`build_v41.sh` includes from there) |

## 3. Route A: stock runtime (unpruned, recommended)

From the [vLLM recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash) [documented]:

- Hardware: H200 at TP4 with Engram offload; B200/B300/GB200/GB300 at TP2. vLLM ≥ 0.31.0 (arch in 0.30.0).
- Flags include `--tokenizer-mode deepseek_v41`, `--attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41",...}'`,
  `--engram-config '{"cpu_offload":true}'`, the `deepseek_v41` tool and reasoning parsers, speculative method
  `dspark`. No `torch.compile`; the first load is slow.
- NVFP4: `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` (399.5 GiB, validated on 4x GB300) needs MXFP4-Engram support
  ([vllm#61530](https://github.com/vllm-project/vllm/pull/61530)) or SGLang ([sglang#47935](https://github.com/sgl-project/sglang/pull/47935)).
- 1214 is days old; the recipe default is still 1017.

SGLang and TensorRT-LLM (Blackwell; MXFP4 Engram tables merged in [TRT-LLM #22414](https://github.com/NVIDIA/TensorRT-LLM/pull/22414)) also serve it.

**U312 on the fork** [untested on these GPUs]: `CUDA_ARCH=90` (H100/H200) or `CUDA_ARCH=100` (B200) `thor/build.sh`,
then `llama-server -ngl 999` with `LLAMA_ENGRAM_ROWFILE_DIR` set, as in [dgx-spark.md](dgx-spark.md). On 2x H100,
add `--split-mode layer`. Run `test-backend-ops -o MUL_MAT_ID` first.

## 4. Route B: convert the weights

Not for U312. If you want a smaller-than-FP8 unpruned deployment, quantize from the base FP8/MXFP4 checkpoint with
the runtime's own tools (ModelOpt NVFP4, as nvidia did), never from U312.

## 5. Route C: port the CUDA engine

### sm_100a / sm_103a (B200, B300, GB200, GB300): retarget

| Step | Change | Kind |
|---|---|---|
| 1 | [`cuda/scripts/build_v41.sh`](../../cuda/scripts/build_v41.sh): `-gencode arch=compute_100a,code=sm_100a` (B300: `compute_103a`). Keep everything else, including `v41_tc5.cu` / `v41_kqt.cu` (tcgen05 exists on sm_100a/103a/110a [documented, CCCL `tcgen05.mma`]) | mechanical |
| 2 | `src/v41_model.cu:60-96`: the weight arena is `cudaMallocManaged` with preferred location = device + prefetch, read in with `pread`. On a discrete GPU confirm with `tools/alloc_probe.cu` that pages are resident in HBM and not migrating, or switch the arena to `cudaMalloc` + `cudaMemcpy` from a pinned staging buffer | check / small change |
| 3 | `src/engram_store.cpp`: the `cudaHostRegister`ed row arena is read zero-copy over PCIe/NVLink-C2C: 48 x 264 B per token, negligible | none |
| 4 | Re-tune the GEMV launch heuristics (`V41_NVM_WANT`, `V41_NVT_KS`, `V41_KQM_RT`, rows per CTA). They were tuned for Thor's 20 SMs; a B200 has ~7x more. M=1 GEMVs will be under-occupied as tuned | retune |
| 5 | `cuda/start.sh` checks `/proc/meminfo` for ~108 GiB free and drops caches. On a discrete GPU that check is wrong (it should check VRAM). Launch `v41_server` directly | small change |

Gates after each step: VERIFY T0–T4. tcgen05 units have their own gates (`gate_tc5.cu`, `gate_kqt.cu`) that should
pass unchanged on sm_100a.

### sm_90a (H100, H200)

The Spark change list ([dgx-spark.md §5](dgx-spark.md#5-route-c-port-the-cuda-engine)) minus the shared-memory
retune (sm_90 has 227 KB), with `-gencode arch=compute_90a,code=sm_90a`:

- Remove `v41_tc5.cu` and `v41_kqt.cu` (tcgen05/TMEM, CUTLASS SM100 collectives). Prefill then uses `k_nvm` (what
  `V41_TC5=0` selects); A192 lost 42% of prefill speed that way on Thor (580.7 → 335.7 tok/s at 8K) [measured]. To win
  it back, write the NVFP4 prefill GEMM with **wgmma** after dequantizing to FP8 or BF16 (Hopper has no FP4 MMA), or
  use a CUTLASS SM90 mixed-input collective.
- `__nv_cvt_fp4x2_to_halfraw2` has no hardware instruction on sm_90 [unverified]; `cuda_fp4.h` emulates it. Check the
  decode GEMV's SASS and consider a 16-entry LUT.
- fp8 `mma.sync`, `cp.async.bulk`/mbarrier, PDL, clusters all exist on sm_90.
- Capacity: H200 fits; H100 80 GB does not and the engine is single-GPU.

## 6. Memory and speed arithmetic

**Memory.** U312 engine: ~94 GiB weights resident (90.9 GiB experts + 3.42 GiB overlay + head/router/norms), plus
DSpark layers, vision (1.4 GiB), KV (1.66 GiB for a 1M-token state [measured]) and workspace. ~108 GiB is the Thor
start threshold. On a 141 GB H200 that leaves ~25 GiB.

**Speed, one stream** [estimate]:

| | Bytes/token | HBM | Bandwidth floor | Latency floor | Realistic |
|---|---:|---:|---:|---:|---:|
| B200, engine | 6.49 GB | ~8 TB/s | 0.8 ms | ~4–8 ms | **60–150 tok/s** |
| H200, engine | 6.49 GB | 4.8 TB/s | 1.4 ms | ~5–9 ms | **50–120 tok/s** |
| H200/B200, fork | ~7.5 GB | | | | **20–60 tok/s** |

Basis: on Thor, about 11 ms of kernel time per 43.5 ms decode step went to kernel families that are not
bandwidth-bound (glue 6.9 ms, sparse attention 2.4 ms, top-k/index 1.2 ms, bf16 head rescore 0.5 ms; they reached
11–29 GB/s) [measured,
[`docs/levers/PROF_U312.md`](../../docs/levers/PROF_U312.md)]. These shrink with clocks and occupancy but do not
scale with HBM bandwidth, so they, not bandwidth, set the single-stream speed on HBM parts. DSpark K=3 adds 15–35%
on top [measured on Thor]. For aggregate throughput, vLLM batching on the unpruned model will be far ahead.

## 7. Known traps

- The managed arena can silently live in host memory on a discrete GPU if prefetch fails; tok/s collapses to PCIe
  speed. Check with `bw_sweep.cu` on the arena.
- Thor-tuned launch heuristics under-fill large GPUs; tune with `ab_ids.py`-verified A/Bs only.
- FlashMLA / `FLASHINFER_MLA_SPARSE_DSV41` have no sm_110/sm_121 build; on sm_90/100 they are what vLLM uses
  [documented].
- vLLM MI300X/MI325X entries need full CUDA graphs only (ROCm; see [amd-instinct.md](amd-instinct.md)).

## Sources

- [vLLM DeepSeek-V4.1-Flash recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash), [vllm#56228](https://github.com/vllm-project/vllm/pull/56228), [vllm#61530](https://github.com/vllm-project/vllm/pull/61530)
- [sglang#47935](https://github.com/sgl-project/sglang/pull/47935), [TRT-LLM #22414](https://github.com/NVIDIA/TensorRT-LLM/pull/22414)
- [nvidia/DeepSeek-V4.1-Flash-1017-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4)
- [CCCL tcgen05.mma](https://nvidia.github.io/cccl/unstable/libcudacxx/ptx/instructions/tcgen05_mma.html)
- Research inputs: platforms §7, kernels_runtimes §2, models §1.
