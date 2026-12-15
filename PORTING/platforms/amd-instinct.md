# AMD Instinct: MI300X / MI325X (CDNA3, gfx942), MI355X (CDNA4, gfx950)

Researched 2026-12-15. Hardware and runtime support move fast; check the linked sources. Nothing here has been run on
Instinct hardware.

## 1. Verdict

- **Use the unpruned model on vLLM ROCm** (MI300X–MI355X are in the official recipe), or on SGLang. That is the full
  384-expert model with batching. U312 only makes sense if you need **one GPU per replica**.
- **U312 fits one MI300X (192 GB) easily.** Fastest U312 path: our llama.cpp fork on **HIP**, after gating the
  repeated-expert fix and NVFP4 on HIP. **Days.** Single-stream decode **30–80 tok/s** [estimate].
- **Single-GPU unpruned alternative:** upstream llama.cpp HIP with Unsloth UD-IQ1_M (~130 GiB) on MI300X, UD-Q2_K_XL
  (~209 GiB) on MI325X, UD-IQ3_XXS (~265 GiB) on MI355X, Engram mmap'd [estimate from file sizes; upstream ROCm
  support for `deepseek41` unverified].
- **Porting the CUDA engine to HIP is a rewrite** (weeks): inline PTX, fp8 `mma.sync` fragment layouts, TMA,
  CUTLASS/CuTe, and warp-32 assumptions against CDNA's wave64.

## 2. What you need

| | |
|---|---|
| GPU | MI300X 192 GB / ~5.3 TB/s; MI325X 256 GB / ~6 TB/s; MI355X 288 GB / 8 TB/s, MXFP4/MXFP6 MFMA, no NVFP4 [documented/unverified, platforms §7] |
| Software | ROCm 7.x; vLLM ≥ 0.31 ROCm build for the unpruned route |
| Host | Large host RAM lets Engram (2 x ~101 GB rows, or the upstream ~103 GiB mmap'd tensor) sit in page cache |

## 3. Route A: stock runtime (unpruned, recommended)

[vLLM DeepSeek-V4.1 recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash) lists ROCm MI300X–MI355X
[documented]. MI300X/MI325X need full CUDA/HIP graphs only (no piecewise). The FP8 checkpoint is 475 GiB, so plan on
3x MI300X, 2x MI325X or 2x MI355X, with `--engram-config '{"cpu_offload":true}'`. SGLang serves NVFP4 checkpoints on
AMD by converting online to MXFP4 [documented, kernels_runtimes §3]; that conversion costs ~3.6 dB SQNR
([ROCm blog](https://rocm.blogs.amd.com/software-tools-optimization/nvfp4-to-mxfp4/README.html)).

**U312 on the fork, HIP** [untested]:

```bash
git clone -b deepseek-v4.1-reap-thor https://github.com/patrickbdevaney/llama.cpp && cd llama.cpp
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx942 && cmake --build build -j --target llama-server test-backend-ops llama-perplexity
build/bin/test-backend-ops test -b ROCm0 -o MUL_MAT_ID    # fork's test_mul_mat_id_pool cases
build/bin/test-backend-ops test -b ROCm0 -o MUL_MAT       # nvfp4, iq1_m, mxfp4, iq2_xxs, iq2_xs, q3_k, bf16
LLAMA_ENGRAM_ROWFILE_DIR=$ROWS build/bin/llama-server -m $M/DeepSeek-V4.1-Flash-1017-U312-GPTQ-00001-of-00006.gguf \
  -ngl 999 -c 32768 -np 1 --jinja
```

ggml-hip compiles the ggml-cuda sources, so the fork's CUDA `mul_mat_id` fixes should carry over; NVFP4 on HIP has
no known upstream PR [kernels_runtimes §3]. If NVFP4 fails, use Route B.

## 4. Route B: convert the weights

- **Dense path to a HIP-safe type**, from the original FP8 tensors in the `thor-v1` download: Q8_0 is near-lossless
  and the extra ~3.4 GiB is free on a 192 GB card. Procedure: [apple-silicon.md §4 (B1)](apple-silicon.md#4-route-b-convert-the-weights-u312-on-a-128-gb-mac).
- **MI355X MXFP4 path:** U312's 77 super-experts are MXFP4 already (bit-exact from the source); the IQ1_M experts have
  no MFMA format. Not worth a custom path for decode, which is GEMV and bandwidth-bound.

## 5. Route C: port the code

### The fork (recommended)

Only the gates above, and fixes where they fail. Nothing in `src/models/deepseek41.cpp` is CUDA-specific; it uses
stock ggml ops.

### The CUDA engine (not recommended)

What a HIP port of `cuda/` involves, from the inventory:

| CUDA feature (where) | HIP / CDNA equivalent | Kind |
|---|---|---|
| fp8 `mma.sync` m16n8k16/k32 (`v41_d2_mma.cuh`, `v41_nv_mma.cuh`, `v41_f8_mma.cuh`, `v41_kq_mma.cuh`, `v41_is_mma.cuh`) | MFMA fp8 on gfx942 (NANOO fp8 on gfx942, OCP on gfx950: re-encode the D2 e4m3 tables accordingly) via rocWMMA or inline MFMA builtins; different fragment layouts | rewrite |
| bf16 `mma.sync` + `ldmatrix` (`v41_sa_mma.cuh`) | MFMA bf16 | rewrite |
| tcgen05/UMMA/TMEM, CUTLASS SM100 (`v41_tc5.cu`, `v41_kqt.cu`) | none; drop (runtime switches `V41_TC5=0`, `V41_KQT=0` show the fallback) or write MFMA GEMMs (CK, Triton, HipKittens) | drop / rewrite |
| `cp.async.bulk` + mbarrier, `cp.async` | buffer loads / direct-to-LDS loads | rewrite |
| PDL `griddepcontrol`, `__cluster_dims__` | none; drop | drop |
| `__shfl*` with `0xffffffff` masks (59 sites), one-warp-per-row GEMVs | wave64 on CDNA: `warpSize`-agnostic loops, 64-bit masks; ROCm 7 HIPRTC rejects 32-bit masks [forum] | mechanical but pervasive |
| `cvt.rn.f16x2.e2m1x2` (`include/v41_dev.cuh:59-62`) | 16-entry LUT | small |
| CUTLASS 2.x Sm80 GEMM + FMHA (`v41_vision.cu`) | rocBLAS/hipBLASLt + CK attention | rewrite |
| CUDA graphs, `cuStreamWaitValue32` | hipGraph, `hipStreamWaitValue32` | mechanical |
| io_uring O_DIRECT (`src/engram_store.cpp`), `cudaHostRegister` | unchanged; `hipHostRegister` | mechanical |
| `cudaMallocManaged` arena (`src/v41_model.cu`) | `hipMalloc` (discrete HBM) | small |

Run hipify-clang for the mechanical pass, then hand-audit every item above. Estimated **4–8 weeks** of agent time.
Every kernel gate in VERIFY T1 has a CUDA host harness that must be ported too. Bit-exactness against Thor is not
achievable across a 32→64 reduction-tree change; gate on T2/T3 tolerances.

## 6. Memory and speed arithmetic

U312 on one MI300X: 97.6 GiB (GGUF) of 192 GB, plenty for KV and the DSpark drafter (7.4 GiB).

| | Bytes/token | BW | Ceiling | Realistic one-stream |
|---|---:|---:|---:|---:|
| MI300X, fork HIP | ~7.5 GB | ~5.3 TB/s | ~700 tok/s | **30–80 tok/s** |
| MI300X, upstream UD-IQ1_M | ~9 GB | ~5.3 TB/s | ~590 tok/s | **25–70 tok/s** |

[estimate] On HBM parts the bandwidth ceiling is irrelevant; the bound is the per-token op count and launch latency
of the DSV4 graph (Thor's engine spent ~11 ms per token in non-bandwidth-bound kernel families [measured,
[`docs/levers/PROF_U312.md`](../../docs/levers/PROF_U312.md)]; llama.cpp's graph has more and smaller ops). The bands
are guesses bounded by that; measure.

## 7. Known traps

- No NVFP4 compute on MI350/355; NVFP4→MXFP4 requantization adds error [documented, ROCm blog].
- Wave64: any code assuming 32 lanes is wrong on CDNA (ExLlamaV3, for example, does not support CDNA for this reason
  [documented]).
- vLLM on MI300X/MI325X: full graphs only; first load slow [documented, recipe].
- LLM-written HIP code hallucinates APIs more than CUDA code ([Stanford HIP kernels blog](https://scalingintelligence.stanford.edu/blogs/hipkernels/)); gate every kernel.

## Sources

- [vLLM DeepSeek-V4.1 recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)
- [ROCm NVFP4→MXFP4 blog](https://rocm.blogs.amd.com/software-tools-optimization/nvfp4-to-mxfp4/README.html), [ROCm MXFP4/MXFP6 blog](https://rocm.blogs.amd.com/software-tools-optimization/mxfp4-mxfp6-quantization/README.html)
- [rocWMMA data types](https://rocm.docs.amd.com/projects/rocWMMA/en/docs-10.2.0/api-reference/data-type-support.html), [HIP warpSize docs](https://rocm.docs.amd.com/projects/HIP/en/docs-6.3.0/reference/cpp%5Flanguage%5Fextensions.html)
- [HipKittens](https://arxiv.org/html/2511.08083v1)
- Research inputs: platforms §7, kernels_runtimes §1.1 and §3, models §1.
