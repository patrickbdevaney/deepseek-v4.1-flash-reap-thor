# DGX Spark / GB10 (sm_121, 128 GB unified)

Researched 2026-12-15. Hardware and runtime support move fast; check the linked sources. Nothing here has been run on
a Spark.

Applies to the DGX Spark Founders Edition and the OEM GB10 boxes with 128 GB. The 64 GB GB10 tier cannot hold U312
on one node (see the end).

## 1. Verdict

- **Fits, tightly**, like Thor: U312 needs about 98 GiB resident (GGUF) or about 108 GiB free at load (CUDA engine),
  against roughly 119 GiB GPU-usable [estimate].
- **Fastest working path: the llama.cpp fork built with `CUDA_ARCH=121`.** Hours of agent time, mostly build and
  verification. Expected decode **6–8 tok/s** [estimate, Thor's 9.0 scaled by bandwidth].
- **Best path: port the CUDA engine.** Spark has the same memory size and nearly the same ISA family as Thor, minus
  tcgen05/TMEM and with a ~99 KB shared-memory cap. **1–2 weeks** of agent time to compile, retune and pass the gates.
  Expected decode **17–21 tok/s** plain [estimate].
- The unpruned upstream quants do not fit usefully: the smallest (Unsloth UD-IQ1_S) needs about 114 GiB resident.

## 2. What you need

| | |
|---|---|
| Memory | 128 GB GB10. Close everything else. Do not run two model-loading processes at once (on Thor that hard-rebooted the board; unified memory makes Spark similar) |
| GPU-usable memory | No carve-out knob; what the OS leaves. Check `MemAvailable` before load; the engine's `start.sh` wants ~108 GiB and drops the page cache (`sudo`) if short |
| NVMe | Internal 4 TB on the Founders Edition [documented, [STH](https://www.servethehome.com/nvidia-dgx-spark-64gb-launched-and-big-128gb-gb10-price-increases/)]. Needs ~203 GB for the row files, ~110–120 GB for weights, and ~200 GB more temporarily for base shards 47/48 while building the row files. ext4 accepts O_DIRECT |
| Software | DGX OS (Ubuntu), CUDA 13.x with sm_121 support, CMake ≥ 3.24, `liburing` headers (engine), Rust/cargo (engine's llguidance), Python 3 with numpy (row-file builder) |
| Network (optional) | ConnectX-7 200 GbE, for the 2-node route below |

## 3. Route A: stock runtime

**No stock runtime serves U312.** For the unpruned model, upstream llama.cpp (b11870+) would load an Unsloth or
ggml-org GGUF, but only UD-IQ1_S (~114 GiB resident + ~103 GiB Engram mmap'd) comes close to fitting, with no room for
KV cache and the OS [estimate from [Unsloth 1214 sizes](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)].
vLLM's DeepSeek-V4.1 attention backend (`FLASHINFER_MLA_SPARSE_DSV41`) and FlashMLA have no sm_121 path
[documented, [vLLM recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash) lists Hopper/Blackwell
datacentre and ROCm only].

The one upstream-loadable build that fits comfortably is
[ISTA-DASLab's expert-pruned 1017 coder GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)
(IQ2_XXS 67.2 GiB + Engram 103 GiB on SSD). It is coder-focused and 1017 only; we have not compared it with U312.

**Our fork (fastest working path for U312)** [untested on Spark]:

```bash
git clone -b deepseek-v4.1-reap-thor https://github.com/patrickbdevaney/llama.cpp && cd llama.cpp
git log --oneline | grep -q 9d19db67f || echo "too old: need 9d19db67f or later"
CUDA_ARCH=121 thor/build.sh          # CMAKE_CUDA_ARCHITECTURES=121; build dir keeps the name build-thor
hf download patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF --local-dir ~/models/DeepSeek-V4.1-Flash-1017-U312-GGUF
# Engram row files (section 4), then:
MODEL_DIR=~/models/DeepSeek-V4.1-Flash-1017-U312-GGUF thor/start.sh   # 16K ctx, vision on, no drafter
```

Check that CMake really emitted `sm_121a` code where ggml needs the arch-specific FP4 path
(`cuobjdump --list-elf build-thor/bin/libggml-cuda.so`). ggml's native NVFP4 MMA was added for sm_120 (b8967)
[documented, kernels_runtimes research]; whether it is used on sm_121 in this fork's base is unverified. If not, NVFP4
runs on the emulated MMQ path: correct, a bit slower.

Known gaps: 16K default context (32K validated on Thor with the candidate-block mask); prefill is slow (114 tok/s on
Thor); the 1214 GGUF is not yet on the Hub, so U312 on llama.cpp means 1017 for now.

## 4. Route B: convert the weights

Not needed for Spark: the GGUF types (IQ1_M, MXFP4, IQ2_XXS/XS, Q3_K, NVFP4, BF16) are all native ggml CUDA types, and
the `thor-v1` build is read directly by the engine.

**Engram row files (needed by both routes):**

```bash
# 1214 example; for 1017 use revision 1bae0e1088993b9b82de08f59de5be5a34e42170 and the 1017 shards
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
   --include "*00047-of-*" "*00048-of-*" "model.safetensors.index.json" --local-dir $SRC
V41_SRC=$SRC V41_REV=1589ebaad349c28fa53ee02584ff0b48c1728522 python3 ops/s09_engram_rowfile.py build --dst $ROWS
V41_SRC=$SRC V41_REV=1589ebaad349c28fa53ee02584ff0b48c1728522 python3 ops/s09_engram_rowfile.py verify --dst $ROWS --full
```

Check the shard file names in the index before downloading (the pattern above is illustrative). The builder is CPU
and disk only, resumable, and uses `posix_fadvise(DONTNEED)` so it does not fill unified memory with page cache.

## 5. Route C: port the CUDA engine

The engine already has runtime switches that avoid tcgen05 (`V41_TC5=0`, `V41_KQT=0`), but the tcgen05 code is in the
same build and will not compile for sm_121.

### Change list

| Step | File(s) | Change | Kind |
|---|---|---|---|
| 1 | [`cuda/scripts/build_v41.sh`](../../cuda/scripts/build_v41.sh) | `-gencode arch=compute_121a,code=sm_121a` (make it a variable). Remove `v41_tc5.cu` and `v41_kqt.cu` from `SRCS` | mechanical |
| 2 | new `kernels/v41/v41_tc5_stub.cu` | `tc5_on()` returns false; `tc5_nvfp4()` returns false; `kqt_stage_bytes`/`kqt_prep` no-ops; `kqt_run` unreachable. Force the `V41_KQT` default off at compile time in `v41_moe.cu:946` (otherwise `kqt_run` returning false aborts at `v41_moe.cu:1016`). U312's D2 experts do not use `kqt` anyway; REAP-192's Q2_K/Q3_K experts do | mechanical |
| 3 | [`kernels/v41/v41_dense.cu`](../../cuda/kernels/v41/v41_dense.cu) | Shared memory: `k_nvt` asks 200 KB (`:346`); dense tile cap 160 KB (`:221`); other opt-ins at `:263,322,325,384,1102-1140`. sm_120-family allows ~99 KB per block. Lower the caps, re-derive `mt` and `V41_NVT_KS`. Read the comment at `:222-226`: split-K is chosen from the weight shape, never from M, so decode == prefill holds; keep it that way | retune |
| 4 | [`kernels/v41/v41_moe.cu`](../../cuda/kernels/v41/v41_moe.cu) | Opt-ins at `:460` (unit sort), `:631,682,705` (K-quant), `:833,875,876` (D2 tables and MT stages). Re-size for 99 KB | retune |
| 5 | [`kernels/v41/v41_attn.cu`](../../cuda/kernels/v41/v41_attn.cu) | Opt-ins `:525-538` (sparse MLA, indexer). Re-size | retune |
| 6 | [`kernels/v41/v41_vision.cu`](../../cuda/kernels/v41/v41_vision.cu) | CUTLASS 2.x Sm80 GEMM + example-41 FMHA; smem opt-in `:54`. Should build for sm_121; check the FMHA tile fits | check |
| 7 | `kernels/v41/v41_nv_mma.cuh`, `v41_f8_mma.cuh`, `v41_kq_mma.cuh`, `v41_d2_mma.cuh`, `v41_is_mma.cuh`, `v41_sa_mma.cuh` | fp8 e4m3 `mma.sync` m16n8k16/k32, bf16/f16 `mma.sync`, `ldmatrix`, `cp.async.bulk` + mbarrier, `griddepcontrol` (PDL): all expected on sm_120-family [documented for sm_120 in [FlashInfer #3628](https://github.com/flashinfer-ai/flashinfer/issues/3628); per-instruction support on sm_121a unverified]. Compile and run the unit gates | verify |
| 8 | `v41_dense.cu:745,789` | `__cluster_dims__(8,1,1)` in `k_cnq_cl`. sm_121 lacks cluster multicast and 2-SM MMA [forum]; plain clusters are expected to work but check, and keep `V41_CNQ_CL` able to disable it | verify |
| 9 | `include/v41_dev.cuh:59-62` | `__nv_cvt_fp4x2_to_halfraw2` (hardware `cvt.rn.f16x2.e2m1x2` on sm_100a/110a). On sm_12xa it is expected in hardware; `cuda_fp4.h` emulates elsewhere. Check SASS for `F2FP` | verify |
| 10 | `src/v41_model.cu:60-96` | One `cudaMallocManaged` arena, preferred location = device, prefetch. On GB10 coherent memory this should behave as on Thor. Measure with `tools/bw_sweep.cu` and `tools/alloc_probe.cu` | re-measure |
| 11 | `src/engram_store.cpp`, `src/v41_engine.cu` | io_uring O_DIRECT into a `cudaHostRegister`ed arena; graph waits on `cuStreamWaitValue32`. All Linux/driver features; no change expected | verify |
| 12 | Optional, later | Prefill GEMMs for sm_121 via `mma.sync ... kind::mxf4nvf4.block_scale` (m16n8k64, needs **UE4M3** scales: the NVFP4 overlay already has them) to win back what tcgen05 gave Thor (A192: 580.7 vs 335.7 tok/s at 8K) | rewrite (optional) |

Kernel language: stay in CUDA C++ with inline PTX. Guard arch-specific code with
`#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)` and a runtime compute-capability
table. Assert the built arch with `cuobjdump --list-elf`: `-arch=sm_121a` can silently build plain `sm_121`.

### Order of work and the gate after each step

1. Steps 1–2, build everything. Gate: CPU gates (VERIFY T0) and `cuobjdump` shows `sm_121a`.
2. Steps 3–5 with `V41_CHECK_LAUNCH=1`. Gate: `gate_d2 --golden`, `gate_nvm`, `gate_f8m`, `gate_is_mma`,
   `gate_topk*`, `gate_sa_split`, `gate_v41_units` (VERIFY T1). Zero failures.
3. Gate: `gate_v41_golden` with `--engram` (VERIFY T2).
4. Gate: logits vs the fork's CPU backend, or vs a Thor run of the same build if you can borrow one (VERIFY T3).
5. Gate: `--repeat`, graph/no-graph, `--consistency`, `SPEC=3` vs `SPEC=0` md5-identical (VERIFY T4). Smem changes
   alter tile shapes, which is where M-exactness breaks.
6. Serve, smoke (T5), measure (T6). Only then step 12.

## 6. Memory and speed arithmetic

**Memory.** GGUF: 104.8 GB = 97.6 GiB of weights, + 0.9 GiB mmproj (optional), + 7.4 GiB DSpark drafter (optional),
+ KV (small: a 1M-token state is 1.66 GiB on the engine [measured]) + compute buffers. On Thor at 16K with the mmproj:
9.05 GiB left of ~122 GiB [measured]. Engine: build 108.3 GiB on disk, ~94 GiB weights resident with the overlay,
`start.sh` wants ~108 GiB free; the 1214 smoke ran down to 4.60 GiB free at 200K [measured]. Spark's usable memory is
similar [estimate], so expect the same tight margins. Do not load the drafter and the mmproj together on the fork
(2.82 GiB free on Thor [measured]).

**Bytes per token.** Engine: 6.49 GB/token (dense NVFP4 3.67, routed 1.88, head 0.37, FP8 remainder 0.32, glue 0.2)
[measured, [`docs/levers/PROF_U312.md`](../../docs/levers/PROF_U312.md)]. GGUF: ~7.5 GB/token [estimate: same dense and
experts, but a BF16 output head of 129,280 x 5,120 x 2 B = 1.32 GB instead of the engine's 0.37 GB NVFP4 shortlist].

**Bandwidth.** Spark ~205 GB/s measured triad [documented, [NVIDIA forum](https://forums.developer.nvidia.com/t/measured-inference-benchmarks-on-a-single-dgx-spark-same-harness-across-ollama-llama-cpp-and-vllm-notes-data-published/379766)];
Thor 230 GB/s streaming probe, 247 TMA [measured].

| Path | Ceiling | Realistic | Basis |
|---|---:|---:|---|
| Engine | 205 / 6.49 = 31.6 tok/s | **17–21 tok/s** | Thor ran at 22.96–24.9 tok/s on 230 GB/s (65% of the probe); 24.9 × 205/230 = 22.2, less for smaller smem tiles |
| Engine prefill (8K) | — | 200–300 tok/s | Thor U312 324 tok/s with tcgen05 on the dense overlay; A192 lost 42% with `V41_TC5=0` |
| Fork (GGUF) | 205 / 7.5 = 27 tok/s | **6–8 tok/s** | Thor 9.0 tok/s (tg128) × 205/247 = 7.5; llama.cpp's DSV4 graph is far from bandwidth-bound |
| Engine + DSpark K=3 | — | +15–35% | Thor: 24.9 → 29.0 at 8K on 1017, 24.08 → 32.08 on 1214 [measured] |

**Engram.** 48 random 1 KiB reads per token. Thor: 1.13–1.30 ms p50 [measured]. A desktop-class PCIe 4/5 NVMe should
be similar or better; measure with `fio --rw=randread --bs=4k --direct=1 --iodepth=16 --numjobs=1` on the row-file drive before blaming the port.

## 7. Known traps

- tcgen05/TMEM and 2-SM MMA do not exist on sm_121; CuTe DSL's tcgen05 FP4 ops exclude sm_121a [forum,
  [CUTLASS thread](https://forums.developer.nvidia.com/t/dearest-cutlass-team-when-the-hell-are-you-going-to-properly-fix-tcgen05-fp4-support-for-dgx-spark-gb10-sm121/359598)].
- `-arch=sm_121a` can become plain `sm_121` [forum, same]; use `-gencode`.
- MXFP4 (E8M0 scales) does not feed the sm_121 FP4 tensor-core path directly; it wants UE4M3-scaled NVFP4
  [forum]. U312's 77 MXFP4 super-experts would need repacking for a tensor-core prefill; decode GEMV is unaffected.
- vLLM picks FLASHINFER_CUTLASS on SM121 and breaks; irrelevant here because vLLM has no V4.1 attention backend for
  sm_121 anyway [forum].
- Unified-memory OOM: one model process at a time; `drop_caches` after a crash before reloading.
- Shared-memory requests above the cap fail at launch, silently in places. Use `V41_CHECK_LAUNCH=1`.

## 8. Two Sparks, or a 64 GB Spark

A 4-node Spark cluster runs DeepSeek V4-Flash-0731 at 55.8 tok/s decode with TP=4 [documented,
[NVIDIA forum](https://forums.developer.nvidia.com/t/deepseek-v4-flash-0731-on-a-4-node-dgx-spark-cluster-100k-token-prefill-at-2-7k-tok-s-decode-at-56-tok-s/381005)].
With two 128 GB nodes, an unpruned upstream GGUF of 2 bpw or more (UD-IQ2_XXS, ~177 GiB without Engram [estimate])
fits across llama.cpp RPC (`--tensor-split`, layer split only; no tensor parallel over RPC [documented, issue #13083]),
with Engram on one node's NVMe. That is likely a better model than U312 at the cost of a second box [untested]. U312
does not fit one 64 GB node; the engine is single-device. Not recommended.

## Sources

- Research inputs: platforms (GB10 section), kernels_runtimes (sm_120/121 notes), models (DeepSeek V4.1 section).
- [NVIDIA forum: Spark measured inference benchmarks](https://forums.developer.nvidia.com/t/measured-inference-benchmarks-on-a-single-dgx-spark-same-harness-across-ollama-llama-cpp-and-vllm-notes-data-published/379766)
- [NVIDIA forum: GB10 NVFP4 1 PFLOP](https://forums.developer.nvidia.com/t/gb10-really-does-hit-1-pflop-nvfp4-2-4-sparse-measured-with-an-open-source-tool-to-reproduce-it/373618)
- [CUTLASS sm_121 thread](https://forums.developer.nvidia.com/t/dearest-cutlass-team-when-the-hell-are-you-going-to-properly-fix-tcgen05-fp4-support-for-dgx-spark-gb10-sm121/359598)
- [FlashInfer #3628](https://github.com/flashinfer-ai/flashinfer/issues/3628)
- [vLLM DeepSeek-V4.1 recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)
- [llama.cpp b11870](https://github.com/ggml-org/llama.cpp/releases/tag/b11870), [PR #31086](https://github.com/ggml-org/llama.cpp/pull/31086)
- Repo: [`cuda/README.md`](../../cuda/README.md), [`docs/levers/PROF_U312.md`](../../docs/levers/PROF_U312.md), [`llamacpp/ENGRAM_ROWFILE.md`](../../llamacpp/ENGRAM_ROWFILE.md), model cards linked in [../README.md](../README.md)
