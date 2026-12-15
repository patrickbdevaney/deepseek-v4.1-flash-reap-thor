# AMD Strix Halo (Ryzen AI Max+ 395, gfx1151, 128 GB) and Gorgon Halo (192 GB)

Researched 2026-12-15. Hardware and runtime support move fast; check the linked sources. Nothing here has been run on
these machines.

## 1. Verdict

- **Strix Halo 128 GB: fits tightly** (97.6 GiB of U312 GGUF weights against ~110–120 GiB GPU-reachable after TTM
  tuning). Same memory class as Thor, a quarter less bandwidth.
- **Works today on the CPU backend** of our fork (correct, slow: **2–5 tok/s** [estimate]). **The GPU route needs one
  verified fix**: the fork's per-pool expert graph has a repeated-expert `mul_mat_id` fix on CUDA only. Test it on
  Vulkan and HIP; port the fix if the test fails. **Days** of agent time. GPU decode **4–9 tok/s** [estimate].
- **Gorgon Halo 192 GB:** U312 fits comfortably, and so does the unpruned **UD-IQ1_M** (~130 GiB + Engram mmap'd) on
  **stock upstream llama.cpp**. Try upstream first (hours); we have not compared the two.
- The CUDA engine does not port here at reasonable cost (inline PTX, fp8 tensor cores RDNA 3.5 lacks, CUTLASS).

## 2. What you need

| | |
|---|---|
| Memory setting | Keep the BIOS VRAM carve-out small (0.5 GB) and raise the TTM/GTT limit: `ttm.pages_limit` / `ttm.page_pool_size` in 4 KiB pages; 112 GiB ≈ 29,360,128 pages (`amd-ttm` tool) [documented, [ROCm Strix Halo guide](https://rocm.docs.amd.com/en/latest/how-to/system-optimization/strixhalo.html)]. GTT defaults to ~50% of RAM. A 112 GB driver cap has been reported [forum]. Needs a recent kernel with the KFD limit fixes |
| llama.cpp UMA bug | An APU detection bug capped usable memory at MemAvailable ([llama.cpp #18159](https://github.com/ggml-org/llama.cpp/issues/18159)); check whether the fork's base (Sep 2026) has the fix |
| NVMe | M.2 PCIe 4.0 typical. ~203 GB free for Engram row files + ~110 GB for the GGUF. ext4/xfs (O_DIRECT) |
| Software | Linux, Mesa RADV (Vulkan) or ROCm 7.x with gfx1151, CMake, `glslc` for Vulkan |
| Bandwidth | Strix Halo 256 GB/s rated, ~215–230 GB/s measured [forum, [llama.cpp #10879](https://github.com/ggml-org/llama.cpp/discussions/10879)]; Gorgon Halo ~273 GB/s [estimate: 256-bit x 8533 MT/s] |

## 3. Route A: stock runtime

**Unpruned, upstream llama.cpp** (b11870+): on Gorgon Halo 192 GB, Unsloth `UD-IQ1_M` (~130 GiB without Engram
[estimate: 233.2 GiB total minus the ~103 GiB Engram shard]) with Engram memory-mapped from NVMe. On Strix Halo 128 GB
nothing unpruned fits (UD-IQ1_S needs ~114 GiB resident plus KV and OS). Upstream status on Vulkan: the DSV4 path has
Vulkan follow-ups merged (#34092); on ROCm it is unverified [models §0]. Use `--no-mmap` for the weights on ROCm
(mmap loading reported "catastrophic" [forum]), but Engram depends on mmap upstream, so check how the build handles
that combination.

Framework lists DeepSeek V4-Flash-0731 UD-IQ2_XXS at 90.9 GB on the 128 GB model [documented, platforms §3]; that is
the older, Engram-less V4 model.

**U312 on our fork, CPU backend: works today** [untested on this machine; CPU is ggml's reference backend and supports
every U312 type]:

```bash
git clone -b deepseek-v4.1-reap-thor https://github.com/patrickbdevaney/llama.cpp && cd llama.cpp
cmake -B build -DGGML_NATIVE=ON && cmake --build build -j --target llama-server llama-perplexity test-backend-ops
LLAMA_ENGRAM_ROWFILE_DIR=$ROWS build/bin/llama-server -m $M/DeepSeek-V4.1-Flash-1017-U312-GPTQ-00001-of-00006.gguf \
  -ngl 0 -c 16384 -np 1 --jinja -t 16
```

## 4. Route B: convert the weights

Not needed for the CPU route. For the GPU route the GGUF types are all present in the fork's Vulkan backend (NVFP4,
IQ1_M, MXFP4, IQ2, Q3_K) [inventory]. If a type proves broken on your backend, re-emit just that part from source as
described in [apple-silicon.md §4 (B1)](apple-silicon.md#4-route-b-convert-the-weights-u312-on-a-128-gb-mac): dense
from the original FP8 tensors in the `thor-v1` download, never from the NVFP4 overlay.

## 5. Route C: port the code (fork, Vulkan or HIP)

**Vulkan is the recommended GPU backend on Strix Halo** (often 2–25% faster than ROCm for decode [documented,
[Phoronix](https://www.phoronix.com/review/amd-rocm-7-strix-halo/3)]).

| Step | Where (fork) | Change | Kind |
|---|---|---|---|
| 1 | build | `cmake -B build -DGGML_VULKAN=ON` (or `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151`) | mechanical |
| 2 | `tests/test-backend-ops.cpp` | Run `test-backend-ops -b Vulkan0 -o MUL_MAT_ID`. The fork's `test_mul_mat_id_pool` cases build exactly the per-pool pattern (one expert repeated within a token). If they pass for iq1_m, mxfp4, iq2_xxs, iq2_xs, q3_k, the backend already handles U312 | test first |
| 3 | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` + `vulkan-shaders/mul_mm*.comp`, `mul_mat_vec*` with ids | If step 2 fails: port the semantics of the CUDA fixes. `c4a50729d` lets an expert repeat within a token; `9d19db67f` sizes the tile grid for `n_tokens x n_expert_used` rows instead of `n_tokens` (an expert can own up to `n x n_used` rows). Find the equivalent row-count assumption in the Vulkan id-gather / dispatch sizing | port fix |
| 4 | HIP alternative | ggml-hip compiles the ggml-cuda sources, so the CUDA fixes should carry over. NVFP4 on HIP has no known PR [kernels_runtimes §3]: run `-o MUL_MAT -o GET_ROWS` for nvfp4 | test |
| 5 | `-o MUL_MAT`, `-o GET_ROWS` for nvfp4, bf16 | NVFP4 is in the fork's Vulkan backend; RDNA 3.5 has no FP4/FP8 matrix hardware, so it dequantizes in the shader | test |
| 6 | Whole model | `test-backend-ops -b Vulkan0` (all ops), then VERIFY T3 against the CPU backend with `llama-perplexity --kl-divergence` | gate |

Kernel language: GLSL compute shaders in ggml-vulkan. Do not write new shaders until step 2 has shown a failure.

## 6. Memory and speed arithmetic

**Memory (128 GB):** 97.6 GiB weights + ~2–4 GiB KV/compute at 16K + mmproj 0.9 GiB (optional) ≈ 101–103 GiB of GTT.
Leave ≥ 8 GiB for the OS. The DSpark drafter (7.4 GiB) does not fit beside it. Use O_DIRECT for Engram (the fork does)
so the row reads do not grow the page cache in the same unified memory.

**Speed** [estimate]: bytes per token ≈ 7.5 GB (dense NVFP4 3.67 + routed 1.88 + BF16 head 1.32 + rest; from the
Thor ledger, [`docs/levers/PROF_U312.md`](../../docs/levers/PROF_U312.md)).

| | BW | Ceiling | Realistic | Basis |
|---|---:|---:|---:|---|
| Strix Halo, Vulkan | ~220 GB/s | 29 tok/s | **4–9 tok/s** | the fork ran at 24% of ceiling on Thor CUDA [measured]; Vulkan on an untuned graph likely lower |
| Strix Halo, CPU only | ~100–120 GB/s reachable by the CPU [estimate] | ~15 tok/s | **2–5 tok/s** | IQ1_M/NVFP4 CPU dot products are compute-heavy |
| Gorgon Halo, Vulkan | ~273 GB/s rated | 36 tok/s | 5–10 tok/s | as above |
| Gorgon Halo, upstream UD-IQ1_M | ~273 GB/s | ~30 tok/s (~9 GB/token) | 4–9 tok/s | unpruned, ~2.3 GB of experts + ~6 GB dense per token |

**Engram:** 48 random 4 KiB reads per token; Thor's NVMe does them in 1.13–1.30 ms p50 [measured]. A PCIe 4 M.2
drive should be similar.

## 7. Known traps

- **TTM/GTT limits and the 96 GB BIOS carve-out ceiling.** Do not use the carve-out; raise TTM [documented].
- **llama.cpp UMA cap bug** (#18159) [documented].
- **mmap on ROCm** reported very slow; `--no-mmap` [forum].
- **Repeated-expert `mul_mat_id`** not fixed in Vulkan/HIP in this fork; gate it first.
- **Unified memory:** one model process at a time. A second loader can push the system into OOM or a GPU reset.

## Sources

- Research inputs: platforms §3 and §10, kernels_runtimes §1.1, §1.3, §3 and §4.3, models §0–1.
- [ROCm Strix Halo optimization](https://rocm.docs.amd.com/en/latest/how-to/system-optimization/strixhalo.html)
- [llama.cpp #18159](https://github.com/ggml-org/llama.cpp/issues/18159), [#10879](https://github.com/ggml-org/llama.cpp/discussions/10879), [#15021](https://github.com/ggml-org/llama.cpp/discussions/15021)
- [Phoronix ROCm 7 on Strix Halo](https://www.phoronix.com/review/amd-rocm-7-strix-halo/3), [Level1Techs Strix Halo notes](https://forum.level1techs.com/t/rocm-can-only-use-half-of-the-unified-memory-on-my-strix-halo/253152)
- [Unsloth 1214 GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF), [llama.cpp PR #31086](https://github.com/ggml-org/llama.cpp/pull/31086)
