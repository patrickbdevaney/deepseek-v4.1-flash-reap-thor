# Apple Silicon: M-series Max and Ultra (Metal, MLX)

Researched 2026-12-15. Hardware and runtime support move fast; check the linked sources. Nothing in this repository
has been run on a Mac.

## 1. Verdict

| Mac | Our U312 | Unpruned upstream | Recommendation |
|---|---|---|---|
| 128 GB (M3/M4/M5 Max) | **Marginal.** 97.6 GiB of GGUF weights needs the GPU wired limit raised to ~110–118 GB, leaving macOS 10–18 GB. Needs fork fixes (below) | Does not fit (smallest is ~114 GiB + Engram) | U312 is the only full-size option; **days** of agent work; **8–18 tok/s** [estimate] |
| 192 GB (M2 Ultra) / 256 GB (M3/M5 Ultra) | Fits easily | UD-IQ1_M (~130 GiB) or UD-IQ2_XXS (~177 GiB) + Engram mmap'd from the SSD, on **stock llama.cpp** | **Try upstream first** (hours). Port U312 only if you want more headroom or speed |
| 512 GB (M3/M5 Ultra) | Fits | UD-Q4_K_XL (472 GiB incl. Engram), or mlx-vlm `oQ4e-mtp` (402 GiB) | **Upstream.** U312 has no reason to exist on this machine |

The CUDA engine does not port to Metal in any practical sense (tcgen05, fp8 `mma.sync`, inline PTX, CUTLASS, io_uring).
The Mac route for U312 is the llama.cpp fork.

## 2. What you need

| | |
|---|---|
| macOS | macOS 26.x; Xcode command-line tools; CMake |
| GPU memory limit | Default wired limit is ~75% of RAM (community-documented). Raise it for the session: `sudo sysctl iogpu.wired_limit_mb=114688` (112 GiB on a 128 GB Mac; not persistent). Leave ≥ 10 GB for macOS. Some apps cap lower regardless ([LM Studio bug](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/651)) [documented, platforms §2] |
| Storage | Internal SSD (no user-replaceable NVMe). Needs ~203 GB for the row files + ~110 GB for the GGUF (U312), or ~220–470 GB for an upstream GGUF. A Thunderbolt 5 NVMe enclosure works for storage but adds latency to the Engram random reads [estimate] |
| Bandwidth | M4 Max 546 GB/s, M5 Max 614 GB/s (40-core GPU), M3 Ultra ~819 GB/s, M5 Ultra 1.2 TB/s (rated) [documented/unverified per platforms §2] |

## 3. Route A: stock runtime (unpruned model)

**llama.cpp Metal, upstream** (b11870+, with Metal fused DSV4/GLM MoE routing
[#31615](https://github.com/ggml-org/llama.cpp/pull/31615) merged): load an Unsloth or ggml-org 1214 GGUF; Engram stays
memory-mapped (`--lazy-mode auto` for tensors over 4 GiB) and is read one row per token
[documented, models §1]. On a 256 GB Mac:

```bash
sudo sysctl iogpu.wired_limit_mb=235520          # ~230 GiB for the GPU on a 256 GB machine
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF --include "*UD-IQ2_XXS*" --local-dir $M   # check the file list first
llama-server -m $M/<first shard> -ngl 999 -c 16384 --jinja
```

Whether the whole `deepseek41` graph runs on Metal (versus partly on CPU) at the current upstream build is not
verified; run `test-backend-ops -b MTL0` and watch `GGML_SCHED_DEBUG=2`.

**mlx-vlm** (not mlx-lm): `models/deepseek_v41` with Engram, vision and native DSpark; the mlx-community
`DeepSeek-V4.1-Flash-{1017,1214}-oQ{2,2.5,3,4}e-mtp` builds (oQ2e 291.8 GiB, oQ4e 402.4 GiB, Engram 4-bit affine at
114 GiB) target it or oMLX [documented, models §1]. These fit only the 512 GB machines.

**Do not use mlx-lm for V4.1.** Its `sanitize()` drops every `.engram.` key (and vision, MTP). It loads and talks, but
it is a different, worse model, and nothing warns you [documented, [mlx-lm #1895](https://github.com/ml-explore/mlx-lm/pull/1895)].

Ollama's local V4.1 tags are MLX MXFP8 builds of 511 GB; the rest are cloud tags.

## 4. Route B: convert the weights (U312 on a 128 GB Mac)

The U312 GGUF's dense path is `GGML_TYPE_NVFP4`, and **this fork's Metal backend refuses NVFP4** in `mul_mat` and
`get_rows` (`ggml/src/ggml-metal/ggml-metal-device.m:1505,1916`). The dense matmuls then run on the CPU, with a
CPU/GPU hand-off inside every layer. Two fixes; B1 is less work, B2 is the better long-term outcome:

**B1. Re-emit the dense path in a Metal-native type, from the original FP8 tensors.** The `thor-v1` download
(`…-U312-Thor`, 1214 or 1017) contains the base model's FP8 (E4M3 + E8M0 32x32) dense tensors in
`layer-NN.safetensors`. Modify [`ops/gguf/thor2gguf.py`](../../ops/gguf/thor2gguf.py) so that its dense producer, for
`attn_q_a`, `attn_q_b`, `attn_kv`, `attn_output_a/b`, `indexer.attn_q_b` and `ffn_{gate,up,down}_shexp`, decodes those
FP8 tensors to f32 and quantizes them with ggml to **Q8_0** (near-lossless; +~3.4 GiB, which a 128 GB Mac may not have
room for) or **Q5_K/Q4_K with an imatrix** (about the NVFP4 size; you lose the GPTQ rounding and must measure the
quality change). Drop the `<name>.scale` tensors. Experts stay as they are (IQ1_M, MXFP4, Q3_K bit-exact; the
writer re-quantizes the few IQ2 slots). Also make the 1214 build this way, since the 1214 GGUF is not yet published.

**B2. Rebase the fork's U312 support onto current upstream**, which has Metal NVFP4 kernels (#32825, Nov 2026)
[documented, kernels_runtimes §3]. Upstream's `deepseek41` (PR #31086) is a different implementation from the fork's
(PR #28696 base), so this means porting four commits onto upstream's model code: per-pool routed experts
(`c0a9532b3`), the NVFP4 per-tensor `.scale` (`66726bfde`), the `mul_mat_id` repeated-expert fixes (`c4a50729d`,
`9d19db67f`, Metal `ce3082590`), and the Engram row store. **Days.** It would also let upstream load U312 on every
backend, which is the most useful port of all.

**MLX conversion of U312: not worthwhile.** MLX has no IQ1_M equivalent. Rebuilding U312's 312-expert keep-set from
the base MXFP4 experts at MLX 2-bit affine (~2.5 bpw with group scales) gives ~128 GiB of experts: too big for 128 GB,
and on a bigger Mac the unpruned model is the better use of the memory [estimate].

## 5. Route C: port the code (the llama.cpp fork on Metal)

| Step | File (fork) | Change | Kind |
|---|---|---|---|
| 1 | `src/models/deepseek41-engram-rowstore.h:14-15,50-53,124` | **Does not compile on macOS as written:** `O_DIRECT` is unguarded. Wrap in `#ifdef O_DIRECT`; on Apple open plain `O_RDONLY` and call `fcntl(fd, F_NOCACHE, 1)` so the 200 GB of random rows do not pile up in the unified page cache. `posix_memalign` + `pread` work on macOS | small fix |
| 2 | `thor/build.sh`, `thor/start.sh` | CUDA- and Linux-specific (`/proc/meminfo`, `drop_caches`). Build with `cmake -B build -DGGML_METAL=ON` and call `llama-server` directly | replace |
| 3 | `ggml/src/ggml-metal/ggml-metal-ops.cpp`, `kernels/mul_mm.metal` (commit `ce3082590`) | Repeated-expert `mul_mat_id` for the per-pool graph. **Written, never run.** Gate it: `test-backend-ops -b MTL0 -o MUL_MAT_ID` must pass every `test_mul_mat_id_pool` case for iq1_m, mxfp4, iq2_xxs, iq2_xs, q3_k | verify / fix |
| 4 | Whole graph | The fork's base predates upstream's Metal DSV4 work (#31615 and follow-ups). Run `test-backend-ops -b MTL0` for every op `src/models/deepseek41.cpp` uses (`mul_mat`, `mul_mat_id`, `get_rows`, `rope_ext`, `top_k`, `concat`, `sum_rows`, `sigmoid`, `rms_norm`, `fill`, `arange`, ...) and list what falls back to CPU | audit |
| 5 | Dense path | Route B1 or B2 above | see above |
| 6 | Speed, optional | Metal kernels for the sparse indexer and attention (they run as dense ggml ops; a 32K prompt took 12.3 min on Thor's CUDA). Use `simdgroup_matrix`; on M5, Metal 4 tensor ops for prefill | rewrite (optional) |

Kernel language: Metal Shading Language inside ggml-metal. Agents mishandle Metal-specific syntax often
([Metal-Sci, arXiv 2605.09708](https://arxiv.org/html/2605.09708)); compile and gate each kernel alone.

Gate order: T0 CPU gates (the CPU gates in `cuda/tests/*.cpp` are plain C++ and should build with clang), then
`test-backend-ops -b MTL0` (T1), then logits vs the CPU backend on the same GGUF with
`llama-perplexity --kl-divergence` (T3), then smoke (T5). See [VERIFY.md](../VERIFY.md).

## 6. Memory and speed arithmetic

**128 GB Mac, U312:** 97.6 GiB weights + KV and compute buffers (~2–4 GiB at 16K) + mmproj 0.9 GiB (optional) ≈
101–103 GiB inside the wired limit, plus whatever the Engram reads leave in cache. With the limit at 112 GiB, macOS
keeps ~16 GB. The DSpark drafter (7.4 GiB) does not fit alongside. Route B1 with Q8_0 dense adds ~3.4 GiB and likely
does not fit; use Q5_K/Q4_K.

**Bytes per token** [estimate]: ~7.5 GB with NVFP4-size dense (Thor ledger + BF16 head); ~11 GB with Q8_0 dense.

| Mac | Rated BW | Ceiling (7.5 GB/token) | Realistic, U312 on fixed fork | Realistic, upstream UD-IQ2_XXS (~9 GB/token) |
|---|---:|---:|---:|---:|
| M4 Max 128 GB | 546 GB/s | 73 tok/s | 8–15 | does not fit |
| M5 Max 128 GB | 614 GB/s | 82 tok/s | 10–18 | does not fit |
| M3 Ultra 256 GB | ~819 GB/s | 109 tok/s | 12–25 | 10–22 |
| M5 Ultra 256/512 GB | 1.2 TB/s | 160 tok/s | 15–30 | 15–30 |

Basis: the fork reached 24% of its bandwidth ceiling on Thor (9.0 tok/s) [measured]; Apple's sustained/rated ratio is
unmeasured here, so the bands apply 10–25% to the rated ceiling. The unpruned row assumes ~2.3 GB of experts + ~6 GB
of 6–8-bit dense + head per token [estimate]. No FP8/FP4 math on Apple GPUs (FP4/FP8 tensor types arrive with
macOS 27 [documented, WWDC26 session 330]): every FP4 weight is dequantized in-kernel.

**Engram on a Mac.** 48 random 4 KiB reads per token from the internal SSD. Apple quotes no latency figures; a modern
Apple SSD should serve 48 parallel reads in ~1–2 ms [estimate]. Measure with a small random-read test. On 256 GB+
Macs the 2 x 101 GB of rows can stay in page cache over time (do not set `F_NOCACHE` then).

## 7. Known traps

- **mlx-lm drops Engram** silently (above).
- **Swap, not OOM.** Over the wired limit, macOS swaps instead of killing the process; tok/s collapses with no error.
  Watch memory pressure in Activity Monitor during the first long run.
- **Silent CPU fallback** for NVFP4 in this fork's Metal backend: correct output, poor speed, and the Metal path
  itself never got tested. Check `GGML_SCHED_DEBUG=2`.
- **Metal repeated-expert fix never run** (`ce3082590`). Treat Metal U312 output as unverified until T1 and T3 pass.
- **bf16 on older chips:** M1/M2-era toolchains lack native `bfloat` in places; the GGUF's BF16 embedding and head may
  take a slower path [kernels_runtimes §1.2].
- **Clustering Macs** (RDMA over Thunderbolt 5, macOS 26.2+, MLX JACCL / exo) needs a full mesh; transport flakiness
  is reported [documented]. Not needed for U312.

## Sources

- Research inputs: platforms §2 and §10, kernels_runtimes §1.2 and §3, models §1.
- [mlx-lm #1895](https://github.com/ml-explore/mlx-lm/pull/1895), [llama.cpp #31615](https://github.com/ggml-org/llama.cpp/pull/31615), [llama.cpp PR #31086](https://github.com/ggml-org/llama.cpp/pull/31086)
- [Unsloth 1214 GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF), [ggml-org 1214 GGUF](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF)
- [Ollama DeepSeek-V4.1-Flash library](https://ollama.com/library/deepseek-v4.1-flash)
- [Apple TN3205 RDMA over Thunderbolt](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt.md)
- [WWDC26 session 330](https://developer.apple.com/videos/play/wwdc2026/330/)
- Fork source: [`deepseek41-engram-rowstore.h`](https://github.com/patrickbdevaney/llama.cpp/blob/deepseek-v4.1-reap-thor/src/models/deepseek41-engram-rowstore.h), [`ggml-metal-device.m`](https://github.com/patrickbdevaney/llama.cpp/blob/deepseek-v4.1-reap-thor/ggml/src/ggml-metal/ggml-metal-device.m)
