# Intel Arc: B580, Arc Pro B60 / B60 Dual, Arc Pro B70 (Battlemage)

Researched 2026-12-15. Hardware and runtime support move fast; check the linked sources. Nothing here has been run on
Intel GPUs.

## 1. Verdict

- **Does not fit one card** (12–32 GB vs 97.6 GiB of U312 weights). 4x Arc Pro B70 (128 GB) fits tightly; 2x B60 Dual
  (96 GB) needs a few layers' experts in RAM; a single card is offload-only.
- **Route:** our llama.cpp fork on **Vulkan** (more robust than SYCL for MoE models [forum]), after gating, and if
  needed porting, the repeated-expert `mul_mat_id` fix that the fork has only for CUDA. Then check that IQ1_M and NVFP4
  work on the backend. **Days to weeks**, because two unverified backend features stack up.
- **Expected decode:** 4x B70 **4–10 tok/s**; 1 card + RAM offload **2–6 tok/s** [estimate].
- Honest alternative: on a host with 192 GB+ RAM, unpruned upstream quants with experts on CPU
  ([cpu-hybrid.md](cpu-hybrid.md)) avoid every Intel-GPU unknown.
- The CUDA engine does not port here (inline PTX, CUTLASS, fp8 tensor cores Battlemage lacks).

## 2. What you need

| | |
|---|---|
| Cards | Arc Pro B70 32 GB, ~608 GB/s; Arc Pro B60 24 GB (Dual: 2x 24 GB on one board), ~456 GB/s [unverified]; B580 12 GB [documented/unverified, platforms §6]. XMX: INT8/FP16/BF16, no FP8/FP4 [unverified] |
| Software | Linux, recent `xe`/i915 driver, Mesa ANV (Vulkan) or oneAPI 2025+ (SYCL) |
| NVMe | ~203 GB for the Engram row files on local NVMe (ext4/xfs), plus ~110 GB for the GGUF |

## 3. Route A: stock runtime

No stock runtime serves U312. Intel's `llm-scaler-vllm` (B70 since PV 1.4) has no V4.1 support listed. Upstream
llama.cpp's `deepseek41` on SYCL is unverified [models §0]; on Vulkan, follow-up work is merged. For the unpruned
model, `-ot exps=CPU` with a big-RAM host is the stock route.

## 4. Route B: convert the weights

If IQ1_M or NVFP4 is unsupported or wrong on your backend:

- **Dense NVFP4** → re-emit from the original FP8 tensors in the `thor-v1` download as Q8_0 or Q5_K
  ([apple-silicon.md §4 (B1)](apple-silicon.md#4-route-b-convert-the-weights-u312-on-a-128-gb-mac)).
- **IQ1_M experts** (12,359–12,368 of the 12,480 expert slots) have no lossless substitute. If the backend cannot
  run IQ1_M, keep those layers' experts on the CPU (`-ot`), or abandon U312 for an unpruned upstream quant. Do not
  re-quantize IQ1_M to another 1–2-bit type.

## 5. Route C: port the code (fork)

| Step | Change | Kind |
|---|---|---|
| 1 | Build `-DGGML_VULKAN=ON` (or `-DGGML_SYCL=ON` with oneAPI) | mechanical |
| 2 | `test-backend-ops -b Vulkan0 -o MUL_MAT_ID`: the fork's `test_mul_mat_id_pool` cases. If they fail, port the CUDA fixes' semantics (`c4a50729d`: an expert may repeat within a token; `9d19db67f`: size the tile grid for `n_tokens x n_expert_used` rows) into ggml-vulkan's id-gather dispatch; see [amd-strix-halo.md §5](amd-strix-halo.md#5-route-c-port-the-code-fork-vulkan-or-hip) | test / port fix |
| 3 | `-o MUL_MAT`, `-o GET_ROWS` for iq1_m, nvfp4, mxfp4, iq2_xxs, iq2_xs, q3_k, bf16. IQ1_M on SYCL is partial [kernels_runtimes §3, unverified] | test |
| 4 | Full `test-backend-ops -b Vulkan0`, then VERIFY T3 (logits vs the CPU backend on the same GGUF) | gate |
| 5 | Multi-GPU: `--split-mode layer`, plus `-ot 'blk\.(3[7-9])\.ffn_(gate|up|down)_exps\..*=CPU'` where VRAM is short | run |

## 6. Memory and speed arithmetic

Bytes per token ≈ 7.5 GB [estimate from the Thor ledger + BF16 head, [`docs/levers/PROF_U312.md`](../../docs/levers/PROF_U312.md)].

| Rig | BW per GPU | Ceiling | Realistic |
|---|---:|---:|---:|
| 4x B70, layer split | ~608 GB/s | ~80 tok/s | **4–10 tok/s** |
| 1x B70 + 128 GB RAM (~31 layers' experts in RAM, ~1.46 GB/token at ~70 GB/s) | | ~45 tok/s | **2–6 tok/s** |

The bands are lower than for NVIDIA/AMD at the same bandwidth because the Intel backends are the least exercised on
large MoE graphs [documented: "beta at best", [StorageReview](https://www.storagereview.com/review/intel-arc-pro-b70-review)].

## 7. Known traps

- SYCL is reported fine for dense models and broken for hybrid/MoE ones; Vulkan more robust [forum,
  [bentech](https://bentech.substack.com/p/running-local-llms-on-intel-arc-pro)].
- Multi-GPU needed container tweaks in Puget's tests [documented, [Puget](https://www.pugetsystems.com/labs/articles/intel-arc-pro-b70-multi-gpu-ai-inference-performance/)].
- Silent CPU fallback for unsupported types: check `GGML_SCHED_DEBUG=2`.

## Sources

- Research inputs: platforms §6, kernels_runtimes §1.3–1.4 and §3, models §0.
- [llama.cpp SYCL docs](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/SYCL.md)
- [Phoronix llm-scaler-vllm PV 1.4](https://phoronix.com/news/intel-llm-scaler-vllm-pv-1.4)
