# AMD Radeon RDNA3 / RDNA4: RX 7900 XTX, RX 9070 XT, Radeon AI PRO R9700

Researched 2026-12-15. Hardware and runtime support move fast; check the linked sources. Nothing here has been run on
these cards.

## 1. Verdict

- **Does not fit one card.** U312 is 97.6 GiB of GGUF weights. 4x R9700 (128 GB) fits; 4x 7900 XTX (96 GB) needs a
  few layers' experts in system RAM; 9070 XT (16 GB) is an offload-only card.
- **Route:** our llama.cpp fork on **Vulkan or HIP**, with layer split and `-ot` expert offload, **after** verifying
  (or porting) the repeated-expert `mul_mat_id` fix, which exists only in the fork's CUDA code. **Days.**
- **Expected decode:** 4x R9700 **6–14 tok/s**; 1–2 cards + RAM offload **3–8 tok/s** [estimate].
- **Alternative:** with 192 GB+ of system RAM, the unpruned upstream quants with `-ot exps=CPU` read only ~25% more
  expert bytes per token than U312 and need no fork ([cpu-hybrid.md](cpu-hybrid.md)).
- The CUDA engine is not worth porting to RDNA (inline PTX, fp8 MMA layouts, TMA, CUTLASS; see
  [amd-instinct.md §5](amd-instinct.md#5-route-c-port-the-code) for what a HIP port involves).

## 2. What you need

| | |
|---|---|
| Cards | RX 7900 XTX gfx1100, 24 GB, 960 GB/s, WMMA fp16/bf16/int8, no FP8; RX 9070 XT gfx1201, 16 GB, ~640 GB/s, FP8 WMMA; R9700 gfx1201, 32 GB, ~640 GB/s, FP8 WMMA [documented, platforms §5] |
| Software | Linux; ROCm 7.x (gfx1201 from 7.11 preview, 7900 XTX on the 7.10 matrix) or Mesa RADV for Vulkan |
| System RAM | Enough for offloaded experts: ~2.27 GiB per layer offloaded |
| NVMe | ~203 GB for Engram row files on local NVMe (ext4/xfs), plus ~110 GB for the GGUF |

## 3. Route A: stock runtime

No stock runtime serves U312. For the unpruned model, upstream llama.cpp (b11870+) with an Unsloth/ggml-org GGUF and
`-ot 'exps=CPU'` is the stock route on a box with ≥ 192 GB RAM; ROCm support for `deepseek41` is unverified upstream,
Vulkan has DSV4 follow-ups merged [models §0]. vLLM on RDNA has no V4.1 support listed.

## 4. Route B: convert the weights

Not needed unless one of U312's types fails on your backend; then re-emit that tensor class from source (dense from
the original FP8 tensors in the `thor-v1` download) as in
[apple-silicon.md §4 (B1)](apple-silicon.md#4-route-b-convert-the-weights-u312-on-a-128-gb-mac).

## 5. Route C: port the code (fork)

Same steps as [amd-strix-halo.md §5](amd-strix-halo.md#5-route-c-port-the-code-fork-vulkan-or-hip):

1. Build: `-DGGML_VULKAN=ON`, or `-DGGML_HIP=ON -DAMDGPU_TARGETS="gfx1100;gfx1201"` (HIP compiles the ggml-cuda
   sources, so the CUDA repeated-expert fixes `c4a50729d` and `9d19db67f` should come along; RDNA4 MMQ can use
   `GGML_HIP_MMQ_WMMA` [documented, PR #17156]).
2. `test-backend-ops -b <Vulkan0|ROCm0> -o MUL_MAT_ID` with the fork's `test_mul_mat_id_pool` cases; then `-o MUL_MAT`
   and `-o GET_ROWS` for nvfp4, iq1_m, mxfp4, iq2_xxs, iq2_xs, q3_k, bf16. Port the fix to Vulkan only if it fails.
3. Run multi-GPU:

```bash
LLAMA_ENGRAM_ROWFILE_DIR=$ROWS build/bin/llama-server -m $M/DeepSeek-V4.1-Flash-1017-U312-GPTQ-00001-of-00006.gguf \
  -ngl 999 --split-mode layer -c 16384 -np 1 --jinja \
  -ot 'blk\.(3[7-9])\.ffn_(gate|up|down)_exps\..*=CPU'     # 4x 7900 XTX: 3 layers' experts in RAM; drop -ot on 4x R9700
```

4. VERIFY T3 against the CPU backend, then T5.

## 6. Memory and speed arithmetic

Bytes per token ≈ 7.5 GB [estimate from the Thor ledger + BF16 head]; routed experts ≈ 47 MB per layer per token.

| Rig | On GPUs | In RAM | Ceiling | Realistic |
|---|---:|---:|---:|---:|
| 4x R9700 (128 GB, ~640 GB/s each, sequential layer split) | 97.6 GiB | 0 | 640 / 7.5 = 85 tok/s | **6–14 tok/s** |
| 4x 7900 XTX (96 GB) | ~91 GiB | 3 layers (6.8 GiB, 0.14 GB/token) | ~100 tok/s | **6–14 tok/s** |
| 1x 7900 XTX + 128 GB RAM | dense + ~6 layers | 34 layers (77 GiB, 1.6 GB/token at ~70 GB/s = 23 ms) | ~35 tok/s | **3–8 tok/s** |

The realistic bands apply the 10–25% of ceiling that llama.cpp's DSV4 graph reached on Thor (9.0 tok/s, 24%
[measured]). Engram: 48 random 4 KiB reads per token on local NVMe, ~1.2 ms on Thor [measured].

## 7. Known traps

- ROCm consumer support is piecemeal by card and OS; check the compatibility matrix for your exact card
  [documented, platforms §5].
- Hard-coded warp-32 assumptions do not bite on RDNA (wave32) but do on CDNA; irrelevant for the fork's GPU code,
  which ggml already handles.
- FP8 on RDNA4 is blocked by software allowlists in some stacks (TransformerEngine); not used here.
- Repeated-expert `mul_mat_id`: not fixed for Vulkan in this fork. Gate it.

## Sources

- Research inputs: platforms §5 and §10, kernels_runtimes §1.1 and §1.3, models §0–1.
- [ROCm 7.10 compatibility](https://rocm.docs.amd.com/en/7.10.0-preview/compatibility/compatibility-matrix.html), [ROCm 7.11 notes](https://rocm.docs.amd.com/en/7.11.0-preview/about/release-notes.html)
- [GPUOpen: RDNA4 matrix cores](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/), [llama.cpp PR #17156](https://github.com/ggml-org/llama.cpp/pull/17156)
