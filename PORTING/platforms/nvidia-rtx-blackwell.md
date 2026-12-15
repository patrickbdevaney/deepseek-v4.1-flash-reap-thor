# NVIDIA RTX Blackwell: RTX 5090 (32 GB) and RTX PRO 6000 (96 GB), sm_120

Researched 2026-12-15. Hardware and runtime support move fast; check the linked sources. Nothing here has been run on
these cards.

## 1. Verdict

- **One RTX PRO 6000 (96 GB): does not quite fit.** The U312 GGUF is 97.6 GiB of weights; a 96 GB card has about
  89 GiB usable. Put 4–5 layers' experts in system RAM with llama.cpp's `-ot` and it runs. **Hours** of agent time.
  Decode **12–25 tok/s** [estimate].
- **Two RTX PRO 6000 (192 GB): fits** with the fork's layer split. Hours. Decode **15–30 tok/s** [estimate]. At this
  size also consider the unpruned upstream quants (Route A), which fit across two cards.
- **One RTX 5090 (32 GB): offload route only.** Dense path and ~9 layers of experts on the GPU, the rest in system RAM
  (128 GB RAM recommended). Decode **5–12 tok/s** [estimate].
- **The CUDA engine** is single-GPU and needs ~108 GiB on one device, so it does not fit any of these without new
  multi-GPU or host-offload code. **Weeks**; not recommended unless you want to build that.

## 2. What you need

| | |
|---|---|
| GPUs | RTX PRO 6000 Blackwell (Workstation or Max-Q), 96 GB GDDR7, ~1.79 TB/s; RTX 5090, 32 GB, 1.79 TB/s [documented, platforms research]. PCIe 5.0 x16. No NVLink |
| System RAM | 1x PRO 6000: ≥ 64 GB (offloaded experts ~10 GiB + OS + page cache). 1x 5090: ≥ 128 GB |
| NVMe | Local PCIe 4/5 NVMe with ~203 GB free for the Engram row files, plus ~110 GB for weights. ext4/xfs |
| Software | Linux, NVIDIA driver with CUDA 12.8+ (sm_120 support; CUDA 13 recommended), CMake, `hf` CLI |

## 3. Route A: stock runtime

**Unpruned, upstream llama.cpp** (b11870+, [PR #31086](https://github.com/ggml-org/llama.cpp/pull/31086)) on 2x PRO 6000
(about 178 GiB usable): [Unsloth 1214](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) UD-IQ1_M
(~130 GiB without Engram [estimate: 233.2 GiB total minus the ~103 GiB Engram shard]) fits with room for KV; UD-IQ2_XXS
(~177 GiB) does not leave enough room. Engram stays memory-mapped from SSD. With 4x PRO 6000, UD-Q2_K_XL (~209 GiB)
or UD-IQ3_XXS (~265 GiB) fit [estimate]. Commands follow upstream's model card; use `--split-mode layer`.

**vLLM** serves V4.1 on Blackwell datacentre parts with `FLASHINFER_MLA_SPARSE_DSV41`; sm_120 is not listed in the
[recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash), and the FP8 checkpoint (475 GiB) needs 5+ PRO 6000s
anyway [documented/estimate].

**U312 on our fork** [untested on sm_120]:

```bash
git clone -b deepseek-v4.1-reap-thor https://github.com/patrickbdevaney/llama.cpp && cd llama.cpp
CUDA_ARCH=120 thor/build.sh            # needs commit 9d19db67f or later
hf download patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF --local-dir $M
export LLAMA_ENGRAM_ROWFILE_DIR=$ROWS   # section 4 of dgx-spark.md builds them

# 2x PRO 6000: plain layer split
build-thor/bin/llama-server -m $M/DeepSeek-V4.1-Flash-1017-U312-GPTQ-00001-of-00006.gguf \
  -ngl 999 --split-mode layer -c 16384 -np 1 --jinja --mmproj $M/mmproj-DeepSeek-V4.1-Flash-1017-bf16.gguf

# 1x PRO 6000: experts of the last 5 layers to system RAM (per-pool tensor names: blk.L.ffn_*_exps.pool{p}.weight)
build-thor/bin/llama-server -m $M/...-00001-of-00006.gguf -ngl 999 -c 16384 -np 1 --jinja \
  -ot 'blk\.(3[5-9])\.ffn_(gate|up|down)_exps\..*=CPU'

# 1x RTX 5090: experts of layers 9-39 to system RAM
build-thor/bin/llama-server -m ... -ngl 999 -c 16384 -np 1 --jinja \
  -ot 'blk\.([9]|[1-3][0-9])\.ffn_(gate|up|down)_exps\..*=CPU'
```

`thor/start.sh` assumes one device and refuses to start beside other model processes; call `llama-server` directly
as above. Start without the mmproj and the DSpark drafter, then add them if memory allows. Before trusting any
output, run `test-backend-ops -o MUL_MAT_ID -b CUDA0` (the fork's `test_mul_mat_id_pool` cases must pass on sm_120).

ggml has native NVFP4 MMA on sm_120 since b8967 [documented, kernels_runtimes research]; whether the fork's base
(PR #28696 head, Sep 2026) uses it for the per-tensor-scaled dense path is unverified. Either way the result must
match the CPU backend (VERIFY T3).

## 4. Route B: convert the weights

Not needed: every GGUF type U312 uses is a native ggml CUDA type. If you want a bigger, better-than-U312 build for
192 GB, do not up-convert U312; quantize the **unpruned base** with upstream tools (`convert_hf_to_gguf.py` from the
FP8/MXFP4 checkpoint, then `llama-quantize` with an imatrix), or use a published upstream quant (Route A).

## 5. Route C: port the CUDA engine

The kernel changes are the same as for DGX Spark ([dgx-spark.md §5](dgx-spark.md#5-route-c-port-the-cuda-engine),
steps 1–12, with `-gencode arch=compute_120a,code=sm_120a`): drop the tcgen05 units (`v41_tc5.cu`, `v41_kqt.cu`),
shrink the shared-memory requests to ~99 KB (`k_nvt` 200 KB at `v41_dense.cu:346`, tile cap 160 KB at `:221`, the
D2/attention opt-ins), and re-gate.

What is new on a discrete card:

| Area | Change | Kind |
|---|---|---|
| Capacity | The engine loads everything into one `cudaMallocManaged` arena (`src/v41_model.cu:60-96`). It needs a second arena in pinned host memory for some experts, or a layer split across two GPUs (two engines' worth of state, activations hopping over PCIe once per layer boundary). Neither exists | new code (weeks) |
| Managed memory | On a discrete GPU `cudaMallocManaged` + `cudaMemAdvise(PreferredLocation=device)` + prefetch must really land in VRAM; verify with `tools/alloc_probe.cu` and `bw_sweep.cu`, or switch to `cudaMalloc` | check |
| Engram arena | `cudaHostRegister`ed host buffer read zero-copy over PCIe: 48 rows x 264 B per token, negligible | none |
| Stream memops | `cuStreamWaitValue32` is supported on discrete GPUs; eager fallback exists if refused | check |

Order of work: kernel port as for Spark (gate T0–T2 on a single-GPU subset is impossible because nothing fits one
card), so do the capacity work first, then the kernel gates, then the golden.

## 6. Memory and speed arithmetic

| | Weights on GPU | Bytes/token on GPU | Bytes/token from RAM | Ceiling | Realistic |
|---|---:|---:|---:|---:|---:|
| 2x PRO 6000, layer split | 97.6 GiB | ~7.5 GB | 0 | 1790 / 7.5 = 240 tok/s | **15–30 tok/s** |
| 1x PRO 6000, 5 layers' experts in RAM | ~86 GiB | ~7.3 GB | ~0.24 GB | RAM-bound: 0.24 GB / ~70 GB/s = 3.4 ms → ~200 tok/s | **12–25 tok/s** |
| 1x 5090, 31 layers' experts in RAM | ~29 GiB | ~6.0 GB | ~1.46 GB | 1.46 / ~70 GB/s = 21 ms → ~45 tok/s | **5–12 tok/s** |

Basis [estimate]: GGUF bytes/token ≈ 7.5 GB (dense NVFP4 3.67 GB + routed experts 1.88 GB + BF16 output head 1.32 GB
+ remainder), from the engine's measured ledger ([`docs/levers/PROF_U312.md`](../../docs/levers/PROF_U312.md)) with
the GGUF's BF16 head. Routed experts are ~47 MB per layer per token (1.88 GB / 40). Desktop dual-channel DDR5
sustains ~60–80 GB/s. The realistic bands are far below the ceilings because the fork's DSV4 graph is op-count bound:
on Thor it reached 9.0 tok/s, about 24% of the bandwidth ceiling [measured], and the sparse indexer runs as dense
ggml ops. A discrete Blackwell card runs those small ops much faster than Thor, so the fraction should be higher,
but by how much is unmeasured.

Engram reads are the same 48 random rows per token as on Thor (~1.2 ms on Thor's NVMe [measured]); a desktop Gen4/5
NVMe should match or beat that.

## 7. Known traps

- NVFP4 MoE CUTLASS grouped GEMM produced garbage on sm_120 until patched ([FlashInfer #2723](https://github.com/flashinfer-ai/flashinfer/issues/2723)); not used by llama.cpp, but relevant if you try vLLM/SGLang.
- `-arch=sm_120a` does not set the ptxas target; use `-gencode arch=compute_120a,code=sm_120a` ([FlashInfer #3628](https://github.com/flashinfer-ai/flashinfer/issues/3628)).
- ~99 KB shared memory per block: FA-style and wide-tile kernels written for 227 KB parts must shrink.
- Multi-GPU with vLLM over PCIe: custom all-reduce can hang; `--disable-custom-all-reduce` [forum, kernels_runtimes §5].
- A fork build older than `9d19db67f` runs and gives wrong U312 output on CUDA.

## Sources

- Research inputs: platforms §4, kernels_runtimes §2 and §5, models §1.
- [llama.cpp PR #31086](https://github.com/ggml-org/llama.cpp/pull/31086), [Unsloth 1214 GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)
- [vLLM DeepSeek-V4.1 recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)
- [FlashInfer #2723](https://github.com/flashinfer-ai/flashinfer/issues/2723), [#3628](https://github.com/flashinfer-ai/flashinfer/issues/3628)
- [U312 GGUF card](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF)
