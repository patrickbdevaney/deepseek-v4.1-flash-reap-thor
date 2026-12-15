# CPU and CPU + one GPU: EPYC / Xeon / Threadripper with lots of DDR5

Researched 2026-12-15. Hardware and runtime support move fast; check the linked sources. Nothing here has been run on
these machines.

## 1. Verdict

- **U312 runs on any CPU today** through our fork's CPU backend (ggml's reference backend; it supports every type
  U312 uses and has none of the GPU `mul_mat_id` repeat bugs). With one NVIDIA GPU holding the dense path and experts
  in RAM, it is a **few hours** of setup.
- **But on a big-RAM server, the unpruned model is the better default.** Upstream llama.cpp (b11870+) loads the
  community GGUFs; with `-ot exps=CPU` the expert bytes read per token depend on the 6 active experts, not the 384
  stored ones, so an unpruned ~2.2-bpw quant reads only ~25% more expert bytes per token than U312, and Engram can
  live entirely in the page cache. **We have not compared the two on quality**; U312 is a pruned model (kl32 0.473 to
  the unpruned teacher on 69 held-out rows [measured]).
- **Expected decode:** 12-channel EPYC Turin + one 24 GB GPU: U312 **8–20 tok/s**, unpruned UD-Q2_K_XL **6–16 tok/s**;
  CPU only: **3–8 tok/s** [estimate].

## 2. What you need

| | |
|---|---|
| RAM | U312: ≥ 128 GB (97.6 GiB of weights). Unpruned: UD-IQ2_XXS ~177 GiB, UD-Q2_K_XL ~209 GiB, UD-Q4_K_XL ~369 GiB, Q8_0 ~376 GiB, each **plus** ~103 GiB for Engram if you want it cached in RAM [estimate: Unsloth totals minus the Engram shard]. 384 GB fits UD-Q2_K_XL with Engram cached; 768 GB fits Q8_0 |
| Bandwidth | EPYC 9005: 12 x DDR5-6400, 614 GB/s rated per socket (often 6000 in practice); Xeon 6900P with MRDIMM ~844 GB/s; Threadripper PRO 9000WX ~410 GB/s; desktop dual channel ~90–100 GB/s [documented/estimate, platforms §8] |
| GPU (optional) | Any CUDA GPU ≥ 16 GB for the dense path, KV and head (see the rtx files for arch notes) |
| NVMe | Only needed if Engram does not fit in RAM: ~203 GB of row files (U312) or the ~103 GiB upstream Engram GGUF shard, on local NVMe |

## 3. Route A: stock runtime

**Unpruned, upstream llama.cpp** [documented support; this configuration untested by us]:

```bash
# Unsloth 1214, UD-Q2_K_XL (~312 GiB incl. Engram); check the file list on the Hub first
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF --include "*UD-Q2_K_XL*" --local-dir $M
llama-server -m $M/<first shard> -ngl 999 -ot 'exps=CPU' -c 32768 --jinja -t <physical cores per socket>
# CPU only: -ngl 0
```

Engram (the `engram_embd` tensor, ~103 GiB) is memory-mapped and read one row per token; with enough RAM it ends up
in the page cache after warm-up. ktransformers has no native V4.1 support yet (only an open adapter fix,
[#2340](https://github.com/kvcache-ai/ktransformers/pull/2340)).

**U312 on the fork:**

```bash
git clone -b deepseek-v4.1-reap-thor https://github.com/patrickbdevaney/llama.cpp && cd llama.cpp
CUDA_ARCH=<your GPU, e.g. 89> thor/build.sh                  # or plain cmake -B build for CPU only
LLAMA_ENGRAM_ROWFILE_DIR=$ROWS build-thor/bin/llama-server \
  -m $M/DeepSeek-V4.1-Flash-1017-U312-GPTQ-00001-of-00006.gguf -ngl 999 -ot 'exps=CPU' -c 16384 -np 1 --jinja -t <cores>
```

The `-ot 'exps=CPU'` pattern matches the fork's per-pool tensors (`blk.L.ffn_gate_exps.pool{p}.weight`). The fork always
reads the row files with O_DIRECT, which bypasses the page cache. On a host with ≥ 512 GB RAM, caching the 203 GB of
rows is better: open without `O_DIRECT` in `src/models/deepseek41-engram-rowstore.h:50` (a one-line change
[untested]).

## 4. Route B: convert the weights

For the unpruned model, quantize from the base checkpoint with upstream's converter and `llama-quantize` + imatrix if
none of the published quants suits your RAM. Never up-convert U312.

## 5. Route C: port the code

Nothing to port for CPU: the fork's model code uses stock ggml ops. Possible work:

- NUMA: run one llama-server per socket, or `--numa distribute`, and pin threads.
- The CUDA engine has no CPU-offload path and is not the right tool here.

## 6. Memory and speed arithmetic

**Active routed-expert bytes per token** = 6 experts x 40 layers x 3 matrices x 5120 x 2304 = 8.49 B weights.
U312 at 1.77 bpw: **1.88 GB** [measured, engine ledger]. Unpruned UD-IQ2_XXS (~2.2 bpw): ~2.3 GB; UD-Q2_K_XL (~2.7 bpw):
~2.9 GB; Q4_K-class (~4.5 bpw): ~4.8 GB [estimate].

| Machine | CPU BW (sustained) | U312, experts on CPU, dense on GPU | Unpruned UD-Q2_K_XL, same split | CPU only, U312 (~7.5 GB/token) |
|---|---:|---:|---:|---:|
| EPYC Turin 12ch | ~460 GB/s | 1.88 / 460 = 4.1 ms → ceiling ~240; **8–20 tok/s** | 2.9 / 460 = 6.3 ms → ~160; **6–16 tok/s** | ceiling ~60; **3–8 tok/s** |
| Threadripper PRO 8ch | ~320 GB/s | 5.9 ms; **6–15 tok/s** | 9 ms; **5–12 tok/s** | ceiling ~43; **2–6 tok/s** |
| Desktop 2ch DDR5 | ~80 GB/s | 23 ms; **3–8 tok/s** | needs 256 GB RAM; 36 ms; **2–6 tok/s** | ~10; **1–3 tok/s** |

Sustained ≈ 75% of rated [estimate]. The GPU side (dense NVFP4 ~3.7 GB + head ~1.3 GB per token) adds ~5 ms on a
~1 TB/s card. Realistic bands sit far below ceilings because llama.cpp's DSV4 graph is op-bound (24% of ceiling on
Thor [measured]) and IQ-quant CPU dot products are compute-heavy. AMX (Xeon) helps prefill more than decode
[documented, platforms §8].

**Engram.** With ≥ 512 GB RAM, cache it: zero NVMe traffic after warm-up. Otherwise 48 random 4 KiB reads per token
from NVMe, ~1.2 ms on Thor's drive [measured].

## 7. Known traps

- NUMA: cross-socket memory traffic halves effective bandwidth; pin.
- 2026 RAM prices: a 768 GB Turin build is very expensive [documented, platforms §8].
- Thread count: use physical cores; hyperthreads hurt GEMV throughput.
- `--mlock`/`--no-mmap` choices interact with the Engram mmap on upstream; keep Engram mmap'd.

## Sources

- Research inputs: platforms §8 and §10, kernels_runtimes §3, models §1.
- [llama.cpp PR #31086](https://github.com/ggml-org/llama.cpp/pull/31086), [Unsloth 1214 GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF), [ggml-org 1214 GGUF](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF)
- [ktransformers #2340](https://github.com/kvcache-ai/ktransformers/pull/2340), [KTransformers 0.7](https://phoronix.com/news/KTransformers-0.7)
- [llama.cpp Turin discussion #11733](https://github.com/ggml-org/llama.cpp/discussions/11733)
