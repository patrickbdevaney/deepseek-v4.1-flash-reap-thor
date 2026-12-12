---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
tags:
  - gguf
  - llama.cpp
  - deepseek
  - deepseek-v4.1-flash
  - moe
  - expert-pruning
  - iq1_m
  - nvfp4
  - engram
  - jetson-thor
---

# DeepSeek-V4.1-Flash-1017-U312-GGUF

This is the GGUF version of
[DeepSeek-V4.1-Flash-1017-U312-Thor](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor), for
llama.cpp. It holds the same weights as that build: **312 of 384 routed experts per layer** at about 1.77 bits per
weight, and the dense path from the **GPTQ NVFP4 overlay** (lever 1). The tensors were written straight from the
`thor-v1` layout. Nothing was requantized from another GGUF.

**It needs our llama.cpp fork.** Upstream llama.cpp cannot load it: it uses per-pool expert tensors, NVFP4 with
a per-tensor scale, and the Engram row store. The fork is
[`patrickbdevaney/llama.cpp`, branch `deepseek-v4.1-reap-thor`](https://github.com/patrickbdevaney/llama.cpp/tree/deepseek-v4.1-reap-thor),
at commit `9d19db67f` or later. Earlier commits on that branch have a CUDA routed-MoE bug that makes this model's output wrong
(see [Validation](#validation)).

Every number on this card was measured on one NVIDIA Jetson AGX Thor (128 GB).

## v1.1 (2026-12-12)

v1.1 is this GGUF, unchanged since 2026-12-09, plus:

- **Image input.** The vision projector `mmproj-DeepSeek-V4.1-Flash-1017-bf16.gguf` is now in this repository. It
  passed a registered check on this GGUF: 12 of 12 image questions answered exactly (see [Validation](#validation)).
- **DSpark drafter: optional, not the default.** It is 1.32× faster (median over 12 prompts), but with the mmproj
  also loaded at 16K context it left only 2.82 GiB of memory free, under the 3 GiB limit we set before measuring.
- **Start script.** `thor/start.sh` on the fork branch now defaults to this GGUF, with vision on and no drafter.

No weight change was made for v1.1. Four candidate improvements were tested against this build and none passed its
pre-registered gate: re-rounding the IQ1_M experts with GPTQ (top-1 agreement fell 0.025; at most 0.005 allowed),
training norm gains to stop code loops, a loop detector with redraw (loops 136 → 118; half was required), and a
3-expert swap (no gain). Details are in the
[methodology](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor/blob/main/docs/METHODOLOGY.md),
section 7.

## Files

| | |
|---|---|
| GGUF | 6 shards of at most 20 GB (`llama-gguf-split`), 104,842,865,344 bytes in total. Load the first shard; llama.cpp finds the rest |
| Unsplit source | one 104.8 GB file, sha256 `5a71ff1ed9a53f1e9dcd1e1b5a5a2ad91e904e5f55d26b35e5ea35f0372d96ae` |
| Vision projector | `mmproj-DeepSeek-V4.1-Flash-1017-bf16.gguf`, 972,208,160 bytes, sha256 `3cc8b721be0b9269462fa51edf76eb900bc915196efc66ae999b3618d2a4f3c3` (the base model's ViT and aligner, BF16; the same file as in the REAP192 GGUF repository) |
| DSpark drafter (optional) | not in this repository: `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` from [REAP192-GGUF](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF), 7,976,903,072 bytes. The base model's own drafter, not pruned |

| shard | bytes | sha256 |
|---|---:|---|
| `DeepSeek-V4.1-Flash-1017-U312-GPTQ-00001-of-00006.gguf` | 19,801,986,304 | `fc3dada80a488568a212d100fb273f4877743d6685d14b0b98b948b86aa25405` |
| `DeepSeek-V4.1-Flash-1017-U312-GPTQ-00002-of-00006.gguf` | 19,698,420,000 | `1f853486f5241e8f2c005f6cb4ebd2d9e5cbdc83181bea47a32f9783f2be9245` |
| `DeepSeek-V4.1-Flash-1017-U312-GPTQ-00003-of-00006.gguf` | 19,448,398,496 | `b79a37cce7babb735956c7c80110b36abbc810b50dff1b272b3d656c042c5a6b` |
| `DeepSeek-V4.1-Flash-1017-U312-GPTQ-00004-of-00006.gguf` | 19,375,730,656 | `df169982156537475eb688c02667a83787ba1acb0a9e97765b8af0c3f26c9da2` |
| `DeepSeek-V4.1-Flash-1017-U312-GPTQ-00005-of-00006.gguf` | 19,578,641,632 | `e80a4e393f039a24fe29d446518e5e514c8ba918692398027e5c7a16895537bd` |
| `DeepSeek-V4.1-Flash-1017-U312-GPTQ-00006-of-00006.gguf` | 6,939,688,256 | `eefc09f8a41379cb630f680b0ad0ff006e80a1cddb328be5cead2d908cbe2ee3` |

## What is in the GGUF

| part | type |
|---|---|
| routed experts | per-layer pools, as in the Thor build: mostly IQ1_M, with MXFP4 (bit-exact from the source), IQ2_XXS, IQ2_XS and Q3_K slots. 1.767 bpw on average |
| router | BF16, 312 rows per layer (the kept experts only) |
| attention, indexer, shared expert | NVFP4 (GPTQ overlay, bit-exact repack) plus an F32 per-tensor scale |
| embedding, output, norms, compressor | BF16 |
| hyper-connections, sinks | F32 |
| Engram `wkv` | BF16 (exact decode of the FP8 source) |
| Engram tables | **not in the GGUF**: build the row files locally (below) |
| vision tower | separate file, `mmproj-…-bf16.gguf` (above) |
| DSpark/MTP layers | separate, optional file (above) |

## Running it

```bash
git clone -b deepseek-v4.1-reap-thor https://github.com/patrickbdevaney/llama.cpp && cd llama.cpp
thor/build.sh                                  # CUDA, sm_110
hf download patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF --local-dir ~/models/DeepSeek-V4.1-Flash-1017-U312-GGUF

# Engram row files: 2 x ~101 GB on NVMe, built from shards 47/48 of the unpruned base checkpoint.
# See "Engram row files" below. Put them at ~/models/DeepSeek-V4.1-Flash-1017-U312-GGUF/engram_rows or set ENGRAM_DIR.
thor/start.sh                                  # http://127.0.0.1:8080, text + images, 16K context
```

`thor/start.sh` runs `llama-server -m <first shard> -ngl 999 -c 16384 -np 1 --jinja --mmproj <mmproj>` with
`LLAMA_ENGRAM_ROWFILE_DIR` set; these are the arguments the checks below used. Settings are in the branch's
[`thor/README.md`](https://github.com/patrickbdevaney/llama.cpp/blob/deepseek-v4.1-reap-thor/thor/README.md).

**Optional DSpark drafter.** Download `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` from
[REAP192-GGUF](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF) into the same directory
and start with `DSPARK=1 thor/start.sh`. In that mode the script leaves the mmproj out unless you set `VISION=1`,
because drafter and mmproj together left 2.82 GiB free (see [Validation](#validation)).

**Engram row files.** Build them with
[`ops/s09_engram_rowfile.py`](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor/blob/main/ops/s09_engram_rowfile.py)
from the base model's shards 47 and 48; the format is in
[`ENGRAM_ROWFILE.md`](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor/blob/main/llamacpp/ENGRAM_ROWFILE.md).
The rows are bit-identical to the teacher's. They are read per token with `O_DIRECT` (24 rows per Engram
layer per token), so they need a fast NVMe drive, not RAM.

**Sampling temperature (optional).** Multiply your usual temperature by 1.04, for example `--temp 1.04` instead of
`--temp 1.0`. In a PyTorch replay of U312 this lowered the held-out top-32 KL to the teacher by 0.015 nats (95% CI 0.006
to 0.025). It was not measured on this GGUF. Greedy decoding is unaffected.

## Validation

The GGUF passed the pre-registered `gguf_validate` gate (2026-12-09) against our CUDA engine running the same
U312 + GPTQ weights. Both were scored against the unpruned teacher on the same 12 held-out rows (86,547 tokens).

| | GGUF (llama.cpp fork) | CUDA engine (U312, GPTQ overlay) |
|---|---|---|
| top-32 KL to the teacher (nats), lower is better | **0.7648** | 0.7824 |
| top-1 agreement with the teacher | **0.7339** | 0.7327 |

The GGUF minus engine KL difference is −0.0176 (row-cluster 95% CI [−0.0337, −0.0050]). The gate allowed up to
+0.03, and the GGUF's KL is lower on every panel. Serving checks through `llama-server` also passed: plain chat
completes, both stop conditions end the turn, and a tool-call prompt returns a well-formed `tool_calls` response.

**Image input (registered check, 2026-12-12).** 12 generated images (printed strings, counts of shapes, "which bar
is tallest"), one question each, plus the fork's `tools/mtmd/test-1.jpeg` newspaper page: **12 of 12 exact**, and the
newspaper answer contains "MEN WALK ON MOON". PASS.

**DSpark drafter (registered check, 2026-12-12).** 12 text prompts, up to 256 tokens, greedy, 3 drafts per step,
`p-min` 0.5, with the mmproj also loaded:

| | measured | registered limit | |
|---|---:|---:|---|
| decode speed, drafter vs plain (median of 12) | 1.32× (range 1.10–1.48×) | ≥ 1.10× | pass |
| lowest free memory while serving | 2.82 GiB | ≥ 3 GiB | **fail** |
| serving checks with the drafter on | pass | pass | pass |

74% of drafted tokens were accepted (1,728 of 2,340), and 7 of 12 answers were byte-identical to plain decoding (a
near-tie can flip in the batched verify pass). Because the memory clause failed, the drafter is optional and not
the default. Running it without the mmproj should leave more room, but that configuration was not measured.

**Looping against the CUDA engine (registered check).** The first 40 HumanEvalPack-Rust and 20 VerilogEval items,
chat mode, greedy, 4,096 tokens: 7 loops and 11 truncations here against 11 and 14 on the CUDA engine (allowed: at
most 5 more of each). PASS. 60 items detect only a large difference; this does not show the rates are equal.

**Fixed bug.** The first validation of this GGUF failed: KL was too high, and the tool-call prompt looped on `<`
until the token limit. The cause was in the fork's CUDA `mul_mat_id` MMQ path, which sized its tile grid for
`n_tokens` rows instead of `n_tokens × n_expert_used`. It was fixed in `9d19db67f` and unit-tested
(`test-backend-ops` MUL_MAT_ID 1111/1111 CUDA == CPU). Do not use this GGUF with an older build of the branch.

## Speed on Jetson AGX Thor

Measured with `llama-bench -ngl 99 -r 3` at fork `9d19db67f`, with the GGUF and the Engram row files on NVMe:

| | tok/s |
|---|---|
| prefill, 512 tokens | 114.0 ± 1.1 |
| prefill, 2048 tokens | 114.0 ± 0.4 |
| decode, 128 tokens | 9.0 ± 0.0 |
| prefill, one 32,768-token prompt (`llama-server -c 40960`, single run) | 44.3 |
| decode right after that prompt (16 tokens, single run) | 5.7 |

Lowest free memory while serving at 16K with the mmproj loaded: 9.05 GiB.

This is much slower than the CUDA engine in the Thor repository (8K context: 24.9 tok/s plain decode, 29.0 with
speculative decoding). Use the GGUF if you need llama.cpp. On a Thor, the CUDA engine is the faster path.

## Limitations

- **Drafter memory.** The optional DSpark drafter plus the mmproj left 2.82 GiB free at 16K. Do not run other
  memory-hungry processes beside it.
- **Context.** Validation and serving checks ran at `-c 16384`. A 32K prompt was timed (above) but quality past 16K
  was not measured with this GGUF.
- **Quality numbers** are the teacher-KL and top-1 measures above. The task-level S10 results (L1, L1b, L2,
  including the code-generation looping regression) were measured on the CUDA engine with the RTN overlay; see the
  [U312-Thor card](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor). They were not
  re-measured on this GGUF.
- **Looping.** On the CUDA engine, U312 truncated 16.3% of the 21-suite L2 answers at 4,096 tokens, against 11.6%
  for REAP192-Thor. The excess is repetitive looping in code generation. On a 60-item code subset this GGUF looped
  no more than the engine (above). For long code output, use a repetition stop or a lower token limit. Two repair
  attempts failed their gates and are not in v1.1.
- **Hardware.** Only run on CUDA, on a Jetson AGX Thor. Other backends are untested. The fork carries a Metal fix for
  per-pool experts that has not been run, and Vulkan was not checked, so don't assume correct output there.
- **Validation was on the unsplit file.** The shards were not loaded and run. Their tensor names, types, shapes and
  sizes match the unsplit file, as do 72 random 4 KiB content samples, and each shard's sha256 matches the Hub's.

## Future work (not in v1.1)

- **Pruned experts on demand.** A replay that keeps U312 resident and fetches the other 72 experts per layer from
  NVMe into a small per-layer cache closed 0.925 (95% CI 0.897–0.960) of the top-32 KL gap between U312 and all 384
  experts. That is a measured simulation, not a runtime: it is planned for the CUDA engine (v1.2) and is not in
  llama.cpp.
- **Standard benchmarks.** A pre-registered comparison against the unpruned model has not run yet.

## Provenance

- **Teacher:** `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1088993b9b82de08f59de5be5a34e42170`.
- **Weights:** U312 keep-set `3c866f2d…`, GPTQ NVFP4 overlay (lever 1).
- **Fork:** `patrickbdevaney/llama.cpp` branch `deepseek-v4.1-reap-thor` @ `9d19db67f`.
- **Licence:** MIT, inherited from the base model.
