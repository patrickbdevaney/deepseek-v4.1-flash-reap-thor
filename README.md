# DeepSeek-V4.1-Flash on one Jetson AGX Thor

**DeepSeek-V4.1-Flash-1214, a 763B-parameter mixture-of-experts model, running at 24 tok/s (32 tok/s with
speculative decoding) on a single 128 GB NVIDIA Jetson AGX Thor.**

This repository holds the whole pipeline behind it: calibration corpus, expert saliency, the expert solver,
quantization, a Thor-native weight format, a pure-CUDA inference server, the GGUF conversion for our llama.cpp fork,
and the record of every gate and decision.

## Latest release: DeepSeek-V4.1-Flash-1214 · 128 GB · 384E and 312E (December 2026)

| Artifact | What it is |
|---|---|
| [**DeepSeek-V4.1-Flash-1214-128GB-312E-Thor**](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-312E-Thor) | Thor-native build for the CUDA engine in [`cuda/`](cuda/): 108.3 GiB of weights plus a 3.42 GiB NVFP4 dense overlay. The fast path |
| [**DeepSeek-V4.1-Flash-1214-128GB-312E-IQ1M-GGUF**](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-312E-IQ1M-GGUF) | The same weights as a 104.8 GB GGUF in 6 shards, with the vision projector (mmproj) and an optional DSpark drafter |
| [llama.cpp fork](https://github.com/patrickbdevaney/llama.cpp/tree/deepseek-v4.1-reap-thor), branch `deepseek-v4.1-reap-thor`, tag [`v41-1214-u312`](https://github.com/patrickbdevaney/llama.cpp/tree/v41-1214-u312) | Needed for the GGUF. Stock llama.cpp, Ollama and LM Studio cannot load it |
| [**DeepSeek-V4.1-Flash-1214-128GB-384E-Thor**](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-384E-Thor) | The 312E build plus the 72 pruned experts per layer, read from NVMe on demand. Closer to the base model (top-32 KL 0.652 vs 0.751), 4% to 11% slower. Same engine: `cuda/start.sh` detects it. Result: [`docs/levers/C2_384_R16_RESULT.md`](docs/levers/C2_384_R16_RESULT.md) |
| [**DeepSeek-V4.1-Flash-1214-128GB-384E-IQ1M-GGUF**](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-384E-IQ1M-GGUF) | All 384 experts per layer for our llama.cpp fork, branch [`v41-384-tiered`](https://github.com/patrickbdevaney/llama.cpp/tree/v41-384-tiered) |

**How 312E fits in 128 GB:**

- **312 of 384 routed experts per layer**, chosen by per-domain saliency (routing mass and output norm) and a solver
  that sets the keep-set and each expert's precision together at a fixed byte budget.
- **Experts at 1.767 bits per weight on average:** 12,368 of the 12,480 kept slots are IQ1_M, a few sensitive ones are
  IQ2_XXS, IQ2_XS or Q3_K, and the 77 super-experts keep their original MXFP4 bytes.
- **An NVFP4 dense path** (attention, sparse indexer, shared expert) with GPTQ rounding.
- **Engram on NVMe:** the two n-gram tables (~203 GB) are read per token with `O_DIRECT`, a few KB at a time, and never
  enter RAM.

It is the shipped 1017 recipe (U312 + GPTQ overlay, "U312g") rerun on the 1214 checkpoint, with 1214's own prompt
encoding, tool-call format (parallel calls included), vision tower and speculative layers carried over.

### Measured on a Jetson AGX Thor

| | CUDA engine (Thor build) | llama.cpp fork (GGUF) |
|---|---|---|
| Decode, plain | **24.1 tok/s** at 8K context, **22.4** at 200K | ~8.1 tok/s (16K context) |
| Decode, speculative | **32.1 tok/s** at 8K (DSpark K=3, 2.71 tokens per verify) | ~9.1 tok/s (DSpark drafter, +14%) |
| Prefill | 311 tok/s at 8K | ~36 tok/s on short prompts; slow on long ones |
| Top-32 KL to the unpruned 1214 / top-1 agreement | 0.7511 / 0.7278 | 0.7406 / 0.7295 |
| Tool-call name and parameter tokens: KL / top-1 | 0.034 / 0.979 | — |
| Lowest free memory during the runs | 10.1 GiB plain, 4.6 GiB speculative | 11.6 GiB plain (with mmproj), 3.8 GiB with drafter |

Fidelity is teacher-forced against the unpruned DeepSeek-V4.1-Flash-1214 on 15 held-out rows (104,107 tokens; 11
tool-call, 3 multilingual, 1 knowledge). llama.cpp speeds are medians over 12 prompts with 256-token outputs.

Every release gate was registered before its data. All passed, one of them (G-KL) only under a dated owner amendment
after it failed its registered limits. The full record (registration, amendments, fixes, results) is in
[`docs/R1214.md`](docs/R1214.md), with the gate outputs in [`docs/r1214/gates/`](docs/r1214/gates/).

### Honest limits

- **No task benchmarks against the base model yet.** Only fidelity (KL, top-1) and correctness gates have run. The
  21-suite task replay against the 1017 release is next, and its results will be published whatever they show.
- **The llama.cpp path is about 3× slower** than the CUDA engine on the same weights (8.15 vs 24.08 tok/s, plain decode).
- **Tested on Jetson AGX Thor only.** DGX Spark, AMD Strix Halo and 128 GB Apple Silicon are plausible for the GGUF
  but untested; researched recipes are in [PORTING/](PORTING/README.md). The CUDA engine targets `sm_110a` only.
- **Context:** fidelity was scored on rows of up to 16,384 tokens; decode speed was measured at 8K and 200K. Quality
  beyond 16K is not evaluated.
- **G-KL failed as registered** (kl32 ≤ 0.60, top-1 ≥ 0.75). The rows are mostly tool-call rows, the highest-KL
  category on 1017 too; the build was accepted on a comparison with 1017 re-weighted to the same mix (0.7511 vs 0.8414),
  which is an estimate.
- **Known 1017 weakness, not yet measured on 1214:** looping in long code generation.

### Quick start

The model cards have the full steps. In short:

```bash
# CUDA engine (fastest; Jetson AGX Thor)
hf download patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-312E-Thor --local-dir ~/models/DeepSeek-V4.1-Flash-1214-128GB-312E-Thor
# build the two Engram row files once from the 1214 base checkpoint (see "Engram row files" on the card)
cd cuda && scripts/build_v41.sh v41_server
CKPT=~/models/DeepSeek-V4.1-Flash-1214-128GB-312E-Thor ./start.sh     # GPTQ NVFP4 overlay, DSpark K=3, 32K, port 8000
```

For llama.cpp, build the fork at tag `v41-1214-u312` and follow the
[GGUF card](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-312E-IQ1M-GGUF). The Engram row
files serve both runtimes; 1017 row files do not fit 1214.

## Reproduce the 1214 build

Everything is in [`ops/r1214/`](ops/r1214/). Each step is resumable and skips work whose verified output exists.
The steps ran unattended on one Thor, one model-loading process at a time, as queued lines of a GPU chain; run them
in this order, each detached (`systemd-run --user` or `setsid`).

| # | Step | Script | Device | Output (under `$V41_WORK_ROOT/1214`) |
|---|---|---|---|---|
| 1 | Fetch the pinned 1214 revision's small files and shards 43-46; build and verify the Engram row files from shards 47/48, keep their small tensors, delete the shards | `fetch.sh` (+ `shaverify.py`, `engram_small.py`), then `vision_sidecar.py` (vision tensors inside shards 3-34) | CPU | `engram_rows/`, `engram_small/` |
| 2 | G-ENC: prompt renderer and tool-call parser vs 1214 `encoding.py` | `g_enc.py` (uses [`ops/lib/chatenc.py`](ops/lib/chatenc.py)) | CPU | `gates/g_enc.json` |
| 3 | Calibration corpus: 14 buckets, 1,520,890 tokens, rendered with 1214's encoder, parallel-call slice, deterministic rebuild check | `corpus_x1214.py --scale 0.60 --check-rebuild` (self-test: `corpus_selftest.py`); then `touch s1/corpus_x1214/READY` | CPU | `s1/corpus_x1214/` |
| 4 | S1 teacher + saliency pass, decoder shards streamed by a prefetch ring and deleted after their layer; pass validation | `q_s1.sh` (+ `s1_prefetch.sh`) | GPU, ≤ 18 h | `s1/s03_x1214/` (teacher top-32, routing, banks) |
| 5 | Retire the pass, split the bank, position-protect, solve K=312 | `q_solve.sh` (+ `split_bank.py`, `routing_freq.py`, `demote_check.py`) | CPU | `s5/alloc_U312.json` |
| 6 | Build sweep, one decoder layer per shard download: dense + gate from the shard, expert pools, loader check, RTN NVFP4 overlay, GPTQ NVFP4 overlay; then globals, finalize, check | `q_build.sh` → `build_sweep.sh` (+ `ring.py`, `sweep.py`, `l1_subcorpus.py`); rehearse with `dry_run.sh` (layers 0-1) | GPU + CPU | `thor/KU312/` with `overlay_nvfp4/`, `overlay_nvfp4_gptq/` |
| 7 | G-KL and G-SMOKE on the engine | `q_gate.sh` (+ `g_kl.py`, `smoke.py`, `smoke_prompts.json`) | GPU | `gates/g_kl.json`, `gates/g_smoke.json` |
| 8 | Stage, card, audit, upload, verify the Thor repo | `q_up_thor.sh` (+ `hfrel.py`, `make_cards.py`, `release_audit.py`) | CPU | the HF Thor repo |
| 9 | GGUF: KV donor with 1214's template, convert, validate vs the engine, mmproj, drafter, served template/EOS/smoke/vision/drafter checks | `q_gguf.sh` (+ `gguf_tmpl_check.py`) | CPU + GPU | `gguf/full/*.gguf`, `gates/g_gguf.json`, `gates/g_draft.json` |
| 10 | Fork tag, audit, split into shards, upload, verify the GGUF repo | `q_up_gguf.sh` | CPU | the HF GGUF repo |
| 11 | Post-ship L2 task replay vs the stored 1017 U312g run (informational) | `q_l2_post.sh` | GPU | not run yet |

`bin_smoke.sh` smoke-tests the fork's prebuilt aarch64 release binary on the GGUF.

**Settings.** The scripts source [`ops/r1214/env1214.sh`](ops/r1214/env1214.sh), which pins the base revision and reads:

| variable | meaning | default |
|---|---|---|
| `V41_WORK_ROOT` | work root; the 1214 run lives in `$V41_WORK_ROOT/1214` | `$HOME/models/v41-work` |
| `V41_1214_SRC` | the 1214 base checkpoint directory | `$HOME/models/DeepSeek-V4.1-Flash-1214` |
| `V41_OK_DIR` | sha-verified download markers | `$HOME/models/v41_1214_ok` |
| `V41_ENGINE` | checkout whose `cuda/build/` holds `v41_decode` and `v41_server` for the gates | this repository |
| `V41_REPO` | this repository | the checkout the script is in |

**What you need besides this repository:**

- Hardware: a Jetson AGX Thor (128 GB) with CUDA 13 and liburing, and a local NVMe drive. Decoder shards are streamed
  a few at a time and deleted after use; every step keeps a 60 GiB NVMe floor. The Engram row files take ~203 GB and
  the unsplit GGUF ~98 GiB. The scripts use `sudo -n` (for `drop_caches`) and `systemd-run --user`.
- A Python environment at `.venv/` (torch, numpy, safetensors, tokenizers, huggingface_hub with the `hf` CLI, jinja2).
- The engine built from [`cuda/`](cuda/) (`scripts/build_v41.sh`). The gates ran the v1.1 build,
  which predates the TempQuant sampling default; set `V41_TEMPQUANT=1` to match it on sampled requests. Greedy and
  teacher-forced results are the same either way.
- Two llama.cpp checkouts, not vendored here: `llamacpp/fork-pub`, our fork at tag `v41-1214-u312` with a CUDA build in
  `build-validate/` (`q_gguf.sh` and `q_up_gguf.sh` check its code against the gated commit set), and
  `llamacpp/llama.cpp`, whose `convert_hf_to_gguf.py` writes the mmproj.
- Benchmark prompt ids for the speed arms: `python3 ops/bench/s0_mkids.py ops/logs/s0/ids 8192 200000`. They are built
  from this repository's own files, so a later checkout gives a different (same-length) prompt.
- **Inputs from the 1017 run.** The 1214 corpus reuses whole rows of the 1017 s02 corpus (`$V41_WORK_ROOT/corpus`,
  rebuilt by `ops/s02_calib_corpus.py`; provenance in [`results/work/corpus/`](results/work/corpus/)) and the S1 source
  downloads (`ops/s1/build_corpus.py`). The solver reuses 1017's quant-error proxy constants
  ([`docs/r1214/inputs/s07_alloc_1017.json`](docs/r1214/inputs/s07_alloc_1017.json); point `S5_ERR_JSON` at it).
  The dry run uses the 1017 banks as stand-ins. Step 11 needs the stored 1017 U312g L2 run.
- The G-KL row list is [`docs/r1214/inputs/gkl_rows.json`](docs/r1214/inputs/gkl_rows.json); copy it to
  `$V41_WORK_ROOT/1214/gates/` before step 7.
- The tail step of the build sweep (the 72 pruned experts per layer, for the 384E release) needs
  [`ops/c2/tail_nvme.py`](ops/c2/tail_nvme.py). [`ops/c2/c384_demote.py`](ops/c2/c384_demote.py) then picks the 15 experts per
  layer that move from memory to NVMe.
- Steps 8 and 10 upload to our Hugging Face account and push a tag to our fork. They are here as the record of how the
  release was audited and verified; point them at your own repos before running them.

The scripts write progress markers under `ops/progress/state/` and activity lines under `ops/logs/`; both are local.

## How it fits: the problem and the approach

These sections were written for 1017. 1214 has the same architecture, so they apply unchanged.

### The problem in one paragraph

V4.1-Flash-1017 has about 763B parameters:

- **Routed experts:** 384 per MoE layer, which is almost all of the weight.
- **Shared parts:** a shared expert per layer, plus MLA-style attention with a sparse indexer.
- **Engram:** two n-gram lookup tables of about 189 GiB together.

Thor has 128 GB of unified LPDDR5X memory. About 117 GiB of it is usable for one process, and it is shared by the CPU
and the GPU, so there is no separate VRAM. We measured about 247 GB/s of reachable bandwidth. Decode speed is set
almost entirely by how many bytes each token has to read. The model is several times too big, so it has to shrink by
roughly 85% without losing its mind, and still read as few bytes per token as possible.

### The approach: put each kind of weight where it costs least

| Tier | What lives there | Why it works |
|---|---|---|
| **Unified memory, read every token** | Attention and shared parts in NVFP4 (4-bit, from a separate overlay), router, head | These are read for every token, so they must be resident and compact |
| **Unified memory, read when routed** | The kept routed experts, mostly at ~1.75 bits per weight in our own **D2** format; a few "super-experts" stay MXFP4 | Each token touches 6 experts per layer, so the expert bytes dominate decode |
| **NVMe, read per token** | **Engram** tables (189 GiB), repacked into O_DIRECT row files | Engram is a lookup, not a matrix multiply. Each token reads 24 rows of 264 B per Engram layer, a few KB in all. They are fetched with io_uring while layer 0 runs, about 1.2 ms per token |
| **NVMe, read on a miss** *(planned, S8)* | **Cold tier:** pruned experts kept on disk and loaded only when a token routes to one | Soft pruning: rare topics get their experts back. Limited by a measured 0.5 GB/s budget (below) |

**Engram is why this works for V4.1 in particular.** Other 700B–1T MoE models (GLM-5.3, MiMo-V2.6-Pro, Kimi) keep
nearly all their size in experts. Experts must be multiplied, so reading them from disk costs gigabytes per token,
and we measured that streaming experts is a dead end for interactive speed. Engram's 189 GiB is a table that is
*looked up*, so it can live on the SSD for free.


## Compatibility

| Platform | State |
|---|---|
| Jetson AGX Thor (128 GB, `sm_110a`), CUDA 13 | Tested: CUDA engine and llama.cpp |
| Other CUDA GPUs with ≥ 110 GB combined GPU memory, or partial offload | Expected to work with llama.cpp (`CUDA_ARCH=<sm>`); not tested |
| vLLM, SGLang, upstream llama.cpp | Our 1214 312E, U312 and REAP-192 builds need this repo's engine or our llama.cpp fork (built on the original V4.1 PR [#28696](https://github.com/ggml-org/llama.cpp/pull/28696)). Upstream llama.cpp has supported the **unpruned** V4.1 since [b11870](https://github.com/ggml-org/llama.cpp/releases/tag/b11870) (PR [#31086](https://github.com/ggml-org/llama.cpp/pull/31086)), and vLLM/SGLang serve the unpruned checkpoints on datacentre GPUs; none of them loads our pruned files |

## Porting to other hardware

Researched (not yet tested) recipes for DGX Spark, RTX 50/40/30-series and multi-GPU rigs, H100/H200/B200, Apple
Silicon, AMD Strix Halo/Radeon/Instinct, Intel Arc and big-RAM CPU hosts: when to port our build and when an upstream
quant of the unpruned model is the better choice, with a brief for coding agents and a verification contract:
[PORTING/](PORTING/README.md).

## Repository map

| Path | Contents |
|---|---|
| [`RESULTS.md`](RESULTS.md) | Every measured result, rendered from artifacts by `ops/s13_results.py`; no hand-typed numbers |
| [`DECISIONS.md`](DECISIONS.md), [`ops/decisions/`](ops/decisions/) | Each choice, who made it, when, and the evidence |
| [`results/`](results/) | Intermediate data: JSON results, ledgers, keep-sets, masks, gate decisions, logs, corpus provenance; sha256 in [`results/MANIFEST.json`](results/MANIFEST.json) |
| [`ops/`](ops/) | Pipeline stages `s00`–`s13`, pre-registered gates, systemd units |
| [`ops/r1214/`](ops/r1214/) | The 1214 build, gates, GGUF conversion and release tooling ([order](#reproduce-the-1214-build)) |
| [`docs/R1214.md`](docs/R1214.md), [`docs/r1214/`](docs/r1214/) | The 1214 gate record: registration, amendments, fixes, results and gate JSONs |
| [`cuda/`](cuda/) | CUDA engine and OpenAI-compatible server for the Thor build |
| [`llamacpp/`](llamacpp/) | llama.cpp patches, REAP-aware converter, Engram row-file tools, GGUF ladder, follow-on plan |
| [`docs/`](docs/) | Engineering analyses (decode parity with the V4-Flash-0731 engine) |
| [`pipeline-plan/PLAN.md`](pipeline-plan/PLAN.md), [`REPORT.md`](REPORT.md), [`notes/`](notes/) | The 2026-10-19 plan and the research that chose model and recipe; `PLAN.md` wins where they disagree |

## History: the DeepSeek-V4.1-Flash-1017 releases

The project started on DeepSeek-V4.1-Flash-1017. Its builds, measurements and releases are kept below as they were
published; the 1214 release reuses the U312g recipe and the engine described here. Plans and status lines are as they
stood when written.

### Original aim

The project set out to run the best DeepSeek-V4.1-Flash-1017 that fits in a single 128 GB unified-memory computer. The
target is an NVIDIA Jetson AGX Thor, and the same constraints apply to a DGX Spark. "Best" means three things,
measured rather than assumed:

- **Closest to the unpruned model.** Measured as agreement with the original model on held-out text.
- **Fast enough to use interactively.** At least 15 tok/s at 200k context, and in practice about 25.
- **Honest about what was lost.** Every gate is written down before the data that decides it, and negative results
  are kept.

The repository holds the whole pipeline: corpus building, expert selection, quantization, a Thor-native weight format,
a pure-CUDA inference server, and the record of every measurement and decision.

### Builds

The project has gone through three generations. Each was measured against the previous one by the same scorer.

| Build | Experts per layer | Expert format | Weights in memory | State |
|---|---|---|---|---|
| **REAP-192** (A192) | 192 of 384 | Q2_K/Q3_K, ~2.85 bpw | 106.9 GiB (FP8 dense) | Released Oct 2026 (below) |
| **F-A** (FA206) | 206 | GPTQ K-quants | — | Failed its gate on 11-25: better overall, but worse on English code, finance, general and science |
| **U312** (current spine) | **312 of 384** | **D2: mostly IQ1_M (1.75 bpw)**, 77 super-experts MXFP4 | **~94 GiB** with the NVFP4 overlay | Promoted 11-26; under final evaluation (S10), not released |

#### Why U312 keeps more experts at fewer bits

Our earlier GLM-5.3 work measured that pruning an expert costs far more quality per byte saved than quantizing it,
at least in the 4-bit regime. Fake-quant replay arms at **matched bytes** (S2-lite: U256, U288, U312 and U320 against
the F-A anchor) confirmed it here: spending the byte budget on more experts at about 1.75 bpw beats fewer experts at
about 2.85 bpw. U312 is the largest keep-set that fits the expert byte ledger.

Making 1.75-bit experts fast needed a new kernel. The **D2** format stores IQ1_M/IQ2 grids as an e4m3 lattice that
the GPU decodes from shared-memory tables straight into tensor-core MMA. It streams **580–640 G weights/s**, the same
rate as the Q2_K kernel, while reading 22–33% fewer bytes ([`docs/D2_KERNEL.md`](docs/D2_KERNEL.md)). Decode is
bit-identical for any batch size M=1..8, which is what lets speculative decoding stay exact.

#### Head to head: U312 vs A192

Both builds were scored by the same engine on 23 held-out text rows (159,636 tokens), mostly tool-call transcripts
and multilingual text.

| | A192 | U312 | difference [95% CI] |
|---|---|---|---|
| kl32 to the original model (lower is better) | 1.026 | **0.718** | −0.308 [−0.472, −0.170] |
| top-1 agreement | 0.710 | **0.759** | |
| multilingual kl32 (4 rows) | 1.881 | **0.936** | −0.944 |
| tool-call (DSML) block kl32 (13 rows) | 0.149 | **0.068** | −0.081 |
| code (1 row, no noise estimate) | 0.103 | 0.113 | +0.010 |

These rows are a different, harder set than the release's confirm split, so the A192 numbers here are not comparable
with the release table below.

### The CUDA server

[`cuda/`](cuda/) is a from-scratch CUDA engine and an OpenAI-compatible server (`v41_server`) for this one model on
`sm_110a`. Its main parts:

- **Model support:** MLA attention with the sparse indexer, hash and noaux_tc routers, D2/K-quant/MXFP4 expert
  kernels, NVFP4 dense GEMVs, the Engram row store, a long-context KV arena (benchmarked at 200k tokens), and the native MTP drafter for speculative
  decoding.
- **Exact speculative decoding:** every verify width runs through M-exact kernels, so the speculative output must be
  md5-identical to plain decoding. That is a speed-gate condition, not an aspiration.
- **Measured efficiency:** the A192 build decodes at about 74% of the measured bandwidth roofline. Every speedup since
  the first working build (8.10 → 25 tok/s plain) kept greedy outputs identical
  ([`docs/ZENITH_LOOP.md`](docs/ZENITH_LOOP.md)).

Measured speeds (tok/s, one stream, greedy):

| Build | 8k plain | 8k speculative | 200k plain | 200k speculative | Prefill at 8k |
|---|---:|---:|---:|---:|---:|
| A192 | 25.0 | 32.8 | — | — | 556 |
| F-A | 25.7 | 34.3 | 23.9 | 31.7 | 556 |
| **U312** | **24.9** | **29.0** | **23.4** | **28.0** | **324** |

U312's prefill is slower because the D2 path does not yet have a batched prefill kernel. That is runbook item 10.

### How we measure

- **Teacher-forced agreement, scored by the real engine.**
  - The unpruned model's top-32 log-probabilities are cached once for every evaluation row. That teacher pass runs on
    the same Thor, layer by layer.
  - Each candidate build is then run teacher-forced through the actual CUDA engine, not a Python simulation. The
    scorer reports kl32 (KL over the teacher's top 32) and top-1 agreement per token.
  - An engine-vs-simulation control checks the harness itself (S5 G3).
- **Held-out rows only.** Rows marked held out never enter any saliency bank, imatrix, keep-set or recovery fit.
- **Row-cluster statistics.** Confidence intervals are bootstrapped over documents, not tokens. Tokens in one document
  are not independent, and buckets with fewer than 4 rows are reported but never gated on.
- **Pre-registered gates.** Each stage writes its pass rule into `docs/SPRINT_LOG.md` before the data exists.
  - A typical promotion rule: overall CI upper bound < 0, no well-sampled bucket clearly worse, and speed gates
    passing.
  - The speed gates: AR ≥ 24 tok/s at 8k, ≥ 15 at 200k, speculative md5 equal to plain, deterministic, and ≥ 2 GiB
    MemAvailable at 200k.
  - Amendments are dated and say why.
- **Negative results stay in the record.** Recent ones:

| Attempt | Result | Why it was dropped |
|---|---|---|
| S7: keep attention in FP8 instead of NVFP4 | kl32 −0.049 (better) | 8k decode fell to 20.2 tok/s. Attention is read every token, so +1.3 GiB of FP8 weights is about +22% bytes per token: a bandwidth cost no kernel can remove ([`docs/QUALITY_LEVERS.md`](docs/QUALITY_LEVERS.md)) |
| S7: shared experts in FP8, by layer band | up to −0.08 on 2 rows | +3.7 GiB per band, over the memory budget |
| S6: router-bias match toward unpruned routing | routing distance 0.057 → 0.043, kl32 −0.0004 [−0.004, +0.003] | No end-to-end effect: routing is not where U312 loses |
| Per-expert healing (release and GLM-5.3) | proxies improved | End-to-end argmax agreement did not, or got worse |

The evaluation ladder for the final build:

- **L1:** every held-out text row, U312 against F-A and A192. Running now.
- **L1b:** at least 2,000 tool-call turns, scored at the decision tokens.
- **L2:** about 900 free-running prompts across 21 suites at pinned generation settings: instruction following,
  MMLU-Pro, tool calls, code, math, finance, science and security. A loop shows up as an answer that hits its length
  cap.

### The cold tier (planned)

U312 drops 72 experts per layer. The cold tier would keep them on the NVMe drive and load one only when a token routes
to it.

- **The budget is measured.** The NVMe does about 1.9 GB/s sequential reads. But any background read stream slows the
  Engram lookups:

| Background read | Engram p95 latency |
|---|---|
| 0.5 GB/s | 1.2 ms |
| 1.0 GB/s | 2.2 ms |
| 1.5 GB/s | 4.6 ms |

- **So the cold tier gets a hard 0.5 GB/s cap.** At ~25 tok/s that is about 20–25 MB per token, about one cold-expert
  load across the whole model per token.
- **It only helps where routing to pruned experts is rare.** That covers rare topics. It cannot make a model twice as
  big fit.
- **During prefill a loaded expert serves the whole chunk,** so the cost amortizes.
- **Status:** it is scheduled after the S10 evaluation, with its own pre-registered gate.

### Other 128 GB unified-memory machines (DGX Spark)

| | Jetson AGX Thor | DGX Spark |
|---|---|---|
| Memory | 128 GB LPDDR5X unified | 128 GB LPDDR5X unified |
| GPU arch | `sm_110a` (tcgen05 available) | `sm_121a` (no tcgen05) |
| This repo | Tested | **Not tested** |

The memory plan carries over unchanged: same budget, same Engram-on-NVMe idea. The format (D2, NVFP4 overlay) is
architecture-neutral. The CUDA engine is built for `sm_110a`. A Spark build would need the kernels that use
Thor-only instructions to fall back to their non-tcgen05 paths, plus a fresh bandwidth calibration. We have not done
that yet, so treat Spark support as plausible, not shown. The llama.cpp route (GGUF REAP-192) is the more portable one
today.

A step-by-step Spark recipe (fork rebuild first, then the engine port and its gates) is in
[PORTING/platforms/dgx-spark.md](PORTING/platforms/dgx-spark.md).

### Status (2026-12-12): v1.1 released

**v1.1 = U312 with the GPTQ NVFP4 overlay** (312 of 384 experts per layer, 1.767 bpw). How it was made, what was
tested, and what did not work: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

| Artifact | State |
|---|---|
| [`U312-Thor`](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor) | Public. Recommended Thor build, served by the CUDA engine in [`cuda/`](cuda/) (8K: 24.9 tok/s plain, 29.0 with speculation; 200K: 23.4 / 28.0) |
| [`U312-GGUF`](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF) | Public. llama.cpp fork, 9.0 tok/s decode; image input (mmproj) passed its check; DSpark drafter optional (memory margin) |
| [`U312-eval-scores`](https://huggingface.co/datasets/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-eval-scores) | Public. Per-token and per-item S10 scores |
| llama.cpp fork | [`deepseek-v4.1-reap-thor`](https://github.com/patrickbdevaney/llama.cpp/tree/deepseek-v4.1-reap-thor): `thor/start.sh` defaults to U312 (vision on, no drafter) |

- **No candidate improvement passed for v1.1:** GPTQ rounding of the IQ1_M experts, norm-gain training against code
  loops, loop detection with redraw, a 3-expert swap, and 4-request batching all failed their pre-registered gates;
  learned rounding (GSQ) was skipped as too slow. Numbers are in the methodology, section 7.
- **Main known regression:** looping in long code generation (KernelBench L1 0.18 against A192's 0.32).
- **Next (v1.2):** loading pruned experts from NVMe on demand. A replay closed 0.925 (95% CI 0.897–0.960) of the
  quality gap between U312 and all 384 experts ([`docs/levers/C2A_RESULT.md`](docs/levers/C2A_RESULT.md)); the
  engine fetch path is not built yet. The pre-registered standard-benchmark evaluation
  ([`docs/eval/PROTOCOL_V2.md`](docs/eval/PROTOCOL_V2.md)) runs after v1.1.

### Released artifacts: REAP-192 (October 2026)

| Artifact | Format | State |
|---|---|---|
| [`REAP192-MXFP4`](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-MXFP4) | Safetensors, MXFP4 experts (bit-exact subset of the source) | Public. The master every other build is made from |
| [`REAP192-Thor`](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-Thor) | Thor-native layout, Q2_K/Q3_K experts, FP8 dense, 106.9 GiB | Public. Served by the CUDA server [`deepseek-v4.1-flash-cuda-server`](https://github.com/patrickbdevaney/deepseek-v4.1-flash-cuda-server) (source also in [`cuda/`](cuda/)) |
| [`REAP192-GGUF`](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF) | GGUF level L3 for llama.cpp, 85.6 GiB in 3 splits, Engram from NVMe | Public, as a near-miss release: KL 0.508 passes (≤ 0.8), top-1 0.7725 is just under the 0.78 floor (95% CI 0.712–0.829); smoke passed. L2 failed both bars and is not published |
| llama.cpp support | [`patrickbdevaney/llama.cpp@deepseek-v4.1-reap-thor`](https://github.com/patrickbdevaney/llama.cpp/tree/deepseek-v4.1-reap-thor) | Text and image input (mmproj), Engram row store, DSpark drafter (confidence-gated), `thor/start.sh`. 16K default, 32K validated |
| NVFP4 dense overlay | `overlay_nvfp4/` in `REAP192-Thor` (3.5 GiB, a separate copy; the MXFP4 master is unchanged) | Public, served by default by the CUDA server |

See [`llamacpp/NEXT.md`](llamacpp/NEXT.md) for what is left on long context.

#### Results (REAP-192)

The evaluation is a teacher-forced comparison against the unpruned model. It runs on a pre-registered confirm split
of held-out documents that no pruning or quantization decision saw: 26 documents, 185,565 scored tokens. Top-1 is
agreement with the teacher's argmax. kl32 is KL(teacher ‖ model) over the teacher's top 32 tokens. Brackets are 95%
document-cluster bootstrap intervals.

| Model (vs the unpruned teacher) | Experts | top-1 | kl32 | Release gate |
|---|---|---|---|---|
| Teacher (control) | 384 | 1.000 | 0.000 | pass |
| **REAP-192 MXFP4 master** | 192 | **0.798** | **0.441** | pass (amended, see below) |
| **REAP-192 Thor build** (Q2_K/Q3_K) | 192 | **0.776** | **0.519** | pass |
| Random 192-expert keep-set (baseline) | 192 | 0.751 | 0.542 | — |
| REAP-128 (rejected) | 128 | 0.709 | 0.803 | fail |

- **The selection criterion beats random.** Against a uniform random keep-set of the same size, the master has
  +4.7 points of top-1 (McNemar z = 48.4, 185,565 tokens). The paired kl32 difference is −0.10 [−0.22, +0.04],
  which does not exclude zero.
- **Quantization costs less than pruning.** Going from MXFP4 to the Thor build's ~2.85 bpw K-quants costs
  2.2 points of top-1. Pruning 384 → 192 costs about 20.
- **Healing did not ship.** A per-layer heal lowered NLL (−0.056 [−0.123, −0.022]) but moved the argmax away from
  the teacher (McNemar z −3.73). The released weights are unhealed. See [`RESULTS.md`](RESULTS.md).

**Selection.** Fourteen candidate keep-sets were replayed through the full model on a separate screen split
(177,810 tokens). They included HOPE at several protection levels, REAP-sum, routing mass, frequency, three random
draws, multilingual-protected variants and 128-expert variants. The shipped `hope_sum_pf0` had the best overall
kl32 (0.298). All 14 arms are in [`RESULTS.md`](RESULTS.md).

**Serving on Thor** (measured 2026-10-30 through each runtime's `start.sh`, greedy, one stream):

| | CUDA server (`REAP192-Thor`) | llama.cpp fork (`REAP192-GGUF` L3) |
|---|---:|---:|
| Decode, 256-token chat answers (code / explanation / math) | **33.1 / 25.1 / 40.2 tok/s** (DSpark K=3, default); 25.3 plain; 27.1 / 22.7 / 34.9 sampled at T=0.7 | 12.3–12.5 tok/s; 16.6–19.9 with `DSPARK=1` |
| Prefill, ~1.8K-token prompt | 398 tok/s | 159 tok/s |
| Prefill, ~6–7K-token prompt | 739 tok/s | 147 tok/s |
| Image input | no | yes |

The CUDA server's plain decode runs at about 74% of the reachable bandwidth roofline: about 7.6 GB read per token,
against 247 GB/s measured with TMA bulk copies ([`docs/zenith/LEDGER.md`](docs/zenith/LEDGER.md)). Every speedup since the first working build (8.10 tok/s) kept
greedy ids identical. The history is in [`docs/ZENITH_LOOP.md`](docs/ZENITH_LOOP.md) and [`docs/zenith/`](docs/zenith/).

#### Method (REAP-192 pipeline)

```
DeepSeek-V4.1-Flash-1017 (384 experts/layer, MXFP4 experts, 763B)
  │  s02  balanced calibration corpus, 9 domain buckets, licence-filtered
  │  s03  teacher pass on Thor: per-expert REAP saliency + HOPE interaction banks + teacher top-32 cache
  │  s04  14 candidate keep-sets → full-model replay vs teacher → hope_sum_pf0
  │  s05  bit-exact expert deletion on MXFP4                     → REAP192-MXFP4
  │  s06  heal candidate (rejected at s10)
  │  s07  GPTQ K-quant requant, per-layer Q2_K/Q3_K mix           → REAP192-Thor
  │  s09  llama.cpp GGUF ladder (imatrix, L2/L3), Engram row files → REAP192-GGUF
  │  s10  pre-registered gates on the confirm split
  └  s12  publish only what passed
```

- **Selection: HOPE.** Each expert gets a REAP-sum saliency score, and HOPE adds pairwise expert interactions
  (pᵀFp). The criterion is measured against random and frequency anchors, not assumed.
- **Pre-registration.** The gates in [`ops/s10_gates.json`](ops/s10_gates.json) were sha256-locked before the first
  evaluation. Any later change is a dated, attributed amendment in [`DECISIONS.md`](DECISIONS.md).
- **Engram on NVMe.** The Engram n-gram tables (189 GiB) are repacked into O_DIRECT row files of 48 rows per token.
  They are read with io_uring while layer 0 runs, so they never occupy unified memory
  ([`llamacpp/ENGRAM_ROWFILE.md`](llamacpp/ENGRAM_ROWFILE.md)).
- **Execution.** One Thor ran every stage unattended under systemd, one model-loading process at a time
  ([`ops/chain.sh`](ops/chain.sh), [`ops/chain2.sh`](ops/chain2.sh)).


### Getting started (1017 builds)

**llama.cpp (GGUF).** Requires a CUDA GPU or unified-memory system with enough memory for the 85.6 GiB L3 GGUF and
its runtime. You also need about 200 GB of NVMe for the Engram row files.

```bash
git clone -b deepseek-v4.1-reap-thor https://github.com/patrickbdevaney/llama.cpp && cd llama.cpp
thor/build.sh
hf download patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF --local-dir ~/models/DeepSeek-V4.1-Flash-1017-REAP192-GGUF
# Engram row files: build once from two source shards (ops/s09_engram_rowfile.py), then
thor/start.sh            # text + images;  DSPARK=1 thor/start.sh for speculative decoding
```

See [`thor/README.md`](https://github.com/patrickbdevaney/llama.cpp/blob/deepseek-v4.1-reap-thor/thor/README.md) on the
branch and the GGUF model card for the row-file commands and settings.

**Thor CUDA server (faster, text only).** It lives in
[`patrickbdevaney/deepseek-v4.1-flash-cuda-server`](https://github.com/patrickbdevaney/deepseek-v4.1-flash-cuda-server),
split from [`cuda/`](cuda/) here:

```bash
git clone https://github.com/patrickbdevaney/deepseek-v4.1-flash-cuda-server && cd deepseek-v4.1-flash-cuda-server
hf download patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-Thor --local-dir ~/models/DeepSeek-V4.1-Flash-1017-REAP192-Thor
scripts/build_v41.sh v41_server && ./start.sh      # same Engram row files as llama.cpp
```

### Limitations (1017 REAP-192)

- **Multilingual.** At 192 experts, multilingual agreement drops the most of any domain: top-1 0.52 on the screen
  split, against 0.75–0.99 elsewhere. The keep-set trades it for general and finance text. The s10 gate passed only
  after a dated owner amendment that evaluates beat-random without the multilingual bucket
  ([`DECISIONS.md`](DECISIONS.md) §1).
- **Long context is untested for quality.** No confirm-split bin past 8k tokens was adequately sampled. The CUDA
  engine runs a 64k prefill correctly, but retention at long context is unmeasured. llama.cpp runs 32K with the
  candidate-block mask (`CTX=32768 thor/start.sh`; validated 2026-10-30, non-inferior to no mask), at about 15 minutes
  per 32K-token prompt.
- **Vision.** The llama.cpp fork serves images through the mmproj in the GGUF repository. The encoder was
  golden-tested against the reference, and end-to-end image QA was spot-checked. Image-domain quality after
  pruning has not been benchmarked. The CUDA server is text only.
- **Golden layer gate.** The Thor build's layer-by-layer golden gate failed its pooled near-tie rule
  (46 disagreements, 41 of them near-ties). The owner waived it, and the build shipped on its serving gates
  ([decision record](ops/decisions/2026-10-25-golden-a192-drift-amendment.md)).
- **Evaluation scope.** All quality numbers are agreement with the teacher, not downstream task benchmarks. The
  confirm split rests on 26 documents, so per-domain figures are directional.

## Reproducing the 1017 releases

Every stage is resumable and writes its artifacts under `$V41_WORK`. `bash ops/chain.sh` followed by
`bash ops/chain2.sh` runs the exact sequence used for the REAP-192 release. The teacher pass needs the 475 GiB source
checkpoint on local storage. The per-stage logs in [`results/`](results/) record each stage's wall-clock time.

## Contributing and contact

This is a single-maintainer research repository. Issues are welcome for reproducibility problems and errors in
reported numbers. Pull requests are not being accepted yet.

## License

- **Model weights:** MIT, inherited from
  [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) and
  [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).
- **llama.cpp fork:** MIT.
- **Code in this repository:** MIT ([`LICENSE`](LICENSE)). Vendored third-party code keeps its own license
  (`cuda/include/third_party/httplib.h` and `json.hpp`, both MIT).
- **Calibration data:** licence-filtered to exclude non-commercial and share-alike sources. Per-source licences are in
  the corpus provenance under [`results/`](results/).

## Citation

```bibtex
@misc{devaney2026dsv41u312thor1214,
  title        = {DeepSeek-V4.1-Flash-1214-128GB-312E-Thor: a 312-of-384 expert (U312g) DeepSeek-V4.1-Flash-1214 for one Jetson AGX Thor},
  author       = {Patrick Devaney},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-312E-Thor}}
}

@misc{devaney2026dsv41reap,
  title  = {DeepSeek-V4.1-Flash-1017 REAP-192 for a single Jetson AGX Thor},
  author = {Devaney, Patrick},
  year   = {2026},
  url    = {https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor}
}
```

This work builds on REAP (router-weighted expert activation pruning, Lasby et al., 2025, arXiv:2510.13999) and HOPE
(interaction-aware expert pruning, arXiv:2609.18916). It also builds on DeepSeek's V4.1-Flash release and on the
llama.cpp V4.1 port in PR #28696. Prior work by the same author:
[glm-5.3-reap](https://github.com/patrickbdevaney/glm-5.3-reap) (GLM-5.3-Flash 321B → 144 experts + NVFP4, 93.6 GiB).
