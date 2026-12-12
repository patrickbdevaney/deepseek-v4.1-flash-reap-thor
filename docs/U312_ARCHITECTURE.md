# DeepSeek-V4.1-Flash-1017 U312 on one Jetson AGX Thor

**Architecture, serving stack, follow-on work, and why it matters.** Patrick Devaney, 2026-12-03.

Every number here is measured on a Jetson AGX Thor and copied from the project's reports, unless it is marked
*(est.)* or *(plan)*. Model: [huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor).
Pipeline and server code: [github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor).

## 1. The result in one paragraph

DeepSeek-V4.1-Flash-1017 is a ~763B-parameter mixture-of-experts model (384 routed experts per layer, 6 active plus 1
shared, about 16.4B active per token), with large n-gram "Engram" tables, a vision tower, and built-in speculative
layers. U312 runs it on **one 128 GB unified-memory device** as follows:

- It keeps **312 of 384 experts in every layer (81%)**.
- It stores them with a hybrid of 1.77-bit average quantization and bit-exact source precision for the most important
  experts.
- It serves the dense path from a 4-bit NVFP4 overlay.
- It reads the 203 GB of Engram tables per token from NVMe instead of RAM.

On the Thor it decodes at **24.9 tok/s (29.0 with speculation) at 8k context and 23.4 / 28.0 tok/s at 200k**, single
stream. It is closer to the unpruned model than the earlier 192-expert build on every pre-registered measure.

## 2. The base model and the memory problem

| Component | What it is | Where it lives in U312 |
|---|---|---|
| Routed experts | 40 layers × 384 experts, top-6 routing | **RAM**: 312 per layer kept, 90.9 GiB |
| Shared expert, attention (MLA with sparse indexer), norms, router | Read every token | **RAM**: NVFP4 overlay, 3.42 GiB |
| Engram tables | Two hashed n-gram embedding tables, 202,758,040,592 bytes | **NVMe**: O_DIRECT row store, read per token |
| Speculative layers (DSpark/MTP) | 3 layers | RAM, unchanged |
| Vision | ViT + aligner, BF16 | RAM, unchanged |
| KV cache | The model's own compressed latent KV, trained with FP4 + E4M3 scales per 16 values | RAM. The engine reproduces the trained format. 1M tokens of attention state = **1.66 GiB** (measured on the A192 build) |

- **The constraint:** the Thor has 128 GB of unified memory and roughly 117 GiB is usable for the model process after
  the OS. The routed experts alone are hundreds of GB at their source precision.
- **The two moves that close the gap:**
  1. **Move Engram to NVMe.** Engram is looked up by n-gram hash, a few rows per token, so it suits an SSD: measured
     p95 latency is 1.2 ms per token with a 0.5 GB/s background stream.
  2. **Compress the experts** with a light prune plus a hybrid quantization.

## 3. Why a light prune with very low bits, instead of a deep prune

The earlier published build (A192) kept 192 of 384 experts at ~2.85 bits. U312 spends **about the same bytes** to keep
312 experts at ~1.77 bits.

- **The principle (measured in this project and on GLM-5.3):** at matched bytes, low-bit quantization of *more*
  experts beats keeping *fewer* experts at higher precision.
  - Quantization adds noise to every expert, so answers get slightly fuzzier.
  - Pruning deletes experts, so whatever knowledge only those experts held is gone. Evals do not show which domains
    lost it.
- **Owner's design rule:** a slightly noisier answer is acceptable; silently losing a subject is not.

| | A192 (old) | **U312** |
|---|---|---|
| Experts kept per layer | 192 / 384 (50%) | **312 / 384 (81%)** |
| Expert precision | ~2.85 bpw | **1.767 bpw** average |
| L1 kl32 to the base (lower = closer) | 0.764 | **0.490** |
| L1 top-1 agreement | 0.743 | **0.793** |

## 4. The U312 build in detail

### 4.1 Which experts are kept

- **Saliency bank.** Five calibration passes (S1 a–e) ran the unpruned model over a domain-stratified corpus. They
  recorded per-expert routing mass and output norms. The calibration kept tool calls; the A192 calibration had
  stripped them.
- **Solver.**
  - Per-layer allocations were solved under two constraints: total expert bytes at or under the cap
    (97,564,262,400 B), and the predicted loss in every domain bucket at or under A192's.
  - The arms were U256, U288 and U312. U320 cannot fit: at most ~312.3 per layer once the super-experts are protected.
- **Selection by measurement, not proxy.** The cheap proxy preferred 288. A layer-streamed engine-replay test
  (S2-lite) and then the full S10 evaluation chose **U312**.
- **Super-experts.** 77 experts carry outsized activations. They are kept **bit-exact in their source MXFP4**, never
  re-quantized.

### 4.2 Precision mix of the 12,480 kept expert slots

| Format | Slots | Role |
|---|---:|---|
| IQ1_M (1.75 bpw) | 12,359 | The bulk |
| MXFP4 (source, bit-exact) | 77 | Super-experts |
| IQ2_XXS / IQ2_XS | 27 / 13 | Sensitive experts |
| Q3_K | 4 | Most sensitive |
| **Total** | **12,480** | **97,564,262,400 B (90.9 GiB), 1.767 bpw** |

- Expert weights were re-quantized from the source with imatrix-weighted rounding. GPTQ error feedback is used only
  for the dense overlay (4.3); a GPTQ pilot for the IQ1_M experts is queued.
- The IQ1/IQ2 pools use our "D2" decode tables. The IQ1 grid is ggml's own; the IQ2 grids have re-fitted magnitudes.

### 4.3 The dense path: NVFP4 overlay

- Attention, the indexer and the shared expert are read in full on **every** token, so their bytes set decode speed.
  Decode reads about 6.3 GB per token. **+1 GB of always-read weights costs about 3.5–4 tok/s.**
- U312 serves them as a separate 3.42 GiB NVFP4 overlay directory (`overlay_nvfp4/L00..L39`). The source FP8/BF16
  tensors stay untouched on disk, so the overlay can be A/B-tested and swapped without touching the master weights.
- Since 2026-12-03 (lever 1, gate PASS) the recommended overlay is `overlay_nvfp4_gptq/`: the same format, bytes and
  kernels with GPTQ-rounded codes (RTN scales kept). Held-out kl32 0.4901 → 0.4730, d −0.0172 [−0.0244, −0.0103];
  8K decode 25.16 → 25.08 tok/s (measured, `docs/levers/LEVER1_RESULT.md`). The RTN overlay stays for S10
  reproducibility; `cuda/start.sh` picks the GPTQ one when present.

### 4.4 Memory ledger on the Thor

| Item | Size |
|---|---:|
| Routed experts | 90.9 GiB |
| Dense overlay | 3.42 GiB |
| Embeddings, router, norms, speculative layers, vision | the rest of the ~94 GiB resident weights |
| KV / attention state | ~1.7 GiB per 1M tokens (trained FP4 format) |
| Engram | 0 GiB RAM (NVMe) |
| Spare after the engine is resident | ~3 GiB budget for levers. 10.5 GiB MemAvailable was measured with the engine resident (12-03) |

- Size on disk: 111.75 GiB (the build plus the overlay). The served set is smaller, because the overlay replaces the
  dense source tensors at load.
- A headless boot would free another 1.5–2 GiB *(est.)*.

## 5. The serving stack

**A custom CUDA engine for sm_110a (Jetson AGX Thor), CUDA 13, liburing:**

- `v41_server` exposes an OpenAI-style `/v1/chat/completions` endpoint with streaming, tool calls (DSML grammar) and
  image input.
- **Expert GEMV kernels** for the IQ1/IQ2 D2 pools, MXFP4 and Q3_K. Per-layer pooled dispatch over mixed formats.
- **Engram store:** O_DIRECT NVMe row reads through io_uring, overlapped with compute. NVMe measured at ~1.87 GB/s
  sequential and 2.25 GB/s random QD16.
- **DSpark speculation (K=3):** the base model's own speculative layers. Output was token-identical to plain decoding
  in our tests.
- **Prefix cache:** within a session, a new turn reuses the KV for everything it shares with the previous context.
  Only the new tokens are prefilled. This makes agent loops practical.
- **Safety rails for unified memory:** one model process at a time through a GPU queue, a memory floor, and no
  co-running.

### Measured performance (one stream, greedy)

| Context | Plain decode | With DSpark K=3 | Prefill |
|---|---:|---:|---:|
| 8k | 24.9 tok/s | 29.0 tok/s | 324 tok/s |
| 200k | 23.4 tok/s | 28.0 tok/s | 360 tok/s |

- A cold 200k-token prompt takes about 9–10 minutes to prefill.
- With the prefix cache, a typical agent turn adds only its new tokens.
- At 1M context the attention state is small (1.66 GiB). The real cost there is cold prefill, about 45 minutes. A
  persistent prefix cache that survives across sessions is planned.

## 6. How it was evaluated (S10, pre-registered)

| Level | What | U312 | A192 |
|---|---|---|---|
| L1 | Teacher-forced closeness, 69 held-out rows, 521,895 tokens (kl32 / top-1) | **0.490 / 0.793** | 0.764 / 0.743 |
| L1b | Tool-call decision tokens, 2,122 calls (kl32 / top-1) | **0.0649 / 0.9447** | 0.1469 / 0.9198 |
| L1b | Tool-argument values | **0.1022 / 0.9122** | 0.2328 / 0.8721 |
| L2 | 21 suites, 2,472 items, domain pool pass | **0.460** | 0.407 |
| L2 | Guard pool (IFEval, MMLU-Pro, tool format) | **0.816** | 0.744 |
| L2 | Truncated at cap (looping) | 0.163 | **0.116** |

- Every U312−A192 difference above has a CI or p-value excluding zero.
- **Known regression:** looping on long code generation. All of the excess truncation is in code-generation suites,
  and KernelBench L1 drops to 0.18 from 0.32. Outside code generation U312 truncates *less* than A192.
- **Still open:** comparisons against the unpruned base on generation benchmarks, and against other models. The new
  standard protocol (see *Standard eval protocol*) covers both.

## 7. Follow-on quality work (ordered, each with a pre-registered gate)

1. **GPTQ-rounded NVFP4 overlay.** Same bytes and same speed; better rounding of the dense path. **PASS and
   released 12-03**: d −0.0172 kl32 [−0.0244, −0.0103], speed unchanged (see 4.3).
2. **Sensitive-expert upgrades.** Move the most damaging IQ1_M experts to IQ2/Q2_K. ~3 GiB buys about 1,200 upgrades
   (~10% of kept experts) *(est.)*. This must fit the memory ledger and needs NVMe scratch freed first.
3. **Distillation repair adapter (the looping fix).** A small LoRA-style adapter trained to match the base model's
   output distribution, including on the build's own free-running samples. Gate: held-out kl improves, L2 pass does not
   drop, loop rate falls. **Must ship.**
4. **Selective FP8** on the few dense tensors with the best quality gain per byte, within about −0.5 tok/s.
5. **Harness guards** (repetition stop, length retry). A backstop only.
6. **Speed that funds precision:** speculation and batched decode raise effective throughput. Some of that headroom can
   be spent on precision without dropping below the floor.

Released results get a new revision of the same model repo under the same pre-publication audit.

## 8. Coverage check and the cold tier (dropped experts pulled from NVMe)

**Coverage check *(plan)*.**

- During an unpruned teacher pass over 150–300 subdomains, record how much of the *base model's own* router mass lands
  on the 72 dropped experts per layer.
- Measure per-subdomain closeness on the same pass.
- This either shows that no subject was lost, or names the one that was.

**Cold tier *(plan)*.**

- **What it is.** The 2,880 dropped expert slots (72 × 40 layers, 7.74 MB each at IQ1_M) sit on NVMe.
- **How it works.**
  - **Skip-on-miss.** If the router picks a dropped expert that is not cached, that token proceeds exactly as U312
    does today. Decode never waits for the disk.
  - **Background fill.** The miss queues an asynchronous read, capped at 0.5 GB/s so Engram latency stays protected
    (measured p95: 1.2 ms at 0.5 GB/s, 2.2 at 1.0, 4.6 at 1.5).
  - **RAM cache.** Fetched experts stay in a small cache, so a Rust or Verilog session warms up its own rare experts
    within a few tokens and then uses them at full speed. ~3 GiB holds ~400 cold experts, ~14% of all dropped slots
    *(est.)*.
  - **Priority** comes from the coverage check: the experts the base relies on for otherwise-exposed subdomains.
- **Effect.** U312 becomes effectively unpruned *for whatever the session is about*, at no decode stall.
- **Conditions.**
  - Prove memory headroom against OOM before enabling it.
  - The cache competes with lever 2 for the same spare bytes; the ledger decides.
  - Outputs depend on cache state, so it is evaluated warm and cold.

## 9. GGUF + llama.cpp release *(plan)*

**Why:** GGUF on llama.cpp is how most people run local models: AMD Strix Halo 128 GB, Mac 128 GB, DGX Spark and other
unified-memory or GPU machines. The Thor build stays the fastest, but the GGUF is how the model gets adopted.

| Topic | Plan |
|---|---|
| Fork | Our llama.cpp fork already carries the V4.1 patches: two-level candidate-block mask, vision projector, conversion registration, indexer score transposes. The A192 GGUF is the precedent |
| Expert formats | IQ1_M (ggml grid), MXFP4, Q3_K are native ggml types, so those convert nearly directly. Byte-compatibility of our IQ1_M pools is to be verified. The 40 IQ2 slots use re-fitted grids and get re-quantized to stock IQ2, so the GGUF runs on every backend, not only CUDA |
| Mixed types per layer | ggml stores a layer's experts as one single-type tensor. Options: split each layer's experts into per-type tensors with a patched MoE dispatch, or promote small pools to one type per layer. The choice depends on how many backends the patch must cover |
| Dense path | NVFP4 overlay → a stock type (Q4_K/Q5_K, or NVFP4 where upstream supports it). Slightly larger |
| Engram | Memory-mapped row files on NVMe, or a fork patch for direct row reads. Not counted in RAM |
| KV | The model's compressed latent KV in the fork's format. Verify memory per token at 200k and 1M |
| Fit | ~110 GiB of weights is tight on 128 GB machines: tune mmap, context size, ubatch and warmup per platform. Macs need the GPU wired-memory limit raised |
| Cold tier | Candidate for the custom checkout, under the same no-stall rule |
| Gate | Built, run and measured on the Thor (prefill, decode, KL against the U312 engine) before any upload |

## 10. Why it matters

- **Scale on one box.** A ~763B-parameter frontier-class open model, with 81% of its experts and all of its Engram
  memory, runs on **one 128 GB unified-memory device**. No multi-GPU server and no cloud.
- **Interactive, not a stunt.**
  - Many "huge model on a PC" demos stream weights from SSD at a few tokens per second, or slower.
  - U312 is memory-resident, and only the small Engram lookups and (planned) cold experts touch NVMe.
  - It holds 23–29 tok/s single stream from 8k to 200k context, with fast prefill and prefix caching. That is the
    regime an agent harness needs: our measured Claude Code workload has a median context of ~192k tokens.
- **Room for long context.** The trained compressed KV keeps 1M tokens of attention state under 2 GiB.
- **Provenance and rigor.**
  - Every cut decision is pre-registered and measured: which experts, what precision, and why.
  - Pruned weights are never presented as unpruned quality.
  - Per-item scores are public.
  - The known regression (code-generation looping) is stated first and is being fixed.
- **Honest scope.** It is the closest-to-base DeepSeek-V4.1-Flash build that fits one Thor. Claims against the
  unpruned base and against other models (GLM-5.3-Flash, MiMo, Qwen, Ergo, frontier closed models) wait for the
  standard eval protocol.

## Appendix: key artifacts

- Model card and weights: `patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor` (keep-set `U312@3c866f2d`).
- Scores: `patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-eval-scores`.
- Reports in the repo: `docs/S10_WRITEUP.md`, `docs/S10_L2.md`, `docs/S10_L1B.md`, `docs/QUALITY_LEVERS.md`,
  `docs/EVAL_PROTOCOL.md`.
