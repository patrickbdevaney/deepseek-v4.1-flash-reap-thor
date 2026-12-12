# DeepSeek-V4.1-Flash U312: roadmap
\n*Typeset version with the Gantt schedule: docs/roadmap/roadmap.pdf (source roadmap.tex, figures.py).*

*2026-12-07. Estimates are marked "est."; everything else is measured, with its source in the repo.*

## 1. The goal

The best version of DeepSeek-V4.1-Flash-1017 that fits and runs at interactive speed on one NVIDIA Jetson AGX Thor,
and more broadly on any 128 GB device through a llama.cpp fork.

**Approach: keep as much of the original model as possible.**
- **Experts:** U312 keeps 312 of the 384 routed experts in every layer (19% pruned).
- **Engram:** the full Engram n-gram tables stay on NVMe and are read one row per token.
- **Drafter and context:** the native DSpark drafter is kept, and the model serves up to 1M tokens of context.
- **Precision:** routed experts are about 1.75 bits per weight; dense weights are NVFP4 with GPTQ rounding.
- **Footprint:** ~105 GiB resident.

**Why we prune so little.**
- Our earlier 50% build (A192, 192 of 384 experts) looked fine on average but lost whole domains. The domain-mask
  experiments measured it:
  - RTL/Verilog suites: 30/206 for A192 vs 142/206 for a domain-anchored mask.
  - Rust: 144/300 vs 250/300.
- A generic 50% prune quietly drops what the base model knows about niche languages, hardware design and
  non-English text. So the design keeps most experts and pays for them with precision and engineering, not pruning.

## 2. Where we are

**Done and released**
- **Build:** U312 + GPTQ NVFP4 overlay, on Hugging Face (lever 1: KL to the unpruned teacher 0.490 -> 0.473).
- **CUDA engine for Thor:**
  - decode 25 tok/s, or 33 tok/s with DSpark speculative decoding;
  - prefill ~580 tok/s at 8k;
  - 1M context;
  - OpenAI and Anthropic APIs;
  - session prefix cache.
- **GGUF format pieces:** the NVFP4 scale tensors and per-pool mixed-precision experts are verified on CPU and CUDA in
  the llama.cpp fork.

**Running now (12-07 afternoon)**
- **Full GGUF conversion** (97.6 GiB; CPU; done this afternoon, est.).
- **Lever 3:** a fine-tune of only the normalisation weights against the full model's outputs, aimed at the
  degenerate output loops. It's training now, and a pre-registered gate decides release.
- **ISTA's Coder model:** downloading for the head-to-head (section 3).

**Closed**
- **Lever 2** (swapping in other experts at the same size) failed its gate twice.
- **Drafter fine-tune:** no gain; the native drafter ships.

## 3. How we compare

| Release | Experts kept | Expert precision | Size | Runs on |
|---|---|---|---|---|
| **U312 (ours)** | 312 / 384 | ~1.75 bpw (IQ1_M) | ~105 GiB + Engram on NVMe | Thor CUDA engine; llama.cpp fork |
| ISTA-DASLab GSQ-RCO Coder | 192 / 384, chosen for code/agentic | ~2.0 bpw (IQ2_XXS) | 72 GB + 110.6 GB Engram | upstream llama.cpp |
| ISTA GSQ IQ1_M (unpruned) | 384 / 384 | ~1.75 bpw | 120.7 GB + Engram | too large for Thor's GPU memory envelope |
| Sushi STQ 1.75 bpw | 384 / 384 | 1.75 bpw, trellis | 120 GiB streamed from SSD | Apple Silicon only |

**What we measured first (12-07).** For each of the 135 knowledge subdomains: the share of the original model's
expert-routing weight that lands on experts each build dropped.

| | U312 | ISTA Coder |
|---|---|---|
| Median subdomain | 6.6% | 41.3% |
| Verilog | 16.0% | 48.1% |
| Rust | 19.1% | 39.0% |
| Multilingual web text | 5.2% | 58.0% |

ISTA drops more in all 135 subdomains.

This is a structural measure, not a quality score. The pre-registered head-to-head settles quality:
- **Method:** next-token KL to the unpruned teacher, on the same Thor and the same rows, for both builds.
- **Primary hypothesis, named in advance:** U312 is closer to the teacher on Rust, Verilog and VHDL.
- **When:** the first GPU gap after lever 3 training (est. 12-08).

## 4. The path from here

Rules:
- Every step that changes weights or claims a gain is registered before its data and gated against the current best
  build.
- One GPU job at a time.
- **Measure before ruling anything out.** A step is dropped only if it is measured to take weeks of compute.

**Phase 1: ship v1 products (est. 12-09 to 12-10)**
- GGUF validation on Thor: KL against the CUDA engine on 12 rows, plus a serving and tool-call check.
- The GGUF and the llama.cpp fork are released, and the CUDA engine goes on public GitHub.
- The ISTA head-to-head is published with them.

**Phase 2: quality levers that need no retraining of experts (est. 2-4 days)**
- **Loop control.** Today U312 gets stuck repeating on 45 of 150 Rust problems (27 with lever 1). The fixes:
  - loop detection with stop-and-redraw;
  - a "terminate" steering vector;
  - a reasoning budget;
  - grammar-constrained tool calls.

  All of these work in llama.cpp too.
- **A sampling temperature fitted to the original model.**

**Phase 3: weight improvements at the same size (est. 2-4 days of GPU)**
- **Gate 0:** measure how much keeping all 384 experts would add. This decides whether bringing pruned experts back
  is worth building.
- **Router distillation**, trained together with lever 3.
- **GPTQ re-rounding of the expert weights.**
  - The IQ1_M experts were never rounded with Hessian information.
  - Same format, same size, fully portable.
  - About 1-2 days, close to the original quantisation run.
  - A one-layer pilot first.
- **GSQ-style learned rounding, measured first:** adapt GSQ to our IQ1_M grid and time one full layer on Thor. Full GSQ runs if the measured total is days and the pilot beats GPTQ.
- **Newer GPTQ rounding on the dense weights.**
- **Coverage panel v2** (registered 12-07, 20-24 GPU h est.): teacher routing on 899 subdomains and 2.22M tokens in total, to
  answer "what else did pruning drop?". It runs before v1.1 because, with Gate 0, it decides how the ~3 GiB of spare
  memory is spent: more experts, higher precision, or a hot cache. Quality scoring per subdomain (7-31 GPU h) runs after
  the evaluation. This moves the finish line by about 20 h.

**Phase 4: FINISH LINE: v1.1 + the methodology (est. 12-11 to 12-13)**
- **Screens.** Every lever is screened on 12 fixed rows in 1-2 h, against the current build.
- **One full gate.** It runs once on the combined v1.1 build: 69 long rows, the code suites with loop counts, and
  speed.
- **Release:**
  - v1.1 on Hugging Face;
  - GGUF v1.1 and the llama.cpp fork;
  - the engine;
  - METHODOLOGY.md, the full recipe with every measured step.
- **The claim:** the best model for Thor follows from the best method for producing it.

**Phase 5: proof, the attested evaluation (est. 12-12 to 12-16)**
- **Freeze:** the v1.1 hashes are signed and published before any eval data.
- **Eval:** the pre-registered PROTOCOL_V2 evaluation runs on Thor, with:
  - per-request records;
  - 1 Hz hardware telemetry;
  - a hash-chained, signed ledger;
  - a re-scoring script;
  - a reproduction challenge drawn from a public randomness beacon.

**Phase 6: bring pruned experts back (only if Gate 0 shows enough to gain)**
- Load a per-prompt set of pruned experts at prefill.
- An NVMe tier on Thor that fetches experts the router wants but that aren't resident.
- A 384-expert GGUF for PCs with a discrete GPU and 128 GB RAM, using llama.cpp's existing expert cache.

These ship as engine and fork features and do not hold the evaluation.

**Speed work, in GPU gaps throughout:**
- multi-stream decode;
- speculative-decoding tuning;
- a fused MoE decode kernel. Decode runs at ~40% of the bandwidth roofline today, against 67% on our earlier 0731 engine, so the measured headroom is real.

## 5. What we are not doing, and why

| Idea | Why not |
|---|---|
| A new REAP / re-prune | The expert choice is at its ceiling: 312 kept, 6.6% median routing dropped, and swapping experts failed twice. |
| Trellis or Hadamard-rotated expert formats | Not portable to mainline llama.cpp (Metal/Vulkan). |
| Expert merging, raising top-k, dropping layers | No evidence of gain at a 19% prune. Some cost speed. |

## 6. How the numbers can be checked

- **Before any data:** the protocol, the gates and the head-to-head rules are committed to git.
- **Freeze:** every product's hash is published before the eval runs.
- **Re-runnable:** decoding is deterministic, so anyone with a Thor can re-run any sampled item and get the same
  tokens.
- **Limits, stated up front:** no hardware root of trust; GPQA and HLE item text is never published.
