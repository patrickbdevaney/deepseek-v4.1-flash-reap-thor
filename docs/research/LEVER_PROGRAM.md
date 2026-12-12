# U312 lever program (owner 12-07: "do everything we can do to optimize and perfect this model")

Source: docs/research/LEVER_MAP_1207.md (159-lever sweep; §6 audit). The supervisor runs this program in order.
Every weight-changing or quality-claiming step is REGISTERED in SPRINT_LOG before its data exists, with a paired
gate against the current best build. GPU lane: one job at a time via gpuq. CPU work runs under MemoryMax 6G.

## GSQ on Thor: verdict (12-07, from the GSQ repo and arXiv 2604.18556)

- **Format.** The public GSQ is scalar only: 1-bit, 2-bit and ternary grids, plus K-quant projection in the paper
  (Q2_K and up). It has **no IQ1_M / IQ2 codebook path**. U312's experts are IQ1_M (1.75 bpw). Q2_K is 2.625 bpw,
  so 312 experts at Q2_K would not fit 128 GB. Ternary would map to ggml TQ1_0 (1.69 bpw). That is CPU and Vulkan
  only in our fork today; CUDA, Metal and our engine would need new kernels.
- **Compute.** It runs layer by layer, so memory fits Thor. But the paper reports ~24 h on 8xH200 for Kimi-K2.5
  (4096 x 4096 calibration, 10 epochs). Thor has roughly 1/4 of an H200's bf16 compute [X]. So a full run is
  **weeks on one Thor [X]**, plus a new IQ1_M-aware quantizer: research-grade work. It is tested on Hopper only.
- **What we already have:** U312's IQ1_M expert bytes are **imatrix-weighted RTN** (s5_build: "POOL384 GPTQ bytes
  when the pool type matches, else ggml imatrix RTN"). Only Q2_K/Q3_K slots got GPTQ.
- **Owner's question: is axis 1 about as long as the original quant?** For a GPTQ-class pass, yes:
  - The original s5 expert write was ~11-12 h (measured, tick 118).
  - GPTQ with the IQ1_M codebook as the rounding function (error feedback, same format, fully portable) needs one
    Hessian-collection replay (~5 h, like an s03 pass) + a GPTQ write (~12-24 h) [X]. That is roughly 1-2 days.
  - For GSQ proper: unknown until measured. The 'weeks' figure is a scaling estimate from the paper, not a Thor measurement.
- **Decision (owner 12-07: measure, don't assume):** axis 1 starts with **GPTQ-IQ1M** (wave B, same format, ~1-2 days).
  In parallel, **gsq_pilot** adapts GSQ to the D2 IQ1_M grid (Gumbel over grid entries / local-shift, initialised from
  the GPTQ-IQ1M result) and TIMES one full layer (312 experts x 3 projections) on Thor, with a reduced calibration set.
  Full GSQ = measured per-layer time x 40. It is scheduled if that total is within days and the pilot layer beats
  GPTQ-IQ1M on reconstruction + a 2-row kl32 check. It is dropped only if the measured total is impractical.

## Waves

**Wave A: inference-side, no weight change, portable. CPU now; GPU only for its gates.**
- A1. Loop detect + stop-and-redraw (host-side, engine + llama-server), with the DRY sampler as the baseline arm;
  DRY off in grammar/tool spans.
  - Gate: humanevalpack_rust loop count and pass@1 vs U312g (S10 L2 rows, same argv), exact McNemar.
  - No regression on the other L2 code suites.
- A2. TGAS termination control vector, from the existing S10 looping vs terminating traces (a hidden-state pass on
  GPU). Ships via `--control-vector`, plus one add in the engine. Same gate as A1, then combined with A1.
- A3. Reasoning-effort pinning + per-mode reasoning budget, calibrated by a ceiling pilot (memory: pilot at the
  ceiling).
- A4. DSML grammar-constrained tool calls (lazy GBNF on the envelope start; engine equivalent). Gate: tool-call
  parse failures on the agentic suite.
- A5. TempQuant: fit a global temperature/top-p to the teacher on cached rows (piggybacks on the Gate 0 pass). It
  ships as a sampling default.

**Wave B: weight-side, same bytes, after the lever 3 gate verdict. Each step is its own registered gate vs the
current best.**
- B1. **Gate 0: the U384 oracle.** kl32 of all 384 experts at the same quants (layer-streamed replay, POOL384 from
  the Seagate) on the 12 validate rows + the coverage panel.
  - It caps the whole tiering family (wave C).
  - No promise: it is a measurement.
- B2. Lever 3b: Router KD (router + noaux bias) as a joint arm with norm gains. Train on divergence-selected tokens,
  with a tail-mass bucket on the top-32 targets, and a general/multilingual-weighted mix. It reuses the lever 3
  harness and cached teacher.
- B3. **GPTQ-IQ1M:**
  - Step 1: Hessians per expert from one replay pass over the stratified calibration mix (+ multilingual and
    long-tail strata; check licences).
  - Step 2: GPTQ with the D2 IQ1_M grid as the quantizer (error feedback across columns), same bytes and format.
  - Pilot first: one layer, reconstruction error + 2-row kl32. Then the full write.
  - Gate: kl32 on the 69 L1 rows vs U312g (paired).
  - Watch: S5_GATES L5 found GPTQ bytes worse on the diagonal metric at Q2_K. The gate decides, not the proxy.
- B4. GPTAQ on the NVFP4 dense weights (same bytes), gated like lever 1.

**Wave C: bring the pruned experts back (only if B1 shows headroom).**
- C1. Per-prompt tail-expert set loaded at prefill (fixed for the generation, so spec == AR stays exact), within the
  ~3 GiB lever budget.
- C2. NVMe cold tier: fetch threshold on gate weight, prefetch from the DSpark drafter, one I/O scheduler shared
  with Engram.
- C3. A U384-tiered GGUF for discrete-GPU PCs with 128 GB RAM (upstream `--moe-cache-mib`).
- C4. Resident stand-ins for pruned experts (constant, then low-rank), if C1/C2 miss too often.

**Wave D: speed.** Multi-stream (ENGINE_BATCH_DESIGN §7.8 measurement first), spec tuning (adaptive K, typical
acceptance), and the fused MoE megakernel (decode is at ~40% of roofline vs 67% on 0731; owner 12-07: days of
engineering, not weeks). **Rule (owner 12-07): a step is dropped only if it is MEASURED to take weeks of compute.** Engineering time is agent time (24/7), not human-team time. These run in GPU gaps and never block A-C.

## Release and eval order

- **v1 products ship as planned:** the GGUF + fork (after gguf_validate) and the engine on GitHub. They are useful
  now, and later builds re-use them.
- **Freeze + the attested PROTOCOL_V2 eval move to after waves A and B** (the "v1.1" build = U312 + every passed
  lever). The eval must measure the best model, and its 32-46 GPU hours should run once.
  - Estimate: +4-8 days on the eval date [X].
- The H2H-ISTA comparison runs in the next GPU gap regardless (it positions v1), and is re-run on v1.1 before the
  release cards.
- Wave C/D items that are not done by the v1.1 freeze ship later as engine/fork features. They do not hold the
  eval.

[X] = estimate. Measured values cite their source.

## Finish line (owner 12-07)

"If it's the best methodology to produce the best possible model of this to run on Thor, then it simply is the best
model." The finish line is **v11_release**: the v1.1 build (U312 + every lever that passed its screen) on HF, GGUF v1.1
+ fork, the engine, and docs/METHODOLOGY.md (the recipe, with every measured step). The attested PROTOCOL_V2 eval comes
after it, as proof.

**Fastest structure** (schedule: ops/progress/plan.py, live page):
- **Screens, not per-lever full gates.** Each lever gets a registered paired screen vs U312g on the 12 validate
  rows (86.5k tokens, ~1-2 h), plus the Rust loop subset where loops are the target.
- **One full gate.** It runs once, on the combined v1.1 (L1 69 rows + L2 code suites with loop counts + guards
  + 8k speed: the registered lever 3 gate items).
- **CPU work overlaps the GPU lane:** loopguard, the engine speed work, the Gate-0 / GPTQ-IQ1M code and
  METHODOLOGY.md are all built while the GPU runs.
- **Nothing is dropped on an estimate:** full GSQ is decided by the measured one-layer gsq_pilot.
- **Projected finish line:** ~12-10 to 12-12 [X]. Proof (evals) ~12-12 to 12-15 [X].
- **Screen results so far:** lever 3 (L3c, norm-gain KD) **FAIL** 12-08 (d kl32 +0.027 [-0.121, +0.186] vs U312g;
  reported: Rust loops 2 vs 27/150, top-1 +0.021): not in v1.1. docs/screens/L3c.md.
