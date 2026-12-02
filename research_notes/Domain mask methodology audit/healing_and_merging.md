# Healing after expert pruning, and merging instead of dropping

Research date: 2026-11-02. Web research only; nothing was run locally.
Scope: (A) how much recovery training buys at a fixed kept-expert set; (B) whether merging beats
dropping at the same kept count, given our bit-exact MXFP4 master constraint.
Thor cost arithmetic assumes our planned training engine at 70-140 tok/s, which is 6.0-12.1M tokens/day.
**[EXTRAP]** marks an extrapolation from someone else's setting to ours.

---

## 0. Bottom line for the 10-day window

1. **Ship the masks unhealed. Selection stays the lever.** No source shows healing reliably closing a
   50% domain gap on a small budget. Measured recovery at 1.5-3M tokens is about 0-50% of the gap,
   depending on scope. The near-parity results needed about 100M tokens (SlimWise), which is 8-16
   Thor-days per mask.
2. **Do not train routers alone.** On REAP-pruned models it recovers almost nothing (+0.17 to +0.23 pp,
   two independent tables). Routers are only worth training inside a larger scope, at 1/10 the LR.
3. **Our stage-F scope is supported by the evidence.** LoRA on attention and shared expert, plus routers
   and norms, with routed experts frozen, KD plus CE, and served unmerged. Two changes: (a) add a
   residual-mass bucket to the top-32 KD; (b) train against the exact K-quant serving weights.
4. **Don't merge.** At 50%, REAP-style dropping beats parameter merging on generative tasks in every
   source that calibrates REAP properly, including the pro-merging REAM paper. Merged experts would
   also break the bit-exact master and need a second quantization.
5. **Worth a later look, and compatible with bit-exactness:** "reassign, don't drop" methods.
   ConMoE remaps pruned slots onto kept experts. MoNE replaces a pruned expert with its constant mean
   output. Neither writes new expert weights. Both need a server change, and evidence so far is mostly
   on MC benchmarks with small gains.

---

## 1. Healing after pruning: the measured evidence

### 1.1 Cost-normalized study of post-compression adjustment (the most direct study)
- Hyeon and Do, "Beyond Retraining-Free MoE Compression: A Cost-Normalized Study of Post-Compression
  Adjustment", arXiv 2609.06076 (v1 2026-09-05, v2 2026-09-29, EMNLP 2026 main).
  https://arxiv.org/abs/2609.06076
- Setting: Qwen3-30B-A3B-Instruct-2507 (REAP, HC-SMoE) and gemma-4-26B-A4B-it (AIMER, M-SMoE).
  Retention 50%, 62.5% and 75%. 28 benchmarks. Adjustment data: 3,000 C4 examples, 1 epoch, on 2xH200.
- Macro-average over 28 benchmarks: original 48.37, compressed 39.01, full FT 42.50. **Full FT recovers
  37.3% of the gap.**

  | Strategy | Gain (pp) |
  |---|---|
  | Full FT | +3.49 |
  | Router + all experts FT | +2.31 |
  | Full KD | +2.19 |
  | Router-only FT | +0.23 |
  | Router-only KD | +0.17 |

- By retention ratio (Table 9; the score scale is 0-1):

  | Retention | Compressed | Full FT | Full KD | Router-only FT |
  |---|---|---|---|---|
  | 50% | 0.346 | 0.359 | 0.358 | 0.333 |
  | 62.5% | 0.388 | 0.423 | 0.410 | 0.390 |
  | 75% | 0.435 | 0.493 | 0.467 | 0.455 |

  **At 50% retention, full FT recovered only +0.013. Router-only FT made the model worse (-0.013).**
  Recovery is worst exactly where we operate.
- Other findings: causal-LM FT beat token-level KD at matched scope, and is cheaper because it needs no
  teacher forward pass. Widening the trained scope beyond the experts helped. Math and coding barely
  moved, and for pruning they decreased slightly under full FT on C4.
- Caveat for us: C4 adjustment data is off-domain for our use case. Their math and code numbers suggest
  general-text healing does not help domain generation. **[EXTRAP]** Healing data must be domain plus
  agentic, not generic.
- Verdict: **KEEP** the plan to train more than the router. **CHANGE**: never train routers alone. Set
  expectations: at 50% with small budgets, expect a minority of the gap back.

### 1.2 Router KD: router-only recovery
- Hyeon and Do, "Is Retraining-Free Enough? The Necessity of Router Calibration for Efficient MoE
  Compression", arXiv 2603.02217 (2026-02-10). https://arxiv.org/html/2603.02217
- Method: KL on output-token distributions, with only the router parameters trainable (0.04% of
  Qwen3). Data: 3,000 C4 samples of 512 tokens (about 1.5M tokens), 1 epoch, LR 5e-5, about 2 h on
  Qwen3-30B.
- REAP at 62.5% retention on Qwen3-30B-A3B-Instruct-2507, unhealed vs Router KD: MBPP 0.622 vs 0.618;
  HumanEval-instruct 0.915 vs 0.921; MMLU 0.648 vs 0.651; GSM8k 0.880 vs 0.883; AIME-2025 0.267 vs 0.233.
  **The changes are noise-level.** The paper's headline gains come from the merging and editing methods,
  which mis-calibrate the router more. Gains were marginal on coarse Mixtral.
- Not covered: bias-selected noaux_tc routers like ours. Our router facts (memory note
  noaux-tc-router-formula): the selection bias has zero gradient, and top-k selection is discrete. So
  any router training only moves the sigmoid score weights W through the selected experts' gate weights.
  **[EXTRAP]** Router-only healing will be even weaker for us than for Qwen3's softmax routers.
- Verdict: **CHANGE.** Router-only healing is dropped as a standalone arm. Train routers only inside a
  larger scope, at LR/10 as SlimWise does.

### 1.3 SlimWise: closest to near-parity (50% REAP, trained always-on parts, frozen experts)
- Park et al., "SlimWise: Decoupling Expert Pruning Across Prefill and Decode for Efficient MoE
  Serving", arXiv 2609.34117 (2026-09-28). https://arxiv.org/html/2609.34117v1
- Setting: Qwen3.6-35B-A3B, 256 to 128 experts with the REAP criterion.
- Trained: shared expert, routers and norms (0.42% of parameters). The router LR is 1/10 of the rest.
  They also add a second shared expert (SE2) of equal width with a zero-initialized down projection.
  Routed experts and attention are frozen.
- Loss: 0.1 x CE + 0.9 x KL over the teacher's top-64 tokens **plus a residual bucket** holding the
  remaining probability mass.
- Data: teacher rollouts with thinking on open-perfectblend prompts, plus about 35% APIGen-MT agentic
  traces. About 100M student tokens, 8,000 steps, about 6 h on 4xB200.

  | Benchmark | Unpruned | REAP 50% | + distill |
  |---|---|---|---|
  | GSM8K | 0.962 | 0.949 | 0.962 |
  | MATH-500 | 0.983 | 0.964 | 0.969 |
  | HumanEval+ | 0.917 | 0.902 | 0.909 |
  | MBPP+ | 0.969 | 0.932 | 0.946 |
  | BFCL non-live | 0.884 | 0.857 | 0.877 |
  | BFCL live | 0.811 | 0.759 | 0.802 |

  That recovers about 40-100% of each gap; BFCL live goes from -5.2 to -0.9. **This is the best evidence
  that a pruned MoE plus healing can approach its parent, including on tool calls.**
- Their prefill-with-full-pool / decode-with-pruned-pool trick needs all 384 experts resident. That is
  impossible on Thor at our bpw, so it does not apply.
- Cost for us: 100M tokens is 8.3-16.5 Thor-days per mask. **Out of the window.** About 5M tokens per
  mask (0.4-0.8 day) is feasible, but recovery at 1/20 of their budget is unknown. **[EXTRAP]**
- Verdict: **CHANGE** the KD loss to top-k plus a residual bucket. This is cheap: we already bank
  teacher top-32, and the residual is 1 minus their summed probability, if the probabilities were
  banked normalized; check this. **ADD (later stage)**: a zero-init parallel shared-expert branch as a
  higher-capacity alternative to shared-expert LoRA.

### 1.4 "Half the Experts, All the Code": domain pruning plus PEFT healing on the target device
- Jha, arXiv 2607.16721 (2026-07-18, single-author preprint). https://arxiv.org/html/2607.16721
- Setting: Qwen3.6-35B-A3B and Gemma-4-26B-A4B. Coding specialists from 3.15M calibration tokens with a
  70/30 code/general split; uniform per-layer keep.
- Pruning at 50% keep, Qwen REAP: HumanEval+ 0.896 vs base 0.890 (unchanged); MBPP+ 0.728 vs 0.772
  (-4.5). On Gemma, REAP lost 16.5 pp HumanEval+, while routing-mass selection was lossless.
  **Criterion rankings do not transfer across model families.**
- Healing (25% keep model only): LoRA r64 on attention, linear-attention and shared expert, with
  routers trained in full. Routed experts were frozen and checked byte-identical after training. Data:
  1,863 base-model answers to the calibration prompts (self-distillation SFT), under 3 h on device.
  - HumanEval+ 0.787 to 0.841 (about 52% of the gap); MBPP+ 0.659 to 0.685 (about 23%).
  - McNemar p=0.027 pooled.
  - General-chat perplexity 30.9 to 9.4 (base 5.20). **Domain-mixed healing restored general ability
    rather than hurting it.**
- Two pitfalls they hit twice: recovery runs silently evaluated the unhealed model. They now require
  tensor-diff and frozen-parameter checks before trusting a number. This matches our memory notes
  eval-orphaned-server-trap and GLM pass3 defects.
- Verdict: **KEEP** the scope; this is close to our stage-F plan. **ADD** a gate before any healed
  number counts: an adapter-loaded assertion plus logit diff against the unhealed model. Expect about
  25-50% gap recovery at about 3M tokens. **[EXTRAP]**

### 1.5 MAESTRO: attention-only LoRA recovery at 50%
- Goel et al., arXiv 2607.08601 (v2 2026-07-18). https://arxiv.org/html/2607.08601
- Recovery: LoRA r16 on Q/K/V/O only, experts and routers frozen. 2,000 SlimOrca conversations of
  1,024 tokens (about 2M tokens), 1 epoch, LR 2e-4.
- At 50%: GPT-OSS-20B reaches an average retained performance of 92.6% (REAP 89.4%); Qwen3-30B 93.4%.
  - Without recovery fine-tuning, 25% keep scored 78.5%; with it, 98.9%. At 25% the attention LoRA was
    worth about 20 pp of retained performance.
  - 50% no-RFT numbers are not reported. The metrics are mostly MC and log-PPL, not generative.
- Verdict: supports attention LoRA r16 as a cheap first scope. About 2M tokens is 4-8 Thor-hours.
  **KEEP.**

### 1.6 Expert-specialist extraction with full-FT recovery (translation)
- Martin, Bandarkar and Peng, "Extracting Small Translation Specialists from LLMs by Aggressively
  Pruning Experts", arXiv 2605.28042 (2026-05-27). https://arxiv.org/html/2605.28042
- GPT-OSS-20B. Recovery used full FT; the authors state that PEFT "is insufficient to recover entire
  pruned parameter blocks", but report no LoRA numbers.
  - 68.75% removed: FLoRes 0.859 to 0.904; closes "over half" the drop.
  - 75% removed: within 0.039 xCOMET of the parent.
  - **Sequence-level distillation from the unpruned model beat SFT**, especially on hard directions.
    Data was 10k examples.
- Verdict: the PEFT-insufficiency claim is unmeasured, and 2607.16721 contradicts it for code.
  Full-expert FT is impossible for us anyway (FP4 experts, memory). Supports a teacher-distillation
  data source over human SFT.

### 1.7 On-policy distillation for pruned models (dense, but relevant to the KD design)
- ShortOPD, arXiv 2607.13124 (2026-07-14). https://arxiv.org/abs/2607.13124
- Finding: pruned models' greedy generation collapses while pass@k survives ("demoted, not erased").
  On-policy distillation, with the teacher scoring the student's own rollouts, reached 1.6-4.4x the
  scores of SFT, KD and SeqKD baselines. Truncating repetitive suffixes cut training time from 35.9 h
  to 8.5 h.
- **[EXTRAP]** Our calibration already has about 15% self-traces from A192 with banked teacher top-32
  logits. KD over the mask-model's own greedy traces is a cheap one-round approximation of on-policy
  distillation. Teacher cost is prefill-only, which we already pay in the saliency pass.
- Verdict: **CHANGE** the healing corpus. Generate fresh rollouts per mask from the pruned mask model
  on Thor (cheap), score them with teacher top-k plus residual, and drop the repetitive tails. Prefer
  this over KD on human text. Keep SFT only on verified agent trajectories.

### 1.8 KD versus CE: combined is safest
- SlimQwen, arXiv 2605.08738 (2026-05, ICML 2026), at pretraining scale (120B tokens): KD+LM beat KD
  alone, especially on knowledge tasks. The pruned model recovers 86.5% of the teacher.
  https://arxiv.org/abs/2605.08738
- 2609.06076: LM FT beat token KD (C4, matched scope).
- SlimWise: 0.9 KD + 0.1 CE.
- Top-k KD bias: Anshumann et al., "Sparse Logit Sampling", ACL 2025, arXiv 2503.16870. Caching only
  teacher top-K gives biased targets and pushes non-top-K tokens to 0, which hurts calibration.
  Importance-sampled sparse logits are unbiased. https://arxiv.org/abs/2503.16870
- Verdict: **KEEP** KD+SFT. **CHANGE**: add a residual bucket to the top-32 KD. Sampled logits are
  optional and later; the teacher bank is already top-32.

### 1.9 Reconstruction update of the retained experts (EWU)
- Markovic-Voronov et al., "Reconstruction-Optimized Expert Pruning", arXiv 2610.27123
  (2026-10-19, NeurIPS 2026). https://arxiv.org/html/2610.27123
- Two parts: OptEP, a learned per-layer selection, and EWU, Adam on retained expert weights against the
  layer reconstruction loss with a Frobenius anchor, at 25-50 steps per layer. Calibration is 2^19
  tokens of correct full-model completions.
- Qwen3-30B-A3B at 64/128 experts, LiveCodeBench (base 60.57):

  | Method | LiveCodeBench |
  |---|---|
  | REAP | 52.49 |
  | OptEP(uw) | 56.22 |
  | OptEP(uw)+EWU | 57.71 |
  | OptEP(w) | 54.60 |
  | OptEP(w)+EWU | 56.59 |

  MATH-500 (base 96.40): REAP 94.73, OptEP(w) 95.47, OptEP(w)+EWU 96.13.
- GLM-4.5-Air at 64/128, LiveCodeBench: REAP 49.88, OptEP(w)+EWU 56.22, base 65.30.
- **Most of the gain over REAP is selection (+2 to +4 pp). EWU adds about +0.7 to +2 pp at 50%.**
- EWU rewrites expert weights, which breaks the bit-exact master and needs re-quantization.
- Verdict: **EWU is not for us now.** Hand OptEP to the selection audit as a candidate criterion: it is
  a per-layer learned mask that optimizes reconstruction and is compatible with bit-exact surgery.
  Note that our GLM finding (reconstruction proxies improved while end-to-end top-1 did not) is a
  caution here.

### 1.10 Healing data domain versus general ability
- 2607.16721: a 70/30 domain/general healing mix restored general perplexity (30.9 to 9.4) while
  improving code.
- UMoE (Li and Liu, arXiv 2607.11444, 2026-07-13): prune 50% with domain REAP, regrow by copying, then
  0.2-2.6B tokens of domain SFT. It beats direct SFT of the parent by +0.85 to +6.0 (SWE-bench Verified
  16.2 to 22.2). No general benchmarks are reported, and the parameter count is unchanged, so this is
  not compression. https://arxiv.org/html/2607.11444
- No source measured general-ability loss from healing a pruned domain MoE on domain-only data.
  **[EXTRAP]** The DES-MoE / forgetting literature says it will happen with domain-only data.
- Verdict: **KEEP** the general kl32, IFEval and tool-parse gates. Use 25-30% general, IF and tool-call
  data in every healing mix.

---

## 2. Adapters over a frozen low-bit base, served unmerged

- **Merging into FP4 is destructive.** This is confirmed externally. Scale-QLoRA, arXiv 2609.04526
  (2026-09-03): naive merge plus re-quantization into NVFP4/MXFP4 "can erase the adaptation by up to
  39 pp". Their fix trains only the per-block scales, which keeps the E2M1 codes bit-exact. Scale-only
  adapters are tied to MXFP4 scales, though, and do not map to our K-quant build. Later at best.
  https://arxiv.org/abs/2609.04526
- **Train on the serving weights.** QLoRA showed that adapters trained over a quantized base absorb
  quantization error. A single-author llama.cpp experiment, training through a frozen Q4_K_M GGUF on
  Qwen3-4B, found adapters trained on the Q4 base disagree with bf16-trained ones on 3/36 prompts,
  cosine 0.9926 vs 0.9998.
  https://discuss.huggingface.co/t/deterministic-lora-training-directly-through-quantized-gguf-serving-weights/179118
  Our own GLM-5.3 result (hidden states of different quants are only 0.89-0.93 cosine apart; every
  quant needed its own draft head) says a heal trained on the MXFP4/bf16 master will be partially
  mismatched to 2.85-bpw K-quants. **[EXTRAP]**
- Verdict: **CHANGE/confirm.** Train the stage-F adapters through the exact K-quant dequant used by the
  Thor engine, which our engine-based trainer presumably does. Treat the MXFP4 master as the selection
  artifact only. If an MXFP4/vLLM serving path is ever wanted, it needs its own adapter or a
  verification pass.
- Pitfall checklist from sources:
  - (1) Verify the adapter is loaded and changes logits; the unhealed model was evaluated by mistake
    twice in 2607.16721.
  - (2) Keep routed experts byte-identical and diff them after training.
  - (3) Unsloth REAP PR #13834: the merged export rebuilds the base from the on-disk checkpoint, which
    re-adds pruned experts if the pruned checkpoint was not saved. https://github.com/unslothai/unsloth/pull/13834
  - (4) Router LR at 1/10.
  - (5) Bias-selected routers: the selection bias gets no gradient, so freeze it explicitly to avoid
    optimizer weight decay drifting it.

---

## 3. Per-mask versus shared adapters

- No primary source tests per-mask versus shared healing adapters across different (non-nested)
  domain masks.
- FlexMoE (arXiv 2606.27866, 2026-06-26) does a single recovery fine-tune at a 40% budget and transfers
  it to other nested budgets, at 99.8% of base at 50% on Qwen2-57B. Our masks are not nested, though
  they share a large core; EASY-EP measured more than 84% top-128 overlap across math datasets on R1.
  https://arxiv.org/abs/2606.27866
- Hard-routed LoRA mixtures (arXiv 2606.31413): soft mixing of domain LoRAs collapses onto one, and
  hard selection is preferred. This supports one adapter per served mask rather than blending.
- Serving cost: switching masks already means reloading about 100 GiB of experts on Thor. Swapping an
  r16 adapter (on the order of 100s of MB) at the same time is free. **Per-mask adapters cost nothing
  at serving; their cost is training.**
- Verdict: **ADD (later stage)**, in two steps.
  - (a) One shared "heal-base" adapter trained with mask randomization: each batch draws one of the 11
    masks together with its domain data plus general data. About 10-15M tokens, 1-2.5 Thor-days.
  - (b) Optional per-mask short deltas, 1-3M tokens each, only for masks that fail their gate.
  - **[EXTRAP]**: this is the cheapest design that scales to 11 masks. It is unvalidated, so compare
    (a) against a per-mask adapter on one mask before committing.

---

## 4. Merging instead of dropping at the same kept count

| Source | Setting | Result at ~50% |
|---|---|---|
| REAP, arXiv 2510.13999 v2 (2026-03-10, ICLR 2026) https://arxiv.org/html/2510.13999v2 | Qwen3-30B, 64/128 | Eval+ REAP 0.780 vs M-SMoE 0.590 vs HC-SMoE 0.543 (base 0.814); LiveCode 0.302/0.205/0.185 (base 0.302); WildBench HC-SMoE 0.008 (collapse) |
| same | GLM-4.5-Air, 50% | Eval+ 0.679 / 0.468 / 0.618 (base 0.786); LiveCode 0.352/0.099/0.220 |
| same | MC average | merging wins MC (HC-SMoE 0.542 vs REAP 0.503 on Qwen3): MC rewards the "average expert" |
| REAM (Jha et al., Samsung/Mila), arXiv 2604.04356 (2026-04-06) https://arxiv.org/html/2604.04356v1 | Qwen3-30B-Instruct, best calibration per method | 25%: REAM GEN 69.8 > REAP 68.6 (base 70.9). **50%: REAP GEN 62.8 > REAM 60.7 > HC-SMoE 52.1** |
| PRIME (Baidu), arXiv 2610.13982 (2026-09-23) https://arxiv.org/html/2610.13982 | Qwen3-30B at 43.75% | coding: PRIME 72.1, HC-SMoE 71.1, REAP 54.9 (base 84.2). The REAP baseline's calibration is undisclosed (merge methods used 32x2048 C4+code+math), and this contradicts REAP's own 0.780/0.814 Eval+. Treat as weak-baseline suspect |
| Sub-MoE, arXiv 2506.23266 (AAAI 2026) | Mixtral, Qwen3 at 50% | about 86-87% retained (Mixtral), about 83% (Qwen3), on zero-shot MC/PPL. No generative eval, so not comparable |
| DERN, arXiv 2509.10377 (EMNLP-F 2025) | Mixtral, Qwen, DeepSeek at 50% | ">5%" over baselines on commonsense/MMLU. MC only |
| HC-SMoE, arXiv 2410.08589 (ICML 2025) | Qwen, Mixtral, 25-50% | best of retraining-free methods on 8 MC tasks. Collapses on generation per REAP |
| EEP, arXiv 2407.00945 | Mixtral; task-specific | evolutionary prune-then-merge; needs a downstream train set |
| LorExperts/BTExperts, arXiv 2608.07814 (2026-08-07) | Qwen3-30B, Gemma-4 at ~50% | dominant expert plus low-rank corrections, router preserved. New weight formats; no generative numbers seen |
| 2609.06076 (healing study) | after adjustment | merging gains more from adjustment than pruning does, but absolute post-adjustment pruning-vs-merging scores are not shown |

**Assessment:**
- At 50% with good domain calibration, dropping wins on generative and agentic tasks, which is our
  objective. Every merge win is on MC/PPL, at 25%, or against a poorly calibrated REAP.
- The theory (REAP Sec. 3) says merging ties gates and loses input-dependent control. Our models have
  very fine granularity (384 experts, top-k routing), the regime where REAP observed the strongest
  "functional subspace collapse".
- Merging would also break bit-exact surgery and add a second quantization error, because merged
  experts must be re-quantized to MXFP4 and K-quant at 2.85 bpw, which is already lossy.
- **Verdict: DO NOT ADD merging.** Expected gain at 192/384 on generative domain tasks is negative to
  roughly zero. **[EXTRAP from 30B-class to 763B]** The cost is a broken invariant.

### 4.1 Byte-preserving alternatives (worth a later experiment)
- **ConMoE**: Yao et al., arXiv 2605.29350 (v2 2026-10-12). https://arxiv.org/html/2605.29350
  - Router, kept experts and all other weights unchanged. Each removed expert ID gets an integer map to
    a retained expert, accepted only if two calibration folds agree.
  - 50% retention, 6 MC tasks: Qwen3-30B 71.19 vs REAP 70.43; DeepSeek-MoE-16B 59.52 vs 58.55;
    OLMoE 58.03 vs 51.32. No generative evaluation.
- **MoNE**: Zhang et al., ICLR 2026, arXiv 2507.00390. https://arxiv.org/html/2507.00390v2
  - A pruned expert becomes a gate-weighted constant vector, its mean calibration output.
  - At 50%: Qwen3-30B 66.32, behind the RS baseline at 68.06; Moonlight 61.27 vs best baseline 58.23;
    DeepSeek-V2-Lite 60.40 vs 56.79. MC only. REAP was not compared.
  - Storage: one d_model vector per pruned expert. For us that is 192 x 40 vectors, tens of MB in bf16.
- Both keep top-k over all 384 logits and redirect pruned slots. Our current server presumably masks
  pruned logits so tokens re-route to the next kept experts, which is a different behaviour.
- **[EXTRAP]**
  - Both preserve the bit-exact masters; the extra state is metadata or a small side table.
  - Both are training-free and can be scored in our teacher-routed replay harness: kl32 and top-1 per
    sub-area, with no engine change needed for the measurement.
  - The expected gain is small, about 0.5-1 pp MC in the papers, and unknown on generation. For a
    domain mask, off-domain tokens that hit pruned experts are exactly the case they target, so the
    gain may concentrate on the general gate.
- Verdict: **ADD as a post-ship replay experiment**, about 0.5 day of replay compute. Ship it only if
  general kl32 improves and domain kl32 does not regress, because it needs a server change: a remap
  table or novice add in the MoE dispatch.

---

## 5. Recommended stage-F plan (post-ship), with Thor cost

| Step | What | Tokens | Thor time @70-140 tok/s | Expected effect |
|---|---|---|---|---|
| F0 | Corpus: per-mask on-policy rollouts (mask model, greedy and T=0.7) on domain+agentic prompts, tails truncated; teacher top-32 + residual scored; 25-30% general/IF/tool; verified agent trajectories for the CE part | (teacher prefill cost) | depends on teacher prefill rate | OPD-lite targets |
| F1 | Pilot on one mask: attention LoRA r16 + shared-expert LoRA r16 + routers (LR/10) + norms; 0.9 KD(top-32+residual) + 0.1 CE | 3M | 6-12 h | **[EXTRAP]** recover ~25-50% of the domain kl32 gap; general flat or better |
| F2 | Compare F1 against the shared mask-randomized heal-base adapter | 10-15M | 1-2.5 days | decides per-mask vs shared |
| F3 | Roll out the winner to all masks; per-mask deltas only for gate failures | 1-3M per mask | 0.5-1 day each | — |
| Later | SlimWise-style zero-init parallel shared-expert branch; ~100M tokens | 100M | 8-16 days | the only route with measured near-parity at 50% |

- Gates: as already planned (general kl32 <= A192 + 0.10; IFEval and tool-parse not worse). Add an
  adapter-loaded assertion and a frozen-expert byte diff.
- Fit to the 10-day window: **F1 on one priority mask is the most that fits**, and only if the GPU is
  free after selection. Everything else belongs to a later stage.

## Sources (primary)
- https://arxiv.org/abs/2609.06076, https://arxiv.org/html/2609.06076
- https://arxiv.org/html/2603.02217
- https://arxiv.org/html/2609.34117v1
- https://arxiv.org/html/2607.16721
- https://arxiv.org/html/2607.08601
- https://arxiv.org/html/2605.28042
- https://arxiv.org/abs/2607.13124
- https://arxiv.org/abs/2605.08738
- https://arxiv.org/abs/2503.16870
- https://arxiv.org/html/2610.27123
- https://arxiv.org/html/2607.11444
- https://arxiv.org/abs/2609.04526
- https://discuss.huggingface.co/t/deterministic-lora-training-directly-through-quantized-gguf-serving-weights/179118
- https://github.com/unslothai/unsloth/pull/13834
- https://arxiv.org/abs/2606.27866, https://arxiv.org/abs/2606.31413
- https://arxiv.org/html/2510.13999v2
- https://arxiv.org/html/2604.04356v1
- https://arxiv.org/html/2610.13982
- https://arxiv.org/abs/2506.23266, https://arxiv.org/abs/2509.10377, https://arxiv.org/abs/2410.08589, https://arxiv.org/abs/2407.00945, https://arxiv.org/abs/2608.07814
- https://arxiv.org/html/2605.29350
- https://arxiv.org/html/2507.00390v2
- https://arxiv.org/abs/2504.06792 (EASY-EP, NeurIPS 2025: domain pruning of DeepSeek-R1 at 128/256, 66.55 vs 67.20 average; secondary summary)
