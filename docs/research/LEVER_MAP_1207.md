# U312 lever map (2026-12-07)

Synthesis of a 159-entry breadth sweep, with duplicate entries merged into one row (the merge is noted in the row).
Scope: ways to improve U312 (DeepSeek-V4.1-Flash-1017, 312/384 experts, IQ1_M experts, NVFP4-GPTQ dense, ~105 GiB
resident on Thor) in fidelity to the teacher, reasoning, knowledge retention or efficiency.

Conventions:
- **[M]** = measured (in-house or by the paper's authors). **[C]** = claimed by the paper or card, not checked here.
  **[X]** = extrapolation or estimate made in this document. Every expected gain on U312 is [X] unless marked otherwise.
- "Portable" means it survives into the llama.cpp fork GGUF (CUDA, Metal, Vulkan, CPU) without a new quant type or
  new graph op that upstream would not carry.

Corrections to sweep rows, from the repo docs (they change several rankings):
- **The resident lever budget is ~3 GiB, not ~12 GiB.** U312_ARCHITECTURE §4.4: ~3 GiB lever budget, 10.5 GiB
  MemAvailable measured with the engine resident (12-03). Several sweep rows assumed 12 GiB of headroom.
- **Always-read bytes are expensive.** Decode reads ~6.3 GB/token; +1 GB of always-read weights costs ~3.5-4 tok/s
  (QUALITY_LEVERS, measured via S7). Anything added to the dense path (EoRA, extra lm_head, loop passes) pays this.
- **Super-experts are already protected.** 77 super-experts are kept bit-exact in source MXFP4 (U312_ARCHITECTURE
  §4.1). The "protect super experts" lever is done; the super-weight side table is mostly covered.
- **Router behaviour.** The engine's masked router re-routes among resident experts and renormalises (SPRINT_LOG
  line 119). Whether that matches the trained regime depends on whether V4.1 normalises its top-k weights. Audit this
  before spending on the survivor gate-scale lever.
- **Coverage vs ISTA [M] (12-07 14:00).** Teacher top-6 routing weight that lands on dropped experts: median m U312
  0.066 vs ISTA Coder 0.413, and ISTA is higher in 135/135 subdomains. Multilingual fw2: 0.052 vs 0.580. This is
  structural, not a quality outcome. The registered k (kl32) comparison decides it.
- **Loops [M] (S10 L2).** humanevalpack_rust loops: U312 45/150, U312g 27/150, A192 1/150. kernelbench_l1 truncation
  80-84%. Loops are the biggest measured U312 defect.

Verified by search for this map: Router KD (arXiv 2603.02217) exists and reports larger gains on fine-grained MoEs.
TGAS (2610.19934, "To Reason but Not to Stop") exists. The replacement-operator paper (2610.41366) exists and reports
that the survivors' gate scale is the largest effect. Other numbers are as given by the sweep.

---

## 1. Top levers for U312 (ranked by expected gain per engineering day)

Penalised: not portable to llama.cpp, needs more than ~3 GiB resident, or adds always-read bytes.

| # | Lever | Improves | Expected gain on U312 [X] | Cost on one Thor | Maturity | Evidence |
|---|---|---|---|---|---|---|
| 1 | Loop detect + stop-and-redraw, with DRY/penalty baseline and DRY disabled in tool/grammar spans | reasoning (pass rate on code) | Converts most of Rust's 27-45 loop rows; pass@1 up several points on loop-heavy suites. kl32 unchanged | 0.5-1 d, host-side, both engines | paper + production samplers | [C] 2611.20419: 44/120 LCB loops after expert pruning; redraw recovers most. [M] our loop counts |
| 2 | TGAS termination steering vector (from ~100 U312 looping vs terminating traces) | reasoning, efficiency | Lower loop rate at zero training. Size unknown | ~1 d; `--control-vector` in llama.cpp, one add in the engine | paper (verified exists) | [C] 6 LRMs x 3 pruning pipelines; no figures in abstract |
| 3 | Router KD (router + noaux_tc bias), as a joint arm with lever 3 norm gains on the same cached top-32 | fidelity, knowledge | kl32 -0.01 to -0.04 (guess); the paper's best case is fine-grained MoE | 1-3 d, reuses lever-3 harness; router tensors only, portable | paper (verified) | [C] 2603.02217, larger on Qwen3-30B-A3B than on Mixtral |
| 4 | Gate 0: measure the U384 oracle (same quants, layer-streamed replay) | decides the tier thesis | None directly; caps levers 10-12 | 0.5-1 d plus one KL pass | in-house harness | [M] m=0.066 median; lever 2a/2b null at equal bytes |
| 5 | Knowledge/multilingual eval package for the ISTA head-to-head: PopQA/IKP by popularity bin, MMLU-ProX Lite (reasoned MC), TV/flip rate beside kl32, paired McNemar, k>=3 samples | positioning (tests the thesis) | Likely shows U312 ahead on knowledge/multilingual, level or behind on code [X] | 1-2 d eval | production methods | [C] 2610.00694 (KL mis-ranks 11% vs TV 1%); [M] m 0.066 vs 0.413 |
| 6 | Global temperature/top-p fitted to the teacher (TempQuant), shipped as a sampling default | fidelity (free-running), loops | Small kl32 cut at the user's temperature; possibly fewer loops | hours, portable (defaults) | paper | [C] 3-bit Qwen3-4B MATH 34->51% |
| 7 | Lever-3 objective tweaks: divergence-selected token KD + a tail-mass bucket (unbiased sparse KD) | fidelity, loops | Faster convergence or a lower flip rate for the same Thor hours | hours | paper | [C] 2604.14084 (<10% of tokens ~ full KD); 2503.16870 (top-k KD biased) |
| 8 | DSML grammar-constrained tool calls (lazy grammar on envelope start) | agentic reliability | Removes parse failures (each is a lost agent turn) | 2-3 d; GBNF production in llama.cpp | production | [C] XGrammar-2; [M] A192 DSML param degradation memo |
| 9 | Reasoning-effort pinning + per-mode reasoning budget (calibrated by a ceiling pilot) | efficiency, loop bound | Bounded latency; hard cap on thinking loops | hours to 0.5 d | production | [C] s1 budget forcing; [M] 14-100% truncation in E pilot |
| 10 | Resident stand-ins for pruned experts: constant (29 MB) then rank-8..16 tilted novice (<=0.5 GB), router keeps 384 columns | fidelity, knowledge | Part of the 6.6% median dropped routing mass; most on high-m subdomains (CSS 0.38, github_code 0.19) | 2-4 d; needs a small fork graph op | paper (verified) | [C] 2610.41366: +1.4-3.5 pts over constant at 50% prune; constant weak on GSM8K/code |
| 11 | Per-prompt tail-expert set loaded at prefill, fixed for the generation (deterministic, spec==AR safe) | knowledge, fidelity on niche topics | Most of the Gate-0 gain on topical prompts, no decode-speed cost | 2-4 d on top of the planned promotion ring (4-6 d); budget N x 7.74 MB within ~3 GiB (~350 experts) | paper + our design | [C] PreMoE, MoE-CORE; [M] telemetry ring records unmasked top-6 |
| 12 | U384-tiered GGUF for discrete-GPU + 128 GB RAM PCs (`--moe-cache-mib`, `-cmoe`) | knowledge (portable "keep all experts") | Fidelity = Gate-0 oracle at near-U312 speed when hit rate is high | 1-2 d to emit + validate; +22-26 GB disk | production (llama.cpp #29887) | [C] 1.29-2.5x tg at 77-95% hit rate |
| 13 | Calibration re-mix (multilingual + long-tail knowledge strata) + affinity-weighted imatrix/GPTQ Hessians, then re-allocate IQ1/IQ2 slots with an RCO-style exact-budget allocator on a stratified loss | fidelity per byte, multilingual | kl32 -0.01 to -0.03 at the same bytes (guess) | 3-7 d + requant (~5 h per 97 GB load on Seagate) | open code (RCO) | [M] 2611.07654: Lithuanian -21.4 pts under English calibration |
| 14 | Dense-path GPTQ successors at the same bytes: GPTAQ, then GuidedQuant saliency | fidelity | Small further drop on top of lever 1 (0.490->0.473) | 1-5 d, no format change, portable | open code | [C] consistent gains over GPTQ |
| 15 | Opt-in speed mode: activate ~4-5 of the 6 chosen experts | efficiency | +15-25% tok/s for ~1-2% quality [X]; gate on kl32 + loop rate | hours; one integer in both engines | open code | [C] 2609.25809: 2/3 of chosen keeps 98.8%, 1.2-1.7x |
| 16 | Spec verify tuning: adaptive K, typical acceptance at T>0, verify-row expert budget | efficiency | +5-15% over spec3 33 tok/s | 1-3 d | paper / in-house | [M] DFlash typical accept +11%; [C] MoE-Spec |
| 17 | Fused MoE megakernel (decode at 40% of roofline vs 67% on 0731) | efficiency (lossless) | AR 25 -> 30-35 tok/s if roofline reaches 55-60% | 1-2 weeks, CUDA engine only | open code | [M] 40% roofline; KDA fusion +4.8% |
| 18 | Looped recurrent-depth adapter, re-fit on U312 | reasoning, token economy | High-single-digit LCB points, -20-37% thinking tokens if it transfers; ~25 -> ~19 tok/s raw | 3-6 d engine + re-fit; licence unresolved | open code, unreplicated | [C] LCB 33 items 75.8->84.8 |
| 19 | On-policy distillation against a teacher (remote or proxy) | loops, long-generation quality | Potentially the largest loop fix among training levers | days-weeks; the teacher does not fit on Thor | paper | [C] 2609.26708: MATH-500 retention 35->70% at 1.88 bit |
| 20 | Prefix caching / KV persistence for agent sessions | efficiency (TTFT) | 5-50x TTFT on repeat turns | 1-3 d engine; production in llama-server | production | standard |

Order of work implied [X]: 1, 2, 6, 9 are hours-to-a-day, portable, and independent of lever 3. Do 4 and 5 before
anything in the tier family. Then 3 + 7 as lever-3 arms, then 10, then 11/12.

---

## 2. Lever families (every sweep entry)

Columns: lever | mechanism | evidence | fit to U312 | cost | risk | sources.

### 2.1 Loop / degeneration control at inference

| Lever | Mechanism | Evidence | Fit | Cost | Risk | Sources |
|---|---|---|---|---|---|---|
| Loop detect + stop-and-redraw | n-gram detector aborts and resamples, or commits to an earlier answer | [C] 44/120 LCB loops for a 1/4-experts MoE at 2-bit vs 0 unpruned; pruning, not bits, causes it; Qwen3-8B 2-bit MATH 17.2->74.2% with rescue | Very high; host logic; report redraw rate | 0.5-1 d | false positives on repetitive code | [2611.20419](https://arxiv.org/abs/2611.20419), [2606.02011](https://arxiv.org/abs/2606.02011) |
| TGAS (2 entries merged) | add terminate-minus-loop direction to the residual | [C] 6 LRMs, 3 pruning pipelines; abstract has no numbers; directions shared across prune levels | High; control vectors portable | ~1 d | premature stops; recheck kl32 | [2610.19934](https://arxiv.org/abs/2610.19934) |
| DRY sampler + loop-lock analysis (2 merged) | penalise extending repeated n-grams; count-based fix for DRY's blind spot | [C] partial recovery only; loops common at low T | High as baseline; production in llama.cpp | hours; 0.5 d engine port | penalises legit code repeats; off in grammar spans | [PR 9702](https://github.com/ggml-org/llama.cpp/pull/9702), [2610.24715](https://arxiv.org/pdf/2610.24715), [2512.12895](https://arxiv.org/abs/2512.12895) |
| Repetition/frequency/presence penalties | subtract from logits of seen tokens | [C] step 1 of loop recovery, partial | Shared baseline for all arms | hours | hurts digits/operators | [1909.05858](https://arxiv.org/abs/1909.05858) |
| NoWait | suppress "Wait/Hmm/Alternatively" logits | [C] CoT -27 to -51% | Zero-cost via `--logit-bias` | hours | removes self-correction a degraded model needs | [2506.08343](https://arxiv.org/abs/2506.08343) |
| LoopGuard / Word Salad Chopper / circular-reasoning detector (2 merged) | detect lock-on, evict tail KV or chop and regenerate | [C] LoopBench incidence -90 pp | Medium; compressed KV makes eviction hard | 2-4 d | drops needed context | [2604.10044](https://arxiv.org/abs/2604.10044), [2511.00536](https://arxiv.org/pdf/2511.00536), [2601.05693](https://arxiv.org/abs/2601.05693) |
| MGT-B CUSUM rollback | CUSUM alarm, restore KV, constrained re-decode | [M by authors] MATH-500 +1.67 pp, Omni-MATH -0.07 | Medium; DSpark rollback exists | 2-3 d | small payoff | [2607.20129](https://arxiv.org/abs/2607.20129) |
| SEAL steering | subtract reflection direction at step boundaries | [C] up to +11% acc, -12-50% tokens | Needs token-conditional hook in the fork | ~1 d | dense distills only | [2504.07986](https://arxiv.org/abs/2504.07986) |
| CREST / CATS / reflection steering | steering vectors or head suppression to cut reflection | [C] -17 to -38% tokens | Moderate; residual add | 1-3 d | accuracy on hard items | [2512.24574](https://arxiv.org/html/2512.24574v2), [2507.04742](https://arxiv.org/pdf/2507.04742) |
| TempQuant | fit global T/top-p so quantized probs match FP | [C] 3-bit Qwen3-4B MATH 34->51% | Trivial; fit on cached top-32 | hours | may not transfer at 1.75 bpw | [2611.22128](https://arxiv.org/abs/2611.22128) |
| min-p | truncate below p x top prob | [C] better at high T; contested | Production; trims junk tail | hours | little gain at T<=0.6 | [2407.01082](https://arxiv.org/abs/2407.01082) |
| top-nσ | mask logits > n σ below max | [C] beats greedy on 4 reasoning sets | Cheap | hours | small effect | [2411.07641](https://arxiv.org/abs/2411.07641) |
| XTC | remove top choices for variety | none for reasoning | Negative: list as do-not-enable | none | raises KL by design | [PR 6335](https://github.com/oobabooga/text-generation-webui/pull/6335) |

### 2.2 Thinking budget, adaptive compute and selection

| Lever | Mechanism | Evidence | Fit | Cost | Risk | Sources |
|---|---|---|---|---|---|---|
| Budget forcing / `--reasoning-budget` | force end-of-think at N tokens | [C] s1 +27% AIME; [M] our budgets truncated 14-100% when guessed | High; fork has it | 0.5 d + ceiling pilot | cuts correct long reasoning; DSV4 tags must match | [2501.19393](https://arxiv.org/abs/2501.19393), [PR 13771](https://github.com/ggml-org/llama.cpp/pull/13771) |
| Effort-mode selection + think/no-think router | pick Non-think / High / Max per query via a probe | [C] ThinkSwitcher -20-30% compute | High; pin mode in evals | hours; router 1-2 d | non-think quality after pruning unmeasured | [2505.14183](https://arxiv.org/abs/2505.14183) |
| NoThinking + parallel | empty think block, spend tokens on k samples | [C] better pass@k at matched tokens | Waits on batched decode | hours to test | needs verifier | [2504.09858](https://arxiv.org/abs/2504.09858) |
| DEER (2 merged) | trial answer at "Wait"; exit if confident | [C] -19 to -80% length, +0.3-5 acc | Medium-high; KV fork exists | 2-3 d | calibration on pruned model | [2504.15895](https://arxiv.org/abs/2504.15895) |
| Dynasor / Certaindex | probe answer consistency, stop on plateau | [C] up to -50% compute | Per-query part only | 1-2 d | probe overhead | [2412.20993](https://arxiv.org/abs/2412.20993) |
| AlphaOne | slow-then-forced-fast schedule | [C] gains on dense distills | Medium; sampler schedule | 1 d | "wait" insertion may re-trigger loops | [2505.24863](https://arxiv.org/abs/2505.24863) |
| DeepConf | confidence-filtered parallel traces + vote | [C] -84.7% tokens vs voting | Needs batched decode | days after batching | bandwidth-bound | [2508.15260](https://arxiv.org/abs/2508.15260) |
| Early-stopping / adaptive self-consistency | stop sampling when vote settles | [C] up to 7.9x fewer samples | High for short answers, sequential | hours | full trace per sample | [2401.10480](https://arxiv.org/abs/2401.10480), [2305.11860](https://arxiv.org/abs/2305.11860) |
| Self-certainty BoN | rank samples by KL from uniform | [C] beats SC on code | High; logits already present | hours | confident loops score high: add repetition check | [2502.18581](https://arxiv.org/abs/2502.18581) |
| ST-BoN | truncate N samples early by internal consistency | [C] -70-80% compute vs BoN | Medium | 2 d | unvalidated on pruned MoE | [2503.01422](https://arxiv.org/abs/2503.01422) |
| EAGer | branch only at high-entropy tokens | [C] +12% pass@k, -64% tokens | Medium | 2-3 d | more high-entropy tokens after pruning | [2510.11170](https://arxiv.org/abs/2510.11170) |
| Hogwild! | parallel workers over shared KV | [C] works out of the box on R1 | Low-medium; sparse attention complicates | 1-2 wk | untested on MLA/sparse | [2504.06261](https://arxiv.org/abs/2504.06261) |
| SpecReason | small model drafts steps, big model judges | [C] 1.4-3x; critique: 50-81% correct steps rejected | Low-medium | 1 wk | lossy; memory | [2504.07891](https://arxiv.org/abs/2504.07891), [2604.14847](https://arxiv.org/abs/2604.14847) |
| Reward-guided spec decoding | PRM decides keep or regenerate | [C] -4.4x FLOPs | Low; FLOPs not binding | 1-2 wk | lossy | [2501.19324](https://arxiv.org/abs/2501.19324) |
| ThinkPRM-1.5B | co-hosted generative verifier | [C] beats LLM-judge on MATH-500 search | Medium for math; ~3 GB | 1-2 d | math only | [2504.16828](https://arxiv.org/abs/2504.16828) |
| Speculative rejection | reward-pruned BoN | [C] 16-32x less compute | Low; needs RM + wide batch | 1 wk | reward hacking | [2410.20290](https://arxiv.org/abs/2410.20290) |
| Execution-feedback selection (CodeT) | run tests, pick by agreement; failed/looping = redraw trigger | [C] +10-18 HumanEval pass@1 | High in the harness | 1-2 d | needs runnable tests | [2207.10397](https://arxiv.org/abs/2207.10397) |
| Grammar-constrained tool calls | lazy GBNF/XGrammar mask in tool envelope | [C] near-zero overhead; no e2e accuracy numbers | Very high; production | 2-3 d | forces low-prob tokens | [2601.04426](https://arxiv.org/abs/2601.04426), [grammars](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) |
| Raise top-k > 6 (Elastic MoE) | more experts per token | [C] needs elastic training; unstable on Mixtral | Low; +33% expert bytes at k=8 | hours to test | OOD gate mass | [2509.21892](https://arxiv.org/pdf/2509.21892) |
| Test-time training (per-query LoRA) | update adapter on in-context examples | [C] large few-shot gains at 5-10x latency | Impractical at 552B | large per query | latency | [2411.07279](https://arxiv.org/html/2411.07279v2) |
| 1-shot RLVR | GRPO on one example | [C] 1.5B MATH 36->74 | Low; rollouts take days at 25 tok/s | weeks | reward hacking; drifts from teacher | [2504.20571](https://arxiv.org/abs/2504.20571) |
| Length-penalised RL (ThinkPrune / L1 / AdaptThink) | RL with length cap/penalty | [C] ~-50% length at ~-2% to +2.4% acc | Low; same rollout cost | weeks | drifts from teacher | [2504.01296](https://arxiv.org/abs/2504.01296), [2503.04697](https://arxiv.org/abs/2503.04697), [2505.13417](https://arxiv.org/abs/2505.13417) |

### 2.3 Recovery training and calibration of small parameter sets (KD healing)

| Lever | Mechanism | Evidence | Fit | Cost | Risk | Sources |
|---|---|---|---|---|---|---|
| Router KD (3 entries merged) | train only router (+ noaux_tc bias) to teacher next-token dist | [C] larger gains on fine-grained MoE (verified paper exists); no numbers extracted | Very high; reuse lever-3 cache; bias needs straight-through (zero gradient) | 1-3 d | over-fit routing to corpus; gate on knowledge probes | [2603.02217](https://arxiv.org/abs/2603.02217) |
| Norm-gain KD / Norm Tweaking (= lever 3) | train RMSNorm gains only | [C] +10% LAMBADA; independent GPT-2 replication partial | In progress | 1-2 d per arm | over-tuning | [2309.02784](https://arxiv.org/pdf/2309.02784) |
| HARC closed-form router calibration | second-order closed-form router fix | [C] "substantial" on merged MoEs | Medium; warm start for Router KD | hours | untested on pruning/IQ1 | [2606.03391](https://arxiv.org/abs/2606.03391) |
| Survivor gate-scale handling | renorm vs keep vs trained per-layer scale | [C] renorm costs 0.8-8.5 pts on routers trained without renorm (verified) | Audit first: engine renormalises; if V4.1 normalises top-k in training, gain is small | hours; 40 scalars | engine and fork must match | [2610.41366](https://arxiv.org/abs/2610.41366) |
| Mean-shift / bias correction (D2Quant, BASE-Q, SHIFT-LLM) | closed-form per-channel bias | [C] SHIFT-LLM +3-5 pts on depth-pruned 14B | Good; needs optional bias tensor in fork | ~1 d | absorbed by lever 3 | [2602.02546](https://arxiv.org/html/2602.02546), [2506.15689](https://arxiv.org/html/2506.15689v2) |
| Divergence-selected token KD | KD loss on low-entropy high-divergence tokens only | [C] <10% tokens ~ full KD on math | Direct lever-3 tweak | hours | raises KL on unselected tokens | [2604.14084](https://arxiv.org/abs/2604.14084), [2606.22830](https://arxiv.org/abs/2606.22830) |
| Unbiased sparse KD targets (RS-KD) | importance-sampled logits or tail bucket | [M by authors 300M-3B] top-k KD biased | Relevant: lever 3 uses top-32 | tail bucket hours; re-cache days | re-cache cost | [2503.16870](https://arxiv.org/abs/2503.16870) |
| On-policy distillation (2 merged) | teacher scores student rollouts | [C] MATH-500 retention 35->70%, HumanEval 66->91% at 1.88 bit | Targets loops; teacher does not fit on Thor | days-weeks | teacher access; mode-seeking | [2609.26708](https://arxiv.org/abs/2609.26708), [TM blog](https://thinkingmachines.ai/blog/on-policy-distillation/) |
| Self-data distillation SFT | LoRA on teacher-generated answers | [C] 91.2% vs 81.7% retention | Adapter-only; backprop through 552B hard | days | memory | [2410.09982](https://arxiv.org/abs/2410.09982) |
| SDFT | fine-tune on own rewritten targets | [C] recovers across quant/prune | Adapter-only | days | reinforces loops unless filtered | [2604.15794](https://arxiv.org/pdf/2604.15794) |
| ReFT / LoReFT | low-rank representation interventions | [C] 15-65x fewer params than LoRA; weak on arithmetic | Not in llama.cpp | days | weak on reasoning | [2404.03592](https://arxiv.org/abs/2404.03592) |
| Expert-wise KD (2 merged) | distil layer output into kept experts | [C] Mixtral 99% at 50% | Low: IQ1_M codes untrainable; requant erases gains | 1-2 wk | requant noise | [2410.12013](https://arxiv.org/abs/2410.12013) |
| PV-Tuning (scale-only variant) | KD on IQ super-block scales (+codes) | [C] Pareto 2-bit Llama-2 | Medium; scale-only is format-preserving | 2-4 d (scale-only) | overfit | [2405.14852](https://arxiv.org/abs/2405.14852) |
| Sub-2-bit QAT (ParetoQ) | full QAT with KD | [C] 1.58-bit 8B | Infeasible on Thor | prohibitive | compute | [2502.02631](https://arxiv.org/abs/2502.02631) |
| Train adapter with tier/proxy path active | lever-3 KD with the runtime path in the forward | [C] Edge0 recovery LoRA | Only if a tier/proxy ships | hours extra | overfit one config | [2609.18063](https://huggingface.co/papers/2609.18063) |
| Soft-prompt recovery (Compress, Then Prompt) | KD-trained prefix | [C] LLaMA/OPT 2023 | KV prefix in engine; awkward in GGUF | 1-2 d | occupies context | [2305.11186](https://arxiv.org/abs/2305.11186) |
| System-prompt optimisation (GEPA) | evolutionary prompt search | [C] beats GRPO ~10% | Zero weight change; ships in template | hours-1 d | overfits small evals; unfair vs competitors | [2507.19457](https://arxiv.org/abs/2507.19457) |

### 2.4 Pruned-expert compensation kept resident (no I/O)

| Lever | Mechanism | Evidence | Fit | Cost | Risk | Sources |
|---|---|---|---|---|---|---|
| Constant / tilted-novice / low-rank stand-ins (LightMoE, MoNE; 3 entries merged) | pruned slot returns a mean vector or rank-r map of input | [C] tilted novice +3.45 (OLMoE), +1.37 (Moonlight) over constant at 50%; constant keeps 92-97% MC but 5-65% GSM8K | High; constant 29 MB, rank-16 ~0.47 GB FP8 fits the 3 GiB budget | 2-4 d | new op; small gain at 19% prune | [2610.41366](https://arxiv.org/abs/2610.41366), [2507.00390](https://arxiv.org/abs/2507.00390), [2604.04356](https://arxiv.org/pdf/2604.04356) |
| GEAR / GEAR2 | reuse scaled outputs of active experts + tiny residual | [C] up to +4 / +2.75 pts, 16B-106B, MC only | Good: no extra weight reads | 1-3 d | MC-only evidence | [2611.20616](https://arxiv.org/abs/2611.20616) |
| Expert merging (MergeMoE, Sub-MoE, HC-SMoE, REAM, PRIME) | fold pruned into kept by least squares/SVD/clustering | [C] Sub-MoE 87% at 50%; counter: REAP beat REAM 16/20 | Low; requant to IQ1_M | 2-4 d | negative on generative tasks | [2510.14436](https://arxiv.org/abs/2510.14436), [2506.23266](https://arxiv.org/abs/2506.23266), [2410.08589](https://arxiv.org/abs/2410.08589) |
| Shared-basis / delta (MoBE, D2-MoE, ResMoE; 3 entries merged incl. tail-only variant) | experts = shared base + low-rank delta | [C] MoBE -24-30% params at 1-2% drop on DeepSeek-V3 | Speculative; new kernels; untested on 1-2 bit | 1-2+ wk; 3-6 GB tail | reconstruction error; portability | [2508.05257](https://arxiv.org/abs/2508.05257), [2502.17298](https://arxiv.org/abs/2502.17298), [2510.02345](https://arxiv.org/abs/2510.02345) |
| Width-slimming instead of dropping (TENP, SlimMoE) | keep all 384, prune intermediate neurons of cold experts | [C] DeepSeek ~1 pt loss at 40% sparsity | Matches the thesis; ragged widths need fork change; IQ1_M needs 256-multiples | 3-6 d | ragged-kernel efficiency | [2606.09885](https://arxiv.org/abs/2606.09885), [2506.18349](https://arxiv.org/html/2506.18349v1) |
| Bit-sliced / nested precision (SliceMoE AMAT) | resident MSB slice, LSB residual on demand | [C] 1.6-1.8x latency on small MoEs | Custom format; every upgraded hot expert costs bandwidth (S7: +22% bytes = -19% speed) | 1-2 wk | not portable | [2512.12990](https://arxiv.org/abs/2512.12990) |

### 2.5 Expert selection, calibration corpus, structural surgery

| Lever | Mechanism | Evidence | Fit | Cost | Risk | Sources |
|---|---|---|---|---|---|---|
| RCO exact-budget Riemannian allocation | soft K-way format choice incl. drop, optimised on model loss | [C] SOTA claim; Unsloth: ISTA Coder Aider 47.6 vs base 78.2 | High as bit allocator on stratified loss | 3-7 d + ~1 d compute | blockwise loss; overfit | [2605.00649](https://arxiv.org/abs/2605.00649), [RCO](https://github.com/IST-DASLab/RCO) |
| Calibration domain mix for knowledge/multilingual | stratify factual, long-tail, multilingual | [C] domain moves mask 4-9x more than resampling | High; supports the thesis | ~2 d | dilutes code saliency | [2610.41366](https://arxiv.org/abs/2610.41366), [2611.07654](https://arxiv.org/abs/2611.07654) |
| Per-language calibration audit | add target-language calibration | [M by authors] Lithuanian -21.4 vs English -1.7 at 25%; contrary on gpt-oss-20b | High | 0.5-1 d + requant if set changes | model-specific | [2611.07654](https://arxiv.org/abs/2611.07654), [2610.15578](https://arxiv.org/abs/2610.15578) |
| Expert-balanced / self-generated calibration (MoEQuant, EAQuant) | affinity-weighted Hessians, generated text for under-covered experts | [C] +10 HumanEval at 4-bit | High; drops into imatrix/GPTQ | 1-3 d + requant | diversity collapse | [2505.03804](https://arxiv.org/abs/2505.03804), [2506.13329](https://arxiv.org/abs/2506.13329) |
| MAN/MSAN gate-free saliency | rank by mean activation norm over routed tokens | [C] +4.0 avg on task-agnostic pruning | Good; check set difference first | hours | overlap likely at 19% | [2606.15716](https://arxiv.org/abs/2606.15716) |
| PEEP / DCEP / HodgeCover joint subset | greedy coverage of output subspace | [C] best avg at 50-75% kept | Small delta at 81% kept | ~1 d + requant | duplicates HOPE | [2610.41236](https://arxiv.org/pdf/2610.41236), [2605.13997](https://arxiv.org/pdf/2605.13997) |
| EvoESAP per-layer budget search | evolve per-layer keep counts | [C] +19.6% at 50%; [C] reproduction no gain at 25% | Low at 19% | days | wasted search | [2603.06003](https://arxiv.org/abs/2603.06003) |
| Protect super experts | pin massive-activation experts | [M by authors] pruning 3 collapses AIME | **Done**: 77 kept in MXFP4 | none | none | [2507.23279](https://arxiv.org/abs/2507.23279) |
| Layer/Block Drop | drop redundant MoE layers to fund width | [C] Mixtral 92% at 6x | Counter-thesis control only | ~1 d | knowledge damage | [2406.02500](https://arxiv.org/abs/2406.02500) |
| Attention-sublayer drop | drop redundant attention sublayers + KV | [C] Llama-2-70B -2.4% at 50% | V4.1 attention already compressed; long-context risk | ~1 d | retrieval loss hidden from short kl32 | [2406.15786](https://arxiv.org/abs/2406.15786) |

### 2.6 Quantization and byte reclamation

| Lever | Mechanism | Evidence | Fit | Cost | Risk | Sources |
|---|---|---|---|---|---|---|
| GSQ grid-assignment refinement | Gumbel-softmax over grid levels, same GGUF format | [C] closes most gap to QTIP at 2-3 bpw; ISTA IQ1_M recovery claim not reproduced exactly | Med-high; direct on IQ2/NVFP4, IQ1_M codebook needs adaptation | several days | adaptation unproven | [2604.18556](https://arxiv.org/abs/2604.18556), [GSQ](https://github.com/IST-DASLab/GSQ) |
| YAQA KL-Hessian rounding | Kronecker-factored end-to-end Fisher | [C] ~30% lower KL | Medium; heavy compute; easier on dense | 1-2 wk | Fisher through 1.75-bit model | [2505.22988](https://arxiv.org/abs/2505.22988) |
| GuidedQuant | gradient-saliency-weighted layer objective | [C] 2-bit ppl 23.3->8.8 | Med-high; plugs into GPTQ | 3-5 d | noisy saliency | [2505.07004](https://arxiv.org/abs/2505.07004) |
| GPTAQ | calibrate against FP-model outputs | [C] consistent over GPTQ | High for lever 1 overlay | ~1 d + requant | low | [2504.02692](https://arxiv.org/abs/2504.02692) |
| Per-expert mixed precision (MxMoE, MoPEQ, Q-Strata, AlphaQ, GEMQ, MC-MoE; 2 entries merged) | bits by Hessian x frequency under budget | [C] MxMoE -2.4 ppl at 2.25 bit | High; fork needs per-tier stacked tensors | 2-4 d + requant | frequency bias against rare knowledge experts | [2505.05799](https://arxiv.org/abs/2505.05799), [2509.02512](https://arxiv.org/abs/2509.02512) |
| Trellis expert quants (IQ1_KT/IQ2_KT, CurveTQ) | trellis codes + incoherence | [C] best-in-class at 1.83 bpw on Kimi-K2 | Not in mainline llama.cpp: breaks Metal/Vulkan portability | 1-2 wk | portability; decode ALU | [2406.11235](https://arxiv.org/abs/2406.11235), [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) |
| Hadamard incoherence for experts | rotate MoE input, fold into weights | [C] QuaRot 4-bit -0.47 ppl | Breaks stock llama.cpp; imatrix redo | ~1 wk | portability | [2404.00456](https://arxiv.org/abs/2404.00456) |
| AutoRound | signed-gradient rounding, GGUF export | [C] INT2-mixed R1 97.9% | Low; exports K-quants | days | format mismatch | [auto-round](https://github.com/intel/auto-round) |
| EoRA (2 merged) | rank-r residual of quant error in activation eigenspace | [C] large gains at 50% sparsity | Dense only, small rank: rank 64 at 1-3 GiB always-read would cost ~4-12 tok/s [X] | 1-3 d | bandwidth | [2410.21271](https://arxiv.org/abs/2410.21271) |
| Super-weight sparse side table | keep a few critical scalars exact | [C] RTN competes with SOTA when kept | Largely covered by MXFP4 super-experts; check dense tensors | ~1 d | likely no gain | [2411.07191](https://arxiv.org/abs/2411.07191) |
| Lossless entropy coding (DFloat11, ECF8) | Huffman-code exponents, decode in-kernel | [C] BF16 -> ~11 bits | Only on remaining BF16 (vision, embeddings); ~0 on IQ1 codes | 1 h to measure | small gain | [2504.11651](https://arxiv.org/abs/2504.11651) |
| Engram gate-aware precision (GateRQ, CP trellis) | bits on Engram rows follow gate weight | [C] on V4.1: ~1 PopQA pt at 1.5 bits/lookup; Engram removal -36.8 PopQA | Check current Engram row format first; NVMe bytes not RAM | 2-5 d | format change in both runtimes | [2610.35985](https://arxiv.org/abs/2610.35985), [2610.21810](https://arxiv.org/abs/2610.21810) |
| Embedding table to NVMe row store | serve token_embd like Engram | [C] Engram offload <3% | ~0.5-1 GiB freed = 2-4 experts/layer [X] | 0.5-1 d | marginal | [2601.07372](https://arxiv.org/html/2601.07372v1) |
| Lazy-load vision tower | page ViT in on first image | none | Engine only; ~1 GiB [X] | 0.5 d | first-image latency | [multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md) |

### 2.7 Bringing the pruned 72 experts/layer back from a RAM/SSD tier

| Lever | Mechanism | Evidence | Fit | Cost | Risk | Sources |
|---|---|---|---|---|---|---|
| Gate 0 oracle (U384 at same quants) | measure the ceiling before building | [M] m 0.066 median; CSS 0.38; lever 2 null at equal bytes | Required first | 0.5-1 d | if < ~0.02 kl32, thesis rests on knowledge buckets | [COVERAGE_RESULT](../COVERAGE_RESULT.md), [LEVER2B](../levers/LEVER2B_RESULT.md) |
| Exact cold tier: NVMe + LRU/heat cache | cache hits run exactly; misses fall back | [C] llama.cpp #29887 30.8->67.8 tok/s at 89% hit; GLM 2-GPU 33->16 at 43.5% | Thor needs >=85-90% hit at 0.5 GB/s Engram-safe budget [X]; determinism trap | 4-6 d | NVMe contention; timing-dependent output | [2401.14361](https://arxiv.org/abs/2401.14361), [disc. 23324](https://github.com/ggml-org/llama.cpp/discussions/23324) |
| Per-prompt tail set at prefill (PreMoE, eMoE, MoE-CORE init) | score tail experts from prompt router logits, load once, freeze | [C] R1 97.2% MATH500 at 50% experts | Best Thor fit: one bulk read, deterministic | 2-4 d after ring | topic drift in agent sessions | [2505.17639](https://arxiv.org/abs/2505.17639), [2610.01950](https://arxiv.org/abs/2610.01950) |
| Miss substitution (BuddyMoE, SMoE) | resident buddy or survivor reroute on miss | [C] +10% tok/s; S6 bias-to-similar null [M] | Floor behaviour; U312 already = masked case | ~1 d | determinism | [2511.10054](https://arxiv.org/abs/2511.10054), [2508.18983](https://arxiv.org/abs/2508.18983) |
| Gate-weight threshold for tail fetch | fetch only high-weight tail picks | [C] HOBBIT, AdapMoE | Cuts NVMe demand 2-4x [X] | <1 d | another hyperparameter | [2411.01433](https://arxiv.org/abs/2411.01433), [2408.10284](https://arxiv.org/abs/2408.10284) |
| DSpark drafter as prefetch oracle | route draft hidden states to prefetch | [C] SP-MoE 1.07-3.5x | Lookahead free; 2-3 experts/step at 0.5 GB/s | 2-3 d | budget is the binding term | [2510.10302](https://arxiv.org/abs/2510.10302) |
| Cross-layer predictors (Fate, AdapMoE, ProMoE, SeqMoE, PreScope; 2 entries merged) | predict next-layer experts | [C] Fate 97% accuracy; Edge0 prerouter costs 3.9 pts when it replaces routing | Only exact-routing variants fit | 1-5 d | coarse-MoE numbers | [2502.12224](https://arxiv.org/abs/2502.12224), [2410.22134](https://arxiv.org/abs/2410.22134), [2609.12978](https://arxiv.org/abs/2609.12978) |
| Learned cache replacement / per-layer capacity | forecast Belady, non-uniform slots | [C] FlashMoE +51% hit vs LRU; SLRU no better than LRU in RFC | Policy only | 1-2 d | small if per-prompt set used | [2601.17063](https://arxiv.org/abs/2601.17063) |
| Cache-aware / cache-conditional routing (2 merged) | bias router toward cached experts | [C] ~2x mobile; [M] S6 bias sidecar null on KL | Speed only; moves away from teacher | ~1 d (bias exists) | contradicts KL goal | [2412.00099](https://arxiv.org/abs/2412.00099), [2611.20119](https://arxiv.org/abs/2611.20119) |
| Mixed-precision tiering (HOBBIT; 2 entries merged) | low-bit resident copy of all, high-bit on demand | [C] 9.93x vs offload on Orin | 72x40 at ~1 bpw = 15-20 GiB: does not fit Thor | 1-2 wk | matched-bytes loss | [2411.01433](https://arxiv.org/abs/2411.01433) |
| Shared Engram/expert O_DIRECT scheduler | in-process priority, Engram first | [M] Engram 1.2 ms/tok; G0b 0.5 GB/s cap; ioprio ineffective | Required plumbing for any Thor tier | 2-3 d | Engram p95 regressions | in-house |
| U384-tiered GGUF (`--moe-cache-mib`, `-cmoe`, `-ot`) | all 384 in RAM, hot set on GPU | [C] 1.29-2.5x at 77-95% hit | Production; discrete-GPU PCs only | 1-2 d | 127 GB in 128 GB RAM is tight; races GSQ IQ1_M at equal bytes | [moe-cache blog](https://www.developersdigest.tech/blog/llama-cpp-moe-offload-n-cpu-moe-vs-moe-cache-2026), [HF guide](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide) |
| mmap/page-cache paging (unified memory) | OS pages tail experts | [C] Metal RFC 38.1->27.5 tok/s at 64/128 slots | Correctness fallback only; faults far slower than O_DIRECT | ~1 wk Mac | OOM/wedge hazard on Thor | [disc. 23324](https://github.com/ggml-org/llama.cpp/discussions/23324), [flash-moe](https://github.com/Anemll/flash-moe) |
| CPU compute of RAM-tier experts (Fiddler, KTransformers deferral) | run missed experts on CPU | [C] KTransformers +33% decode | Not useful on Thor; deferral not teacher-exact | 0 on GGUF | alters outputs | [2402.07033](https://arxiv.org/abs/2402.07033) |
| CPU-GPU hybrid recipes (Ostinato, `-ot` maps) | ship frequency-ranked `-ot` maps | [C] | PC distribution only | 1-2 d docs | small-batch cliff | [2611.11533](https://arxiv.org/pdf/2611.11533) |
| Generic "restore from RAM tier on demand" | page in on router demand + stand-in fallback | none on quality | Already failed in-house as swap-in (2a/2b) | 1-2 wk | repeats a failed lever | [2609.18063](https://arxiv.org/abs/2609.18063) |

### 2.8 Looped depth, latent thought, contrastive decoding

| Lever | Mechanism | Evidence | Fit | Cost | Risk | Sources |
|---|---|---|---|---|---|---|
| Looped adapter over layers 24-35 (4 entries merged) | 33-35M LoRA + gates re-run 12 layers 2-3x | [C] LCB 33 items 75.8->84.8 (T=2); at 1.75 bpw 57.6->66.7; thinking tokens -19-37%; attribution and licence unverified | Trained on unpruned weights: re-fit needed; +30% layer bytes per pass | 3-6 d + re-fit | small n; no licence; speed | [tiltastech](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/), [article](https://pasqualepillitteri.it/en/news/38443/looped-deepseek-v41-552b-model-runs-on-a-mac) |
| LoopCD | contrast final vs earlier loop pass | [C] Ouro AIME24 61.9->73.3 | Only with looping | hours after loop | omega tuned on code | [2610.02185](https://arxiv.org/abs/2610.02185) |
| CoLa / Dr.LLM layer skip-repeat | search or learn per-input layer chains | [C] gains on math/commonsense | Cheap diagnostic: repeat 24-35 with no adapter | hours (static) | untrained repeats usually hurt | [2507.07996](https://arxiv.org/abs/2507.07996), [2510.12773](https://arxiv.org/abs/2510.12773) |
| Retrofitted recurrence curriculum | convert to prelude/recurrent/coda + continued training | [C] 1B models | Recipe guidance only | prohibitive | n/a | [2511.07384](https://arxiv.org/abs/2511.07384) |
| CoLaR latent compression head | one latent step replaces 4-16 tokens | [C] V4-Flash GSM8K n=30 EM 40->46.7; </think> closes only 30-40% | Built for V4-Flash; retrain | days | broken termination | [HF](https://huggingface.co/nmitchko/deepseek-v4-Flash-CoLaR) |
| Pause / latent tokens | learned dummy tokens | [C] small dense only | Speculative | days-weeks | little evidence | [2505.12629](https://arxiv.org/html/2505.12629v1) |
| SCMoE self-contrast | contrast top-k vs weak routing | [C] Mixtral GSM8K 61.8->66.9 at 1.3x latency | Untested on 384 experts | 3-5 d; -20-30% decode | amplifies quant noise | [2405.14507](https://arxiv.org/abs/2405.14507) |
| DoLa | contrast final vs early layer logits | [C] TruthfulQA +12-17 | Extra lm_head is always-read bytes | 2-3 d; -5-10% decode | mixed evidence | [2309.03883](https://arxiv.org/abs/2309.03883) |
| Drafter-as-amateur CD (SCD, DCD) | subtract drafter logits | [C] CD beats greedy on GSM8K | Drafter too close to target; breaks spec==AR | 2-4 d | weak contrast | [2402.14874](https://arxiv.org/abs/2402.14874), [2309.09117](https://arxiv.org/pdf/2309.09117) |

### 2.9 Decode, spec-decode, kernels, KV and system efficiency

| Lever | Mechanism | Evidence | Fit | Cost | Risk | Sources |
|---|---|---|---|---|---|---|
| Fused MoE megakernel | one persistent kernel per MoE layer | [M] V4.1 40% roofline; KDA fusion +4.8% | Biggest lossless lever; engine only | 1-2 wk | re-gate exactness | [2609.04244](https://arxiv.org/pdf/2609.04244) |
| llama.cpp top-k fusion for 312 experts | extend fused routing to non-power-of-two | [C] +2.4% at 288 experts | Direct for the fork (check Metal/Vulkan) | hours-1 d | low | [disc. 17621](https://github.com/ggml-org/llama.cpp/discussions/17621) |
| Dynamic / reduced top-k (ACE, ASET, Ban&Pick, LExI, NAEE, Alloc-MoE, 2/3-activation; 3 entries merged) | fewer active experts per token | [C] 2/3 kept = 98.8% at 1.2-1.7x | Opt-in speed mode; or reallocate k at equal mean for fidelity | hours-3 d | long-tail knowledge loss; DSpark accept | [2609.25809](https://arxiv.org/abs/2609.25809), [2509.02753](https://arxiv.org/html/2509.02753v1) |
| Intra-expert activation sparsity (TEAL, WINA) | skip low-activation neurons | [C] MoE 1.37x e2e | Engine only; needs down-proj re-layout | 2-4 d | KL compounding with IQ1_M | [2605.08575](https://arxiv.org/abs/2605.08575), [2408.14690](https://arxiv.org/abs/2408.14690) |
| Expert-budgeted verify (MoE-Spec, AcceptMoE, EVICT) | cap expert union on verify rows | [C] speedup at small quality cost | Direct fit (spec is union-bound) | 1-3 d | breaks spec==AR | [2602.16052](https://arxiv.org/html/2602.16052v1) |
| DSpark tuning (typical accept, adaptive K, tree) | tune native drafter | [M] typical accept +11% on DFlash; DDTree no gain | Direct | 1-2 d | sampling distribution change | [2610.34440](https://arxiv.org/pdf/2610.34440) |
| FR-Spec / VocabTrim drafter lm_head | draft over frequent vocab subset | [C] 1.12-1.24x; [M] GLM draft lm_head was largest drafter cost | Lossless; hurts non-English acceptance | 1-2 d | multilingual acceptance | [2502.14856](https://arxiv.org/abs/2502.14856) |
| SuffixDecoding / n-gram drafts | draftless suffix-tree drafts | [C] 2.8x agentic; [C] -14% when chained in llama.cpp | High for edits; production | 1-3 d | none at fresh prose | [2411.04975](https://arxiv.org/abs/2411.04975) |
| Block-diffusion drafter (DFlash, D2SD) | parallel block drafts | [M] 1.70x on 122B dense-ish; drafter fine-tune dead here | Weak: verify union grows with K | 1-2 wk | training failed before | [2602.06036](https://arxiv.org/abs/2602.06036) |
| Quantized self-speculation (QSpec, QuantSpec) | lower-bit view drafts | [C] up to 2.5x long ctx | No lower-bit view of 1.75-bpw experts | days-weeks | ~0 gain | [2502.10424](https://arxiv.org/pdf/2502.10424) |
| Layer-skip self-spec (SWIFT, CLaSp, LayerSkip) | skip layers to draft | [C] 1.3-1.7x dense | Below DSpark | 3-5 d | untested on MoE | [2410.06916](https://arxiv.org/abs/2410.06916) |
| Multi-stream batching + OEA routing (2 entries merged) | batch streams; share experts across tokens | [C] Spark V4-Flash 19.7 -> 52 tok/s aggregate at 4 streams; OEA -39% MoE latency | Answers the union question; fleet use | 1-2 wk | per-stream latency | [forum](https://forums.developer.nvidia.com/t/1x-dgx-spark-deepseek-v4-flash-0731-on-llama-cpp-131k-ctx-slot-19-7-tok-s-single-stream-52-tok-s-4-concurrent/379129), [2511.02237](https://arxiv.org/abs/2511.02237) |
| Indexer acceleration (IndexCache, HISA, SPIN) | reuse or hierarchically score indexer | [C] +8.4% to 1.2x e2e | High at 200k+ | 3-7 d | lossy cross-layer reuse | [2603.12201](https://arxiv.org/html/2603.12201), [2603.28458](https://arxiv.org/html/2603.28458) |
| FP4 KV for compressed attention | QAT'd FP4 main KV, FP8 SWA | [C] V4.1 report; [M] ledger shows ~1.7 GiB/1M tokens (trained FP4) | Likely done in engine; verify llama.cpp does not fall back to f16 | 0-5 d | backend support | [vLLM blog](https://vllm.ai/blog/2026-04-24-deepseek-v4?lang=en-US) |
| Generic 4-bit KV (KIVI, KVQuant) | per-channel K / per-token V | [C] | Superseded by native FP4 | days | SWA sensitive | [2402.02750](https://arxiv.org/abs/2402.02750) |
| Prefix caching / KV persistence | reuse shared prefixes across turns | standard | High for agents | 1-3 d | invalidation with Engram/indexer | [llama-server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) |
| SpecPrefill | drop low-importance prompt tokens | [C] up to 7.66x TTFT | Lossy; overlaps indexer | 2-4 d | breaks exact code refs | [2502.02789](https://arxiv.org/abs/2502.02789) |
| Agent context pruning (SWE-Pruner, Squeez) | prune tool output before context | [C] -23-54% tokens, slight success gain | Harness-side, model-independent | 1-3 d | hides needed lines | [2601.16746](https://arxiv.org/abs/2601.16746) |
| CUDA graphs | capture decode graph | [M] already closed (AR 26.35) | Done | done | n/a | - |
| Jetson clocks / MAXN / EMC check | pin clocks | [C] MAXN used for MLPerf | Record in every bench header | minutes | thermals | [NVIDIA blog](https://developer.nvidia.com/blog/tensorrt-edge-llm-completes-the-mlperf-edge-agentic-benchmark-6-4x-faster-on-jetson-agx-thor/) |

### 2.10 Measurement and positioning

| Lever | Mechanism | Evidence | Fit | Cost | Risk | Sources |
|---|---|---|---|---|---|---|
| Head-to-head on ISTA's own trade-off | knowledge/multilingual/general probes + bf16-teacher kl32 for both | [C] ISTA card: SWE-V 77.0 vs 81.2, LCB 88.6 vs 89.7; no KL or knowledge numbers; their KL ref is a quantized model | Direct; registered k comparison pending | 1-2 d | code loss may narrow claim to "generalist" | [ISTA Coder](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF) |
| TV / flip rate beside KL | rank arms by TV | [M by authors] KL mis-ranks 11% vs 1% for TV; TV predicts spec acceptance | Immediate | hours | top-32 truncation | [2610.00694](https://arxiv.org/abs/2610.00694), [2407.09141](https://arxiv.org/abs/2407.09141) |
| KL "silent zone" rule | close arms decided by paired task evals | [M by authors] near-baseline rho ~0 | Applies to U312-variant comparisons | none | none | [2606.19558](https://arxiv.org/abs/2606.19558) |
| Divergence@32 trajectory agreement | greedy 32-token agreement | used by Unsloth | Shared methodology with Unsloth | one teacher pass | seqmax sensitivity | [Unsloth](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs) |
| PopQA / IKP popularity bins | recall by entity popularity | [M by authors] IKP log-linear in params (R² 0.91) | Ideal for the thesis | ~0.5 d/model | contamination; score abstain | [2604.24827](https://arxiv.org/abs/2604.24827), [2608.19670](https://arxiv.org/abs/2608.19670) |
| tinyBenchmarks / MMLU-ProX Lite / SimpleQA Verified | small ranking-preserving subsets | [M by authors] within ~2% | Use reasoned MC | hours | MC understates generative damage | [2402.14992](https://arxiv.org/abs/2402.14992), [2503.10497](https://arxiv.org/abs/2503.10497) |
| Paired stats, k samples, power plan | McNemar, k>=3 | [C] prediction noise > data noise | Immediate | ~3x eval time | none | [2411.00640](https://arxiv.org/abs/2411.00640) |
| Flip-direction / confident-wrong audit | count flips, ECE on lost facts | [M by authors] flips at equal accuracy | Reliability story ISTA lacks | hours | needs teacher answers | [2607.01444](https://arxiv.org/abs/2607.01444) |
| Matched-byte frontier: U312 vs GSQ IQ1_M (384) vs RCO Coder (192 @ IQ2) | same probes, three points | [C] quant beats prune above ~3-4 bit; [M] UD-Q2_K_XL beat REAP-216 at matched bytes on GLM | Defines the claim | 2-3 d | GSQ IQ1_M may win on knowledge where it fits | [2510.13999](https://arxiv.org/abs/2510.13999), [GSQ](https://huggingface.co/collections/ISTA-DASLab/gsq) |

---

## 3. Specific answers

### 3a. Levers that could put U312 below ISTA's Coder on general-text KL while keeping 312 experts

Starting point: ISTA drops a median 41% of the teacher's routing weight on our subdomains; U312 drops 6.6%. On
multilingual it is 58% vs 5%. ISTA keeps experts at IQ2_XXS (~2.06 bpw) vs our mostly IQ1_M (1.75 bpw), so per kept
expert ISTA is more precise. [X] On general and multilingual text U312 is likely already below ISTA in kl32, because
routing-mass loss of that size usually dominates a 0.3 bpw precision difference. On code subdomains it may not be.
The registered k comparison decides this; do not claim it before then.

Levers that lower U312's general kl32 at fixed 312 experts and fixed bytes, in order of cost:
1. TempQuant global temperature (hours; shrinks kl32 by logit rescale only).
2. Lever 3 norm-gain KD with a general/multilingual-stratified KD mix, plus the tail-mass bucket and divergence-selected tokens.
3. Router KD (joint with lever 3).
4. Mean-shift bias correction.
5. GPTAQ, then GuidedQuant, on the NVFP4 overlay (same bytes, same speed).
6. Calibration re-mix + affinity-weighted imatrix, then RCO-style re-allocation of the 40 IQ2/Q3 slots (and possibly IQ1_S/IQ2_XXS trades) on a stratified loss.
7. GSQ-style refinement of the IQ2 slots and, if adaptable, the IQ1_M codes.
8. Resident stand-ins for the 72 (constant, then tilted novice): keeps 312 real experts but approximates the rest.

Not on this list: EoRA on experts (bytes), YAQA (cost), trellis/Hadamard (portability).

### 3b. Levers that bring the pruned 72 experts/layer back from a RAM/SSD tier

Prerequisite: **Gate 0 (U384 oracle)**. Lever 2a/2b swapped experts at equal bytes and never added any, so the
"more experts" ceiling is still unmeasured.

- **Thor (unified memory; the tier is NVMe under a ~0.5 GB/s Engram-safe budget):**
  - Per-prompt tail set loaded at prefill. This is the best fit: deterministic, one read, no per-token I/O.
  - Exact cold tier with an LRU/heat cache, a gate-weight fetch threshold and DSpark-driven prefetch.
  - The shared Engram/expert I/O scheduler, which is required plumbing.
  - Miss fallback: substitution or a stand-in.
  - Optional: re-run the lever-3 gains with the tier active.
- **llama.cpp, discrete GPU + 128 GB RAM:** a U384 GGUF with `--moe-cache-mib` / `-cmoe` works with upstream code
  today. It runs in exactly the same memory class as GSQ IQ1_M unpruned (120.7 GB), so the comparison is a direct one.
- **Unified-memory Macs and Strix Halo:** only mmap/slot-pool paging (the RFC is unmerged), as a correctness
  fallback, slow.
- **The resident alternative to a tier:** stand-ins (≤0.5 GB) or delta-compressed tail experts (3-6 GB; that is over
  the 3 GiB budget unless something else is demoted).

---

## 4. Popular ideas unlikely to help U312, and why

| Idea | Why not here |
|---|---|
| Expert merging (MergeMoE, HC-SMoE, REAM) | Generative evidence favours pruning (REAP beat REAM 16/20); merged weights are requantized to IQ1_M anyway |
| EvoESAP / non-uniform per-layer budgets | Reproduction showed no gain at 25% prune; U312 prunes 19%; complicates stacked GGUF tensors |
| Raising top-k above 6 | +33% expert bytes at k=8 on a bandwidth-bound device; out-of-distribution gate mass |
| Cache-aware routing / router bias toward resident experts | Moves away from the teacher; S6 bias sidecar was null on KL [M] |
| Swap-in from the full pool at equal bytes | Already failed (lever 2a/2b, d -0.0004) [M] |
| HOBBIT-style low-bit copies of all experts on Thor | 15-20 GiB extra does not fit the ~3 GiB budget |
| CPU compute of missed experts (Fiddler, KTransformers) on Thor | Unified memory: the GPU already reads in place; deferral is not teacher-exact |
| mmap/page-fault paging on Thor | Far slower than explicit O_DIRECT; OOM/GPU-wedge history on this box |
| EoRA on routed experts, or high-rank EoRA on the dense path | Bytes on experts; every always-read GB costs ~3.5-4 tok/s |
| Trellis (IQ1_KT) and Hadamard-rotated experts | Not in mainline llama.cpp: breaks the Metal/Vulkan/CPU distribution |
| Quantized self-speculation, layer-skip self-spec, block-diffusion drafter | No lower-bit view of 1.75-bpw experts; verify cost dominated by expert union; drafter fine-tune dead [M] |
| CUDA graphs | Already closed [M] |
| Full QAT (ParetoQ), RLVR, length-penalised RL, TTT | Weeks of rollouts at 25 tok/s, or infeasible backprop; RL drifts away from teacher fidelity |
| Layer/Block Drop, attention drop | Opposite of the thesis; V4.1 attention already compressed; long-context risk |
| XTC sampler | Raises KL by design; list as do-not-enable |
| "Protect super experts" | Already done (77 MXFP4 bit-exact) |
| Lossless entropy coding of IQ1_M codes | Codes are near-uniform; only remaining BF16 tensors could gain |
| DoLa / contrastive decoding with extra lm_head | Extra always-read bytes; unproven on MoE; mixed evidence |
| Pause/latent tokens, CoLaR as shipped | Small-model evidence or broken termination; built for V4-Flash, not 1017 |

---

## 5. Extrapolations in this document (all [X])

- Every "expected gain on U312" figure in §1, in particular:
  - Router KD at -0.01 to -0.04 kl32.
  - Re-allocation at -0.01 to -0.03.
  - Megakernel at 30-35 tok/s.
  - Top-k speed mode at +15-25%.
  - Looped adapter's transfer to U312.
- Tier sizing is our own arithmetic, not measured on V4.1 routing: hit rate ≥85-90% at 0.5 GB/s, ~350 experts in
  3 GiB, and 2-4x fewer fetches from a gate threshold.
- The claim that U312 is probably already below ISTA on general-text kl32, inferred from routing-mass coverage. It is
  pending the registered k comparison.
- The bandwidth cost of EoRA and DoLa, derived from the measured ~3.5-4 tok/s per always-read GB.
- Embedding and vision byte reclamation sizes, which are unmeasured.

---

## 6. Audit against our own record (added 12-07, interactive; owner: "have we used every lever?")

Sources: QUALITY_LEVERS.md, RESULTS.md, LEVER1/2 results, S6/S10 docs, SPRINT_LOG. Loop counts were re-checked in S10_L2_LOOPS*.md.

| Axis | Status | What we did / what is left |
|---|---|---|
| **Which experts to keep** | **At ceiling (measured)** | 312/384 with stratified calibration (tool calls kept); super-experts kept exact in MXFP4. Coverage m median 0.066 (ISTA 0.413). Expert swap-in at equal bytes FAILED twice (2a, 2b). Per-layer budget search buys little at a 19% prune. Merging: not promising (§2). |
| **Dense-weight precision** | Done, small headroom | Lever 1 GPTQ NVFP4: kl32 0.490 -> 0.473. GPTAQ / GuidedQuant could add a little at the same bytes (1-5 d, portable). |
| **Expert-quant quality per byte** | **Open; the biggest remaining fidelity lever; expensive** | Experts are plain ggml IQ1_M rounding. GSQ-style learned assignment keeps the GGUF types (portable), but IQ1_M adaptation is unproven and the cost on one Thor is unknown (several days + requant). Calibration re-mix + exact-budget IQ1/IQ2 slot reallocation is the same class. Trellis/QTIP are better but not portable to mainline llama.cpp. |
| **Bring pruned experts back** | Untried; gated | Gate 0 (U384 oracle KL) first: it caps the whole family. Then per-prompt tail set at prefill (Thor), NVMe cold tier, a U384-tiered GGUF for discrete-GPU PCs (`--moe-cache-mib`, production upstream). Routing bias toward cached experts was null (S6). |
| **Post-hoc recovery on the same weights** | In progress | Lever 3 norm-gain KD training now. Untried: Router KD joint arm, lever-3 objective tweaks, TempQuant, stand-ins for pruned experts, looped adapter (bandwidth cost; licence of trainer code to check). |
| **Inference-time defects** | **Untried; cheapest; measured need** | U312 loops on 45/150 humanevalpack_rust items (U312g 27/150, A192 1/150): the largest measured U312 defect, and in the very domain the 312-expert thesis is meant to win. Levers: loop detect + redraw with a DRY baseline, TGAS control vector, reasoning budget, DSML grammar. All take hours to 2 days and port to llama.cpp. |
| **Speed** | Partly done | DSpark spec, C1 prefix cache, CUDA graphs done. Open: multi-stream (§7.8 measurement), spec tuning, fused MoE megakernel (40% -> 55-60% of roofline; 1-2 weeks, CUDA only). |

**Verdict.** We have not hit the ceiling. The selection axis is done. Three axes remain:
- **Expert-quant quality per byte (GSQ-class):** expensive, but the only big fidelity lever left at the same size.
- **Pruned-expert tiering:** decided by Gate 0.
- **Inference-time loop control:** cheap, and it fixes the defect that most undercuts the Rust/niche claim.

None of these needs a new REAP.
