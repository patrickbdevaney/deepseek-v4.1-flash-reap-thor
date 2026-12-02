# Calibration data design + mask-discriminating evaluation (audit, 2026-11-02)

Scope: calibration design for domain expert masks (192/384 uniform) and evaluation that can rank
masks that differ by small amounts. Web research only; nothing was run. Verdicts refer to the
method in `00_context.md`. **[EXTRAP]** marks extrapolations beyond what a source measured.

---

## 0. Executive verdicts (ranked by expected impact / cost)

| # | Verdict | What | Cost | Expected gain |
|---|---|---|---|---|
| 1 | **CHANGE** | Rank the 18 candidates with paired, power-planned task evals. Use kl32/top-1 only to **filter** damaged candidates, not to choose the top 3. Treat candidates whose kl32 bootstrap CIs overlap as ties. | ~0 GPU, analysis only | Avoids picking on noise. Near-baseline KL/top-1 vs task correlation is ρ≈0 (§3.1), and our own GLM top-1 null result matches. |
| 2 | **CHANGE** | Replace the A192 self-traces (~15%) with **teacher-generated** responses, or failing that verifier-filtered A192 traces. Run the cheap ablation in §2.3 first. | ablation: CPU over banked stats; regeneration: API or offline | Every primary source generates calibration responses with the **unpruned / target** model (EASY-EP, SSGR, HOPE, RAC). A192 traces also carry the known degraded-DSML tool calls. |
| 3 | **ADD** | Split-half / bootstrap **stability of keep-sets** on the banked statistics (per layer Jaccard, domain-only rows). If the domain-marginal Jaccard is below ~0.95, add tokens or shrink HOPE's off-diagonal. | CPU, hours | HOPE needs ~8-10k prompts for 99% prune-set agreement. We have 409.6k tokens per domain, probably under that, and the pairwise F is the noisiest term (§1.1). |
| 4 | **CHANGE / ADD** | Weight saliency toward **response (assistant) tokens**. Check how many of the 409.6k tokens are model-response tokens rather than documents or repo text. | re-aggregation of banked stats | EASY-EP: question-only calibration loses 13-36 pts on LiveCodeBench vs question+own output. MESA: calibrating in the scoring regime restored routing structure. |
| 5 | **ADD** | A free-running metric: the mask generates, the teacher scores (teacher NLL / top-1 on the mask's own tokens). Teacher-forced replay kl32 misses compounding error. | teacher prefill over ~50-100k generated tokens per top-3 candidate | Catches exposure-bias failures (REAP: JSD grows with position). This is the closest cheap proxy to generation quality **[EXTRAP]**. |
| 6 | **ADD** | Router-entropy diagnostic from the banked routing (H̄ vs 0.85·log2 384 = 7.30 bits). If over-dispersed, add a MESA-style minimax domain-loss pass. | CPU, minutes | Only matters if routing is flat. If it is, global scores average out the domain signal (§1.6). |
| 7 | **KEEP** | 8192-token rows, chat template applied, thinking + chat mix, ≥10% tool-call tokens, stratified sub-areas, protected general slice. | — | Supported by REAP, MESA, SSGR and EASY-EP cross-domain collapse (§1). |
| 8 | **ADD (low)** | Prefer hard but solvable prompts, the teacher's median-length correct answer, and activation-diversity dedup (COLA). | small | +1-3 pts in dense-pruning papers; untested for MoE expert selection. |

---

## 1. Calibration data

### 1.1 Size: tokens per domain, and when more stops helping

- **HOPE (arXiv 2609.18916, 2026-09; the criterion we use).** Prune-set agreement with the final set reaches 99% at **≈8k prompts for REAP and ≈10k for HOPE** (Qwen3.5-122B-A10B, Evol-CodeAlpaca, 50% prune). HOPE needs more because it estimates pairwise statistics. The calibration was all 111k Evol-CA prompts with **unpruned-model generations** (max sequence 8192, generation budget 2048), plus full SWE-bench-Verified agent trajectories from the unpruned model (truncated at 100k tokens). Jaccard is >0.95 across seeds but **0.60-0.61 across calibration sets** (App. D.1, Fig. S6). https://arxiv.org/html/2609.18916v1
  - *Implication for us:* 409.6k tokens per domain is likely one to two orders of magnitude below HOPE's convergence point, if ~8-10k prompts at ~1-3k tokens each means ~10-30M tokens **[EXTRAP: their per-prompt token count is not stated]**. On the other hand, our domain score is mixed with code, agentic and general statistics from other buckets, and the per-expert REAP marginal converges sooner than the pairwise F. Rough load: with 6 active experts the 384x384 F gets about 0.4M·15 / 73.5k ≈ **80 co-selections per pair on average**, and most pairs get far fewer. That is noisy.
  - **Verdict: ADD the stability check (verdict #3).** Split the domain rows in half (or bootstrap ×20), recompute the keep-set per layer, and report mean and minimum Jaccard plus the swap count at the 192 boundary. Act only if unstable. Cheap fixes, in order: shrink F toward its diagonal by λ ∝ 1/count; raise the domain to ~1-2M tokens.
- **REAP (arXiv 2510.13999 v2).** No size ablation. For models ≥110B it used **12,228 samples up to 16,384 tokens** without packing, plus 4,096 reasoning samples (Open-R1 MoT) for reasoning models. Kimi-Linear used 24,414 samples. https://arxiv.org/html/2510.13999v2
- **EASY-EP (arXiv 2504.06792, DeepSeek-R1/V3, 256 experts).** 5 demonstrations recover >90% of the critical experts and 25 recover 99% (overlap metric, per domain, *including the model's own long outputs*). 25-shot vs 10-shot overlap is 93%. https://arxiv.org/html/2504.06792v2. This is fewer than HOPE needs because each R1 output is thousands of tokens and the selection is a single-criterion top-k.
- **OMP-MoE (2609.31631).** Qwen3-30B-A3B at 50%: WikiText-2 accuracy peaks at **64 samples (0.643)**, C4 at 128 (0.630). "Additional samples provide little benefit." https://arxiv.org/html/2609.31631v1
- **Expert-Sparsity (2402.14800).** 64-128 C4 sequences are best; 1 sequence degrades.
- **COLA (NeurIPS 2025, 2510.10618; dense pruning).** Diminishing returns beyond 64-128 samples. Pruning is more length-sensitive than quantization: SparseGPT math −25.5% at short sequences. https://arxiv.org/html/2510.10618v1
- **NIRVANA (2509.14230).** Quality, diversity and quantity did *not* consistently predict post-pruning performance.
- **Synthesis.** Single-criterion expert ranking saturates at tens to hundreds of long samples. Pairwise / interaction criteria (HOPE) need thousands. **Our risk is the F term, not the REAP marginal.**

### 1.2 Sequence length and long context

- **MESA paper (2609.04453, 2026-09).** "Sequence length matters more than sample count": going from 4096 to 8192 tokens improved prune-map agreement more than 10x more samples. 8192 was the stable setting. https://arxiv.org/html/2609.04453
- **SSGR (2511.18864).** Calibration-length ablation averages: 0.5k 60.0 · 1k 60.6 · 2k 60.8 · 4k 60.8 · **8k 62.5** · 16k 62.0. https://arxiv.org/html/2511.18864v1
- **No source isolates long-context (>16k) effects on MoE expert selection.** HOPE used agent trajectories up to 100k tokens without ablating length.
- **Verdict: KEEP 8192.** Add a small slice of real long agent trajectories (16-64k, ~10% of the domain's tool-call tokens) only if the engine's banked-teacher pass handles them cheaply **[EXTRAP]**. Check that 8192 rows are not mostly packed short documents. A packed row gives late tokens no long-range context, which looks like short-sequence calibration.

### 1.3 Self-generated calibration: which model generates?

| Source | Setting | Numbers | Generator |
|---|---|---|---|
| EASY-EP Tab 5 (R1, 50% experts) | AIME24 / LCB / GPQA | Inp+**Out** 79.2/61.1/70.1 · Inp+**gold Ans** 75.3/53.9/68.0 · Inp only 66.0/50.9/70.8 · Out only 77.3/59.3/70.1 · pretrain text 29.3/38.3/66.2 · CC 0/0/28.9 | **target (unpruned) model** |
| EASY-EP Tab 6 (V3-0324) | same | Inp+Out 55.7/48.5/66.9 · Inp+Ans 54.0/43.1/61.6 · **Inp only 51.3/15.0/63.6** | target |
| SSGR (R1-Distill-Qwen-7B, SparseGPT 50%) | 5-bench avg, dense 65.2 | C4 50.9 · human math reasoning 55.9 · self-gen 60.1 · **selected self-gen 62.0** · self-gen *without thinking* 55.7 | dense model |
| SSGR App. C | stronger external model | **Qwen3-14B-generated 58.3 vs self 62.0** (GPQA 28.7 vs 38.8) | external stronger < self |
| SSGR Tab 4 | difficulty | easy 58.3 · medium 59.9 · **hard 61.8** (AIME +6.3, GPQA +8.6 hard vs easy) | dense |
| SSGR Tab 1 | correctness | correct 41.3 vs incorrect 40.6 | dense |
| Self-calibration (Williams et al., NAACL 2025) | SparseGPT/Wanda, GPTQ/AWQ | self-generated often matches or beats real data; effect is larger for pruning than quantization | dense |
| Ji et al. 2410.17711 | Wanda/OWL/DSnoT | self-gen up to +2.68% | dense |
| RAC (2509.12464, ICLR 2026) | R1-Distill-7B 50% | C4 calibration 92.8→74.4 on MATH-500; adding own CoT recovers up to 95% | dense |
| **RESP (2512.02185)** | *iterative structured* pruning | regenerating traces with the **current pruned** model: GSM8K @40% 65.1→83.2 (ρ=0→1) | pruned (but the same lineage, re-generated at every step) |

URLs: https://arxiv.org/html/2504.06792v2 · https://arxiv.org/html/2511.18864v1 · https://aclanthology.org/2025.naacl-long.509 · https://arxiv.org/abs/2410.17711 · https://arxiv.org/abs/2509.12464 · https://arxiv.org/html/2512.02185v1

**Reading for our pipeline.**
- The consensus generator is the **model whose function you want to preserve, i.e. the unpruned teacher**. External stronger-model text was *worse* than self text (SSGR), and gold answers were worse than the model's own (EASY-EP).
- RESP is the only pro-pruned-model result. It applies to *progressive* pruning, where the traces come from the intermediate model about to be pruned further. A192 is a sibling (a different 192 set), not an intermediate of the domain mask, so RESP's rationale does not transfer **[EXTRAP]**.
- **Bias mechanism (A192 traces).** Saliency is computed by the teacher over A192-written text. Content A192 can no longer produce (knowledge or behaviour carried by experts A192 dropped) is under-represented, so the teacher's routing on those rows under-weights exactly those experts. That pulls domain masks toward A192's keep-set **[EXTRAP: plausible, not measured anywhere]**. Concretely, A192 is also known to emit degraded DSML tool-call params (memory: A192 tool-call calibration gap), so the self-trace rows put malformed tool calls into the tool-call share.
- **Cheap ablation ("§2.3") before regenerating (CPU, banked data only).**
  1. Recompute every domain's top candidate **without** the self-trace rows and report per-layer Jaccard against the current keep-set, plus the fraction of swapped experts that belong to A192's dropped set. If the swaps are ≈0 or not A192-biased, keep the traces and move on.
  2. From the banked teacher top-32, compute **teacher top-1 agreement on A192's response tokens**. Low agreement means the text is off-teacher-distribution.
- **If biased.** Regenerate the ~15% slice from the teacher. The unpruned 763B cannot be served interactively on Thor (streaming is a dead end), so the options are the hosted DeepSeek V4.1-Flash API (check the output-use terms and that the version matches 1017) or offline batch generation if it is tolerable. If neither works, **filter A192 traces by verifier** (SSGR recipe: keep correct, non-repetitive, well-formed answers; take the median-length correct one) and drop every A192 tool-call turn that fails the DSML grammar.
- **Claude transcripts / Opus harness text.** These are external-model text, and SSGR found stronger-model text is −3.7 pts vs self. Keep them for the *user/tool/observation* context and the agentic structure. Where possible, the assistant turns that carry saliency mass should be teacher-written **[EXTRAP]**. **Verdict: KEEP, but cap their share of assistant-token mass.**

### 1.4 Thinking traces, answers, tool calls, chat template

- **Thinking traces.** SSGR: self-gen with thinking 60.1 vs without 55.7. REAP *disabled* reasoning for hybrid models (closed `</think>`), and so has no evidence either way for thinking-mode serving. **KEEP thinking + chat**, weighted to the deployment mix. For agentic domains served in thinking mode, make sure thinking tokens are ≥30-50% of assistant tokens **[EXTRAP]**.
- **Answers vs questions.** EASY-EP: Out-only ≈ Inp+Out ≫ Inp-only (V3 LCB 47.9 vs 15.0), so **response tokens carry the selection signal**. MESA: for OLMoE, calibrating in the regime the benchmark scores in restored per-domain routing. **CHANGE:** report saliency mass by token role (system/user/tool-result/assistant-think/assistant-answer/tool-call) and up-weight assistant tokens if documents dominate.
- **Tool calls.** REAP's ≥110B recipe included xlam function-calling + SWE-smith trajectories. HOPE used full SWE-bench-Verified trajectories with tool calls and observations, and got +2.8-6.1% agentic in our earlier work. EASY-EP cross-domain: math-only pruning gives Agent-OS **3.5**, coding-only 16.0, so agent ability collapses when not calibrated. **KEEP ≥10% tool-call tokens, written in the teacher's exact DSML envelope.**
- **Chat template.** REAP applied the default chat template to all SFT data. Evidence for the template itself is practitioner-level (imatrix v6: modest, model-dependent gains). COLA: Q&A with reasoning chains beats Q-only by +8-9.5%. **KEEP the template.** It is cheap and matches deployment.

### 1.5 Diversity vs volume, difficulty

- COLA (activation-space representativeness + diversity selection): +1-3.5 pts over random/self-gen for dense pruning and quantization. Mixed-difficulty data gets within 1.5% of hard-only reasoning gains with far less perplexity damage.
- MoE Pathfinder (2512.18425): k-means over calibration with too few clusters misses diversity.
- **Verdict: ADD (low).** Embedding-cluster dedup inside each sub-area, already roughly covered by the ≥8% sub-area stratification. Bias the self-trace prompts toward ones the teacher finds hard (pass rate ≤0.75 when verifiable).

### 1.6 Domain balance and over-dispersed routing

- **MESA (2609.04453).** On gpt-oss-20B (router entropy 90.8% of log2 E), **lowest-PPL pruning gave the worst GSM8K** (random: PPL 40.95 / GSM8K 78.5; REAP: PPL 145 / GSM8K 89.3). Minimax domain-fair allocation gives GPQA 65.5 vs REAP 47.7 at r=0.25. On peaked-routing Mixtral, MESA *hurts* (63% vs 98% retained). Diagnostic: H̄ > 0.85·log2 E.
- **Generic Expert Coverage (2607.01710).** Aggregated scores bias toward the dominant calibration pattern; per-corpus coverage quotas help most at 25-50% retention. Our protected per-domain slice is this idea.
- **Verdict: ADD the entropy check (verdict #6).** DeepSeek's aux-free bias balancing can flatten *selection* without flattening the sigmoid weights, so compute entropy on the **biased selection distribution**, not only the unbiased weights **[EXTRAP]**. If it is over-dispersed, the protected slice already gives partial MESA behaviour; add a minimax pass over sub-area losses.

---

## 3. Evaluation signals that predict domain task performance

### 3.1 Proxies vs task outcomes

- **"Displacement Is Not Direction" (arXiv 2606.19558, 2026-06-17; 28 GGUF quants of Qwen3.6-35B-A3B, 41 of Devstral-24B).**
  - Full cohort: KLD vs composite score ρ = −0.72 / −0.86.
  - **Near-baseline ("silent zone"): ρ = +0.00 (n=17) / −0.24 (p=0.36).** |ρ| ≤ 0.25 holds for all 14 variants, including PPL ratio, **top-1 agreement**, 8k-context and response-only KLD.
  - In the lossy zone ρ is −0.80 / −0.94. KLD tracks the *volume* of flips (ρ=+0.94) but not their *direction* (fraction where the compressed model wins). Per-prompt "lower-KLD wins" routing accuracy is 42-49%, i.e. chance.
  - Authors' advice: "filter damaged candidates, not rank near-baseline ones."
  - https://arxiv.org/html/2606.19558v1
- **Accuracy is Not All You Need (Dutta et al., NeurIPS 2024, 2407.09141).** Flips up to 13.6% with unchanged accuracy. Flips vs KL Spearman 0.981 on MMLU. High-flip models are worse on MT-Bench. https://arxiv.org/abs/2407.09141
- **REAP.** Merged models look fine on MC/log-likelihood but fall behind on generation. Perplexity and MC "are not necessarily good proxies for generative quality." Logit JSD vs baseline grows with token position, so teacher-forced metrics understate free-running divergence.
- **MESA.** PPL anti-correlates with reasoning accuracy under over-dispersed routing.
- **Ours (GLM-5.3).** Reconstruction and saliency-mass proxies improved while e2e top-1 did not move. This is the same phenomenon one level up: proxy → teacher-agreement → task, each link weak near optimum.
- **Where our masks sit.** A 50% expert prune is far more damaging per byte than quantization, so all 18 candidates are probably in the **lossy zone relative to the teacher**. There, KL separates good from bad, but candidates are close **to each other**. Whether kl32 can rank them depends on the spread between candidates vs the row-bootstrap noise. **CHANGE:** report kl32 with a row-bootstrap CI (cluster by document). Candidates within overlapping CIs are ties, and ties are broken by tasks, not by kl32 decimals.

### 3.2 Statistical power: how many items to rank masks

For paired binary outcomes on the same items (McNemar), the items needed are n ≈ (z_{α/2}+z_β)² · p_disc / Δ² (α=0.05 two-sided, power 0.8, so (1.96+0.84)² = 7.84), where p_disc is the fraction of items on which the two masks disagree:

| Δ (pass-rate gap) | p_disc = 0.10 | p_disc = 0.20 |
|---|---|---|
| 2 pts | 1,960 | 3,920 |
| 3 pts | 871 | 1,742 |
| 5 pts | 314 | 627 |
| 8 pts | 123 | 245 |

- **Consequence.** A single 100-300-item executable suite can only resolve differences of ~5-8 pts between masks. Differences between our close candidates are likely 1-3 pts **[EXTRAP]**, which would need ~1-4k paired items per domain.
- **Recommendations** (Miller, "Adding Error Bars to Evals", 2411.00640, https://arxiv.org/abs/2411.00640; AI2 "Signal and Noise", NeurIPS 2025, 2508.13144, https://arxiv.org/abs/2508.13144):
  1. **Pair everything.** Same items, same prompts, same seqmax/arena (memory: seqmax perturbs greedy output), and greedy decoding. Analyse the per-item difference (McNemar / paired bootstrap), not two independent CIs. Pairing removes item-difficulty variance.
  2. **Cluster SEs** by source repo or task family (Miller: naive SEs can be ~3x too narrow).
  3. **Pool** all of a domain's executable suites into one paired domain score. Drop subtasks with low signal-to-noise (Signal and Noise: filtering noisy subtasks improves decision reliability). Concretely, **drop items both arms pass or both fail in a pilot.** They carry no ranking information, and Δ is driven only by discordant items.
  4. **Prefer suites with pass rates of 30-70% on A192**, where variance and so discrimination are highest. Saturated suites (VerilogEval v2 / RTLLM ~90-96% for frontier models) and floor suites (CVDP agentic for weak models) waste budget for *ranking*, though they still serve as regression gates.
  5. **Sequential testing.** Run the top-3 on a shared 300-item pilot. Eliminate any candidate behind by > 2 SE, then spend the remaining budget on the survivors.
  6. Where generation is cheap, use **k samples at T>0 per item** to shrink within-item variance (Miller), using the same seeds across arms.
- **Volume metric as a power booster.** The flip rate *against the teacher* can be measured on any domain prompt without a verifier, but it needs teacher outputs, so it is API-dependent. It tracks KL (ρ≈0.98), so it does not add information beyond kl32. **Do not substitute it for tasks.**

### 3.3 Free-running divergence (ADD)

- Teacher-forced kl32 scores the mask on teacher context. Generation compounds errors (REAP's JSD-with-position result).
- **Cheap generation-aware proxy:** for each top-3 candidate, generate ~200 domain responses (≤512 tokens each), then run one teacher prefill pass over them. Report teacher NLL per token, the teacher's top-1 agreement with the mask's chosen tokens, and the rate of tokens outside the teacher's top-32 ("off-support"). This is an on-policy reverse-KL estimate, the quantity GKD-style healing optimises **[EXTRAP: no compression paper validates it as a ranking metric]**.
- Expected value: it flags degenerate loops and DSML breakage the replay misses. Use it as a gate, not a ranking.

---

## 4. Executable suites that discriminate masks (late 2026)

Our `docs/domain/sources/<bucket>.md` table C already catalogues these suites with licences (~32+). So this section does not repeat the catalogue. It lists, for **mask ranking**, the suites that best combine size, mid pass rate, determinism and Thor-runnability. The rest stay as regression gates.

| Domain | Rank with (size; why) | Gate only (why) | Licence (from sources/*.md or primary) |
|---|---|---|---|
| gamedev | Multi-SWE-bench Rust + SWE-bench Multilingual Rust + Rust-SWE-bench (pooled, ~500+; pass ~20-30% for strong agents, real repos, https://arxiv.org/abs/2602.22764). Aider polyglot Rust + MultiPL-E rs for volume (pass@1 with k samples). | GameDevBench (Godot, not Bevy) | MIT / Apache; Rust-SWE-bench repo has **no licence**, so private eval only |
| mlsys | ComputeEval (NVIDIA, 232 CUDA tasks, pass@k functional), KernelBench L1-L2 correctness (not speed; speed timing is noisy on Thor), own held-out transcript tasks | KernelBench speedup, SOL-ExecBench (perf is noisy, hardware-dependent) | ComputeEval / KernelBench: verify the licence in the repo; mlsys.md table C is the authority |
| chain | SolEval + SolBench (hundreds of function-completion items with tests, mid pass rate) | EVMbench (117-120 vulns, contamination concerns per ReEVMBench 2603.10795; agentic, slow) | MIT / CC-BY-4.0 |
| quant | QuantCodeEval (572 checkers, so many paired units), Market-Bench backtest-runs + metric accuracy | forward-window live evals (few items, high variance) | see quant.md |
| quanttheory | FinanceReasoning (hard split, numeric exact-match) + own symbolic verifiers | MCQ knowledge sets (log-likelihood MC is a poor proxy per REAP) | CC-BY-4.0 |
| cyberdef | SecCodePLT (5.9k samples, 44 CWE) and CyberSOCEval (~1.2k QA) for volume; CWEval / SecCodeBench-V2 for executable | CTIBench (NC: private only), SEC-bench (200, slow) | mixed; per cyberdef.md |
| rtl | VerilogEval-v2-EXT / ChipVerilog / RTL-BenchLS (non-saturated variants), CVDP non-agentic subsets (783 problems across 13 categories) | VerilogEval v2 / RTLLM (saturated ~90-96% for frontier models, https://www.preprints.org/manuscript/202509.1681/v1) | MIT / CC-BY-4.0 + Apache |
| quantum | Qiskit HumanEval (101 executable, https://arxiv.org/abs/2406.14712; small, so pool with k=5 samples) + own held-out Qiskit/Cirq tasks | — | Apache-2.0 (verify) |
| lifesci | Biomni-Eval1 (433), BixBench (205), MedCalc-Bench Verified (numeric, deterministic) | BioMysteryBench preview (5 items, too few) | Apache / per lifesci.md |
| robotics | Embodied Agent Interface (text, deterministic), RoboEval/CodeBotler, own MJCF/URDF/ROS 2 build-and-launch held-out | sim-heavy suites (slow, non-deterministic physics) | MIT |

Rule of thumb for ranking: **≥300 paired, deterministic, mid-pass-rate items per domain, pooled across suites.** Below that, only 5+ pt gaps are resolvable (§3.2). For quantum and robotics the public pools are small, so the **self-built held-out verifier tasks are the main ranking instrument**, and their size (target ≥300 items) matters more than adding another public suite.

---

## 5. Things checked and not found

- No paper measures whether **pruned-model-generated** calibration biases a *different* mask toward the generator's keep-set. The §2.3 ablation is the only way to know.
- No source isolates >16k-token calibration effects on MoE expert selection.
- No 2025-26 study validates top-1 agreement vs *generative* task scores for **expert pruning** specifically. The silent-zone evidence is from quantization.
- AIMER (2603.18492, EMNLP 2026 Findings) is a *calibration-free* criterion. It is reported to beat C4-calibrated baselines on balance, not domain-calibrated ones, so it is not relevant to domain masks except as a tie-breaker prior.
