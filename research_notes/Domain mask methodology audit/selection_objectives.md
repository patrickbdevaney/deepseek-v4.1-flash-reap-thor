# Selection objectives for domain masks: literature audit (2026-11-02)

Scope: how to score and select experts for domain/task pruning at ~50% retention, how to mix domain vs
general objectives, how to compose several domain masks into one "polymath" mask, which reported
domain-pruned MoEs match their parent, and whether layer-adaptive budgets matter more for domain masks.
Read alongside `00_context.md`. Web research only; nothing was run. **[EXTRAP]** marks our extrapolations
to DeepSeek-V4.1-Flash-1017 (384 experts, 192 kept, uniform per layer). Numbers are as reported by the
authors; I did not re-verify them.

---

## 1. Scoring objectives: what the evidence says

### 1.1 REAP (router-weighted expert output norm): keep, it is still the robust first-order baseline
- Lasby et al., *REAP the Experts*, arXiv 2510.13999 (ICLR 2026), https://arxiv.org/html/2510.13999v2
  - Domain-calibrated, 50%: Qwen3-30B code avg REAP 0.541 vs base 0.558 (EAN 0.530, frequency 0.452,
    HC-SMoE 0.364). GLM-4.5-Air code 0.515 vs 0.580 (frequency 0.308).
  - Large models, 50%, code/agentic calibration: Qwen3-Coder-480B code 0.619 vs 0.636 (frequency **0.010**);
    Kimi-K2 code 0.624 vs 0.631; Kimi-K2 SWE-Bench-Verified **0.576 vs 0.554 base** (pruned beats parent);
    BFCLv3 Qwen3-Coder 0.674 vs 0.690.
  - Calibration domain dominates criterion: Qwen3-30B REAP 50% code avg **0.217 with C4 vs 0.541 with
    code** calibration; Mixtral 0.071 with C4. MC accuracy similar or slightly better with C4.
- Logit renormalization (repo note 2026-03-11, https://github.com/CerebrasResearch/reap): mean non-agentic
  coding drop 1.9% (renorm) vs 2.6%. Our pipeline already has it.
- Cerebras agentic calibration mix (repo, 2026-03-19): 24,576 samples x 16k: evol-codealpaca 4,096,
  Mixture-of-Thoughts 12,288 (code/math/science), xlam function-calling 4,096, SWE-smith trajectories 4,096.
  That is ~33% tool/agentic by samples. Our >=10% tool tokens plus the 0.25 code+agentic weight is a
  similar spirit at a lower tool share.
- Family dependence: Jha, *Half the Experts, All the Code*, arXiv 2607.16721 (2026-07-18),
  https://arxiv.org/html/2607.16721v1. At 50% on Qwen3.6-35B-A3B, REAP holds HE+ 0.896 vs base 0.890
  (MBPP+ 0.728 vs 0.772, a significant -4.5). On Gemma-4-26B-A4B, REAP drops to 0.762 HE+ while
  routing mass holds 0.890. **Criterion ranking does not transfer across families.**
- **Verdict: KEEP** REAP as a candidate. Do not assume it beats routing mass on V4.1. Keep a pure
  routing-mass (gate-sum) candidate in the 18-candidate sweep (cost ~0, the banked routing already has it).

### 1.2 HOPE (pairwise interaction, p^T F p): keep; check estimation stability at 384 experts
- Tseng et al., arXiv 2609.18916 (v1 2026-09-16, v3 09-29), https://arxiv.org/html/2609.18916v3.
  Qwen3.5-122B/35B (256 experts), GLM-4.5-Air. At 40-50%, mean rank 1.58 vs REAP 2.42; agentic +2.8%
  mean, up to +6.1%; LiveCodeBench +19.6% over next best. QP takes 1-2 s per layer; calibration costs
  +6-7% over REAP.
- Data need: **~10k prompts for 99% prune-set agreement (vs ~8k for REAP)** on Qwen3.5-122B at 50%.
  Masks from two different calibration sets (Evol-CodeAlpaca vs SWE trajectories) have Jaccard only
  ~0.60 (HOPE) / 0.61 (REAP).
- Uniform per-layer budget in the main method; the cross-layer variant is preliminary and flagged unstable.
- SHAPE, arXiv 2606.09886 (2026-06-03), https://arxiv.org/html/2606.09886v1: a related coalition (Shapley
  over observed top-k sets) score with 25 examples per task. On Qwen3-30B at 40%: avg 81.31 vs unpruned
  82.92; EASY-EP 79.05, "RAEP" 74.22, frequency 57.33. GPQA-D 67.68 vs 58.59 unpruned. This is
  independent support that cooperative/interaction scores beat first-order ones at higher prune rates.
- **[EXTRAP]** We have 384x384 = 73.7k pairs per layer and 409.6k tokens per domain. Many off-diagonal
  F entries will be estimated from a handful of co-activations, and the HOPE paper needed ~10k prompts
  at 256 experts. Thin sub-areas will give noisy F.
- **Verdict: KEEP + ADD a stability check.** (a) Split each domain's rows in half, solve HOPE on each
  half, and report per-layer Jaccard. If it is below ~0.8, (b) shrink the domain F toward the pooled
  all-domain F (F_dom' = lambda*F_dom + (1-lambda)*F_pool, keeping the diagonal domain-specific).
  Cost: one extra QP solve per layer per half, minutes. Expected gain: avoids noise-driven masks in thin
  domains. Size unknown; this is defensive.

### 1.3 EASY-EP (gate x output norm x token-contribution, with model-own outputs): add the token weight
- Dong et al., arXiv 2504.06792 (NeurIPS 2025), https://arxiv.org/html/2504.06792v2. Score =
  sum_t g_it * ||e_it|| * (1 - cos(h_t, h_t~)), where h_t~ is the hidden state after the routed experts.
  It is REAP-like with a per-token weight for how much the MoE layer changed the token.
  - **DeepSeek-R1, 128/256 kept, per-domain masks: avg 66.55 vs full 67.20.** Gating-score baseline 56.49,
    frequency 31.59, M-SMoE 22.10. Per-domain: AIME24 79.17, LiveCode 61.11, GPQA 70.12, USMLE 91.67,
    FinIQ 78.80.
  - DeepSeek-V3-0324: EASY-EP 54.12 vs full 54.08. **Mixed-domain mask (normalized per-domain scores
    summed) 54.92, above both the full model and the single-domain masks.**
  - Calibration content (R1): input + **model's own output** best (AIME 79.17 / LCB 61.11). Input + gold
    answer 75.33/53.89, input only 66.00/50.90, same-domain pretraining text 29.33/38.32, CommonCrawl 0/0.
  - 5 demonstrations find >90% of critical experts; 25 find ~99%.
  - **Layer-wise dynamic ratios hurt: R1 LiveCodeBench 61.11 to 44.31.**
- Independent replication: on four models in the biomedical study (2607.01444, below), EASY-EP was the
  best data-driven method in several comparisons, reaching 106.8% of parent on classification
  (Qwen3.6-35B, 50%).
- **Verdict: ADD** the token-contribution weight s_t = 1 - cos(h_in, h_out of the routed block) as a
  multiplier on the REAP (and HOPE diagonal) accumulators. It adds one cosine per token per layer in the
  saliency pass, negligible if the pass has not run yet. If the pass is already banked without it, this
  needs a re-pass; then weigh it against the window. Expected gain: modest at 50%, not quantified against
  REAP directly (EASY-EP never benchmarked REAP). Add it as an extra candidate, not a replacement.
- **CHANGE (self-traces):** EASY-EP's best setting uses the *full* model's own outputs. Ours come from the
  already-pruned A192. **[EXTRAP]** A192 text is off-policy for the 384-expert teacher on hard domain
  prompts, and it has A192's known defects (e.g. degraded DSML tool params, see the A192 tool-call memory).
  Where teacher generation is affordable, use teacher greedy outputs. If not, filter A192 traces to verified
  or parse-valid ones so the masks do not learn to keep A192's failure modes. Jha (2607.16721) reports an
  on-policy (base-model outputs) re-profile raised 25%-keep HE+ 0.787 to 0.817.

### 1.4 Routing frequency / gate mass / "selection principle"
- Liu et al., *How to Score Experts for One-Shot MoE Expert Pruning*, arXiv 2606.15716 (v2 2026-10-30,
  EMNLP 2026 Findings), https://arxiv.org/html/2606.15716v2. They factor criteria into frequency x gate x
  activation. **Task-agnostic: prefer gate-free, routed-token-averaged activation norms (MAN, MSAN).**
  On Qwen3 at 25% C4, MAN avg 0.707 vs REAP 0.619 vs frequency 0.411. **Task-specific: keep frequency
  and gate information** (their RCN/RCE variants). On Qwen3 at 50% (code/math calibration) RCN and RCE
  tie for best rank (2.12), against REAP 4.50, MAN 5.38 and frequency 7.88. Margins are small; four models.
- Pure frequency collapses at 50% in nearly every paper (EASY-EP R1 31.59; REAP 480B code 0.010;
  OptEP Qwen3 LCB 0.00). It needs the gate and norm terms.
- **Verdict: KEEP** the REAP/HOPE family for the domain term. **ADD** an MSAN-style (gate-free mean squared
  activation norm) score for the *general* component only, since that is where the paper finds
  gate-free criteria win. Cost ~0 if the norms are banked. Expected gain: small, and unverified on
  DeepSeek-class models.

### 1.5 Reconstruction / subset-selection objectives (OptEP, OMP-MoE, PEEP/DCEP, Mosaic)
- OptEP, arXiv 2610.27123 (2026-10-19), https://arxiv.org/html/2610.27123: layerwise relaxed subset
  selection minimizing output reconstruction on domain traces, inverse-frequency token weights, uniform
  per layer. Selection only, without weight update: Qwen3-235B MATH-500 at 32/128 kept, 91.87 vs REAP
  84.07 (parent 97.60); LCB at 48/128, 51.99 vs REAP 41.17 (parent 66.67). Mildest coding setting
  (Qwen3-30B, 96/128): 61.44 vs parent 60.57. The paper only tested math and coding.
  The EWU weight update adds more, but it **changes expert weights, so it breaks our bit-exact mask
  contract.**
- PEEP/DCEP, arXiv 2610.41236 (2026-10-30): Qwen3-30B at 50%, math avg DCEP 60.9 vs REAP 57.3; general
  56.6 vs 55.9.
- OMP-MoE, arXiv 2609.31631 (2026-09-09): greedy OMP on expert outputs. Qwen3-30B at 50%: 0.597 vs parent
  0.640 (NAEE 0.515, MoNE 0.547; no REAP row).
- Our own GLM-5.3 result: reconstruction proxies improved but e2e top-1 did not. The gains above are
  largest at aggressive ratios (25-37.5% kept); at 50% they shrink to a few points.
- **Verdict: DEFER (not in the 10-day window).** Possibly ADD an OptEP-style selection-only candidate
  later as a challenger to HOPE. **[EXTRAP]** On a 763B model the layerwise optimisation needs banked layer
  inputs per token (we bank logits and routing, not hidden states). The cost is a new pass and storage.
  Our prior null result argues for requiring an e2e win before adopting it.

### 1.6 Gradient / Fisher / causal estimates
- Fisher-MoE ("Less is MoE", arXiv 2606.05538, EMNLP 2026) ranks FFN *intermediate dimensions*, not
  experts, so it does not fit our expert-mask contract. COMPEL (ACL Findings 2026) and HEAPr (ICLR 2026)
  use Fisher or second-order scores and need backward passes. Neither tests >300B models or domain masks.
- Causal random-mask estimation (Jha 2607.16721): 2,000 antithetic half-mask pairs gave **split-half
  r = 0.05**, chance-level top-64 overlap and a degenerate checkpoint.
- **Verdict: DO NOT ADD.** Backward passes on the 763B teacher are out of budget, and the one causal test
  failed.

### 1.7 Contrastive / "domain-specificity" scores: avoid
- Jha 2607.16721: domain-contrastive scoring (target-domain / general-domain flow ratio) **collapsed
  Qwen HE+ to ~0.20 at 50% vs REAP 0.896**, and Gemma to 0.640 vs routing mass 0.890.
- **[EXTRAP]** The same failure applies to any score that *penalises* experts for general use. Make sure no
  candidate in our 18 uses domain/general ratios or subtracts the general score. Mixing must be additive.

### 1.8 Super experts: make protection hard, not a score
- Su et al., arXiv 2507.23279 (ICLR 2026), https://arxiv.org/html/2507.23279v3. Criterion: max down_proj
  output magnitude > P99.5 of all experts and > 0.1 x model max, inside massive-activation layers.
  **DeepSeek-R1 has 10 of 15,677 (layers 8, 12, 13, 14, 22, 33, 35, including shared experts).**
  Pruning only those took R1 avg 75.64 to **1.81** (MATH-500 97.6 to 4.0). The set is data-agnostic
  (C4/GSM8K/HumanEval/legal/medical give the same SEs) and survives post-training. Frequency criteria
  likely rank them low, because they fire on sink tokens.
- REAP's repo exposes SINGLETON_SUPER_EXPERTS / OUTLIER flags; the REAP paper says it "often preserves"
  them.
- **Verdict: CHANGE** "super-expert max" from a banked score into a **hard must-keep set** shared by every
  mask (domain and polymath). Take the SE set once from the teacher with the paper's thresholds; expect
  roughly 0-3 per layer and few layers. Cost ~0. Expected gain: insurance against a catastrophic
  (near-zero) mask. Verify every candidate mask keeps all SEs.

---

## 2. Mixing domain vs general objectives

Evidence:
- **PreMoE**, Pei et al., arXiv 2505.17639 v4 (COLM 2026), https://arxiv.org/html/2505.17639v4,
  DeepSeek-R1, 50% (128/256):
  - Specialist mask avg **76.52 vs full 75.51 (+1.01)**; generalist (equal-weight average of per-domain
    utilities, Eq. 11) **76.02 (+0.51)**.
  - By sparsity (MATH-500/GPQA/LCB avg), specialist vs generalist: 50% 78.73 vs 77.69; 62.5% 73.89 vs
    71.07; 75% 62.83 vs 49.46. **The specialist advantage is ~1 point at 50% and grows sharply past 60%.**
  - **Over-specialisation cost, MMLU-Pro at 50%:** full 82.3; math specialist 62.8; code specialist 56.7;
    science specialist 73.2; base generalist 71.4; **generalist with more calibration domains 77.6**.
    Science specialist on LCB: 8.46 vs 69.12.
- Biomedical study, arXiv 2607.01444 (2026-07-01), https://arxiv.org/html/2607.01444v1. Four models
  (gpt-oss-20B, Qwen3-30B, Nemotron-3-Nano, Qwen3.6-35B); 128 MedINST samples.
  - In-domain at 50% is near parent for data-driven methods; EASY-EP reaches 106.8% on classification.
  - **General domain degrades steadily with no plateau:** gpt-oss loses 32.4% general utility at only
    12.5% pruning; general hallucination 1.3% to 11.1% at 37.5%.
  - **Dual-domain calibration (128 biomed + 128 general instruct): roughly equal to biomed-only at 50%.**
    At 75% it lifts general utility (0.387 to 0.597) but costs MedMCQA and doubles Multi-XScience
    hallucination.
  - ROUGE/BERTScore stay flat while omissions and hallucinations rise ("summary collapse").
- Jha 2607.16721: calibration was 70/30 coding/general. At 50% Qwen, code HE+ was at parity but general
  chat perplexity rose 5.20 to 12.00 (2.3x). **Guarded selection** (protect top general-traffic experts,
  then fill by saliency) raised 25%-keep HE+ from 0.787 to 0.829.
- Mosaic Pruning, AAAI 2026 (https://hyper.ai/en/papers/aaai__2026__39341). Keep a general core chosen by
  reconstruction, then pick specialists from clustered experts. Reports +7.24% general and +8.92%
  specialized vs enumeration (Mixtral, Qwen1.5-MoE). These are small models.
- *Finding Fantastic Experts*, arXiv 2504.05586: **expert dropping mainly breaks instruction following**;
  knowledge and reasoning largely survive. k-shot prompting or SFT restores much of it.
- Dataset-size saturation: EASY-EP needs 5-25 demos; "Robust calibration dataset", arXiv 2610.15578
  (gpt-oss-20B) finds no gain past small sets and that a diverse set matches domain-matched data on
  general evals.

Verdicts for our {domain 0.45, code+agentic 0.25, general 0.15, other 0.15} + protect_frac:
- **KEEP the additive mix and the protected general slice.** At 50% retention the literature puts the
  in-domain cost of generality at ~0.5-1 point (PreMoE 76.52 vs 76.02; biomed dual-domain ≈ domain-only).
  The general-capability cost of pure specialisation is 9-26 points of MMLU-Pro. **[EXTRAP]** At our ratio
  a 0.45 domain weight is on the safe side. The sweep {0.35, 0.45, 0.6} is reasonable. Going above ~0.6
  buys little in-domain and risks the IFEval/tool gates, so do not extend the sweep upward.
- **CHANGE (if not already done): normalise each source's per-layer score vector before weighting.** Each
  source (domain, code+agentic, general, other) should sum to 1 per layer, as in EASY-EP Eq. 4 (normalised
  sum) and PreMoE Eq. 11 (per-domain averaged utilities). Otherwise the weights act on token counts and
  norm scales, not intent. This matches our GLM finding that criterion differences were corpus imbalance.
  Cost ~0.
- **KEEP protect_frac**, but define the protected slice as a *coverage* rule, not a score bonus (see §3,
  TB-Coverage). Values 0.02-0.06 of 192 = 4-12 experts per layer. TB-Coverage protected B=20 of K=30
  kept (Qwen1.5-MoE, 60 experts at 50%) and B=24 of K=32 (DeepSeek-MoE-16B), i.e. 2/3 to 3/4 of the
  kept set. That was for two generic corpora only, with no ablation of B.
  **[EXTRAP]** Our 0.06 upper end is small by comparison. If general gates fail, raise it toward
  0.10-0.15 before raising the general weight.
- **ADD to the gates for lifesci, quanttheory and cyberdef: a hallucination/omission check.** Use
  fact-recall or abstention items with known answers, not ROUGE-style metrics (2607.01444). Cost: a small
  eval set.
- Tool-call evidence: REAP keeps BFCLv3 within ~1.6 pts at 50% with tool/agentic calibration, and Kimi-K2
  SWE-bench improves. Our >=10% tool tokens is lower than Cerebras' ~33% of samples. **[EXTRAP]** Given
  the A192 DSML-param degradation, keep tool share >=10% *of saliency mass after normalisation* (i.e.
  within the 0.25 code+agentic component), and gate on executed tool-call validity, not parse alone.

---

## 3. Composing domain masks into a polymath mask

Evidence for composition methods (none tests 10 domains on a ~1T model):
1. **Weighted sum of normalised per-domain scores, then top-M** (EASY-EP Eq. 4; PreMoE Eq. 11):
   - EASY-EP V3 mixed 54.92 > full 54.08; R1 mixed 61.47 vs full 67.20 (91%), vs single-domain 66.55.
     On R1 the mixed mask costs ~5 points vs per-domain masks.
   - PreMoE R1 generalist 76.02 vs specialist 76.52 vs full 75.51. Adding calibration domains to the
     generalist raised MMLU-Pro 71.4 to 77.6.
2. **Coverage / round-robin protection** (TB-Coverage, arXiv 2607.01710, 2026-07-02,
   https://arxiv.org/html/2607.01710). Profile each corpus separately and protect B experts per layer by
   alternating between corpus rankings. Then fill the rest by average score; protected experts never drop.
   At 50%: Qwen1.5-MoE avg 0.598 vs REAP 0.552; DeepSeek-MoE-16B 0.606 vs REAP 0.542. **There is no
   ablation against a plain summed score**, so how much the coverage rule itself contributes is unknown.
3. **General core + per-cluster specialists** (Mosaic, AAAI 2026): beats enumeration; small models only.
4. **Per-request mask switching** instead of one static mask (DEP, arXiv 2610.02951; PreMoE's
   profile-library idea). DEP reports gains over static masks, largest at low keep counts; abstract only.
   **[EXTRAP]** Our Thor server already holds a 384-expert K-quant pool plus a keep-set, so a router that
   picks a domain mask per request (in essence PreMoE TAER) may beat any static polymath mask. It needs the
   full pool resident, which defeats the memory point on Thor unless the pool is on NVMe. Out of scope for
   the window; note it as a future direction.

Verdict for the polymath mask:
- **ADD a two-stage composition** (expected best; cost: one QP per layer):
  (a) Hard-keep the super experts.
  (b) Round-robin coverage protection across the 10 domain score vectors plus general and agentic: each
      source's top-b experts per layer, with b ≈ 4-6 so ~50-70 of 192 are protected.
  (c) Fill the rest by HOPE on F_poly = sum_d w_d * F_d_normalised (equal domain weights, plus the
      general/agentic weights carried over), with the protected set fixed as a constraint.
- Compare against plain normalised-sum HOPE as the control, because TB-Coverage has no such ablation.
- **[EXTRAP]** Expected polymath cost vs per-domain masks: ~1 pt avg at 50% (PreMoE), up to ~5 (EASY-EP R1).
  With 10 diverse domains the cost will be at the upper end. Report per-domain deltas vs both the domain
  mask and A192.
- Compute the per-layer **union size of the 10 domain masks' top-192** first. If the union is far above
  192 in many layers, the polymath mask is necessarily lossy there. This tells us which domains conflict
  and predicts where the polymath will lose. Cost: trivial.

---

## 4. Domain-pruned MoEs that match or beat the parent (recipes)

| Model | Ratio kept | Recipe | Domain result vs parent | Source |
|---|---|---|---|---|
| DeepSeek-R1 | 128/256 | PreMoE PEU, per-domain specialist | avg 76.52 vs 75.51 (MATH-500 97.6, LCB 66.36) | 2505.17639 |
| DeepSeek-V3-0324 | 128/256 | EASY-EP, mixed-domain normalised sum, own-output calibration | 54.92 vs 54.08 | 2504.06792 |
| DeepSeek-R1 | 128/256 | EASY-EP per domain | 66.55 vs 67.20 (USMLE 91.67) | 2504.06792 |
| Kimi-K2 | 50% | REAP, code+tool+SWE calibration | SWE-bench-V 0.576 vs 0.554; code 0.624 vs 0.631 | 2510.13999 |
| Qwen3-Coder-480B | 50% | REAP, same | code 0.619 vs 0.636; BFCL 0.674 vs 0.690 | 2510.13999 |
| Qwen3-Coder-30B (REAP-25B) | 80% | REAP, code calibration | HumanEval 94.5 vs 92.1; MBPP 87.3 vs 87.6 | hf.co/cerebras/Qwen3-Coder-REAP-25B-A3B |
| Qwen3.6-35B-A3B | 50% | REAP, 70/30 code/general, 3.15M tok | HE+ 0.896 vs 0.890; MBPP+ -4.5 (significant) | 2607.16721 |
| Qwen3.6-35B-A3B | 50% | EASY-EP, 128 biomed samples | ~100% gen., 106.8% classification | 2607.01444 |
| Qwen3-30B-A3B | 80% / 60% | SHAPE, 25 ex/task | 82.43 / 81.31 vs 82.92 | 2606.09886 |

Common recipe features: in-domain prompts with model-generated responses, small sets (25 to ~1k samples),
gate x norm (or interaction) score, uniform per layer, no healing. All parity claims hold at <=50% pruning.
Beyond 50% every method loses real points. General capability is never preserved by a specialist mask.

Cerebras checkpoints (GLM-4.6-REAP-218B, MiniMax-M2-REAP, DeepSeek-V3.2-REAP, etc.) are code/tool/agentic
calibrated. Their cards mostly say evaluations "TBD", or report only coding. **No Cerebras checkpoint
publishes a per-domain table across non-code domains.** The DeepSeek-V3.2-REAP-345B numbers circulate only
via an aggregator (LCB 64.64), unverified.

---

## 5. Layer-adaptive vs uniform for domain masks

- EvoESAP, arXiv 2603.06003 (2026-03-06), https://arxiv.org/html/2603.06003: evolutionary non-uniform
  allocation. **It gives large gains for weak criteria** (ERNIE frequency 50%: MATH-500 +19.6; Qwen3
  frequency: code +6.6). **It does almost nothing for REAP** (Qwen3 50%: code 0.585 to 0.595, WildBench
  0.299 to 0.267, math 0.835 to 0.830). Search takes ~5-7 GPU-h on 30B models.
- EASY-EP: layer-wise ratios **hurt** (R1 LCB 61.11 to 44.31); the authors recommend a fixed ratio.
- PreMoE: global ranking at 62.5% on R1 gave 74.95 vs local 73.89 (+1.06). The allocation kept 51-73 of
  256 in early layers and up to 128 late.
- SHAPE: a per-layer coverage rule beat both global and layer-wise uniform in its ablation (20-40% pruned).
- HOPE: the cross-layer variant is flagged unstable.
- **[EXTRAP]** There is no direct evidence that layer-adaptivity matters *more* for domain masks. The
  PreMoE allocation suggests domain-relevant capacity concentrates in later layers. Gains with a
  REAP/HOPE-class criterion at 50% are 0-1 points and sometimes negative. Our earlier "~5% better" was a
  general-calibration proxy and should not be assumed for domain masks.
- **Verdict: KEEP uniform 192.** The server constraint costs little at 50% with a good criterion.
  Revisit only if a mask fails gates and the per-layer union analysis shows a few late layers where the
  domain needs >192.

---

## 6. Healing (stage F) cross-check
- Router-only KD, arXiv 2603.02217 (2026-02-10): only the router is trained (0.04% of params) against the
  teacher's next-token distribution. About 2 h on Qwen3-30B (A100s). Gains are consistent for fine-grained
  MoEs (Qwen3 at 62.5% kept), marginal for Mixtral, and none for collapsed models.
- Jha 2607.16721: LoRA r64 on non-expert projections + full routers, experts frozen, self-distilled from
  base-model answers (<3 h). HE+ 0.787 to 0.841 and general ppl 30.9 to 9.4 at 25% keep. That is about
  half the loss recovered.
- **Verdict: KEEP stage F as designed.** It matches the evidence: routers + LoRA, experts frozen, KD from
  the teacher. **[EXTRAP]** A router-only KD pass is the cheapest first heal per mask, and with 384-wide
  router rows it is tiny. If any mask misses the general gate narrowly, try it before widening
  protect_frac.

---

## 7. Evaluation hygiene from the literature
- Perplexity can rank a broken pruned model above an intact one (2607.16721). Our kl32/top-1 replay is
  better, but final ranking must stay on executable domain evals, as planned. KEEP.
- Reliability metrics diverge from utility metrics (2607.01444). ADD hallucination/omission items for
  knowledge-heavy domains.
- Prune-set Jaccard across calibration sets is only ~0.6 (HOPE paper). ADD the split-half stability check
  (§1.2). Report mask overlap between the 3 finalist candidates so the executable eval is not choosing
  among near-identical masks.

---

## Summary table of verdicts
| Item | Verdict | Cost | Expected effect |
|---|---|---|---|
| REAP + HOPE as main criteria | KEEP | – | best evidence at 50% |
| Routing-mass candidate | ADD to sweep | ~0 | guards family-dependence (Gemma case) |
| EASY-EP token-contribution weight | ADD candidate | ~0 if pass not yet run | modest; best DeepSeek domain results use it |
| Self-traces from A192 → teacher / verified-only | CHANGE | generation time | on-policy +3 pts HE+ at 25% (Jha); avoids learning A192 defects |
| Super experts as hard keep | CHANGE | ~0 | prevents catastrophic masks (R1 75.6 to 1.8) |
| Contrastive/ratio scores | AVOID / audit | ~0 | they collapse (HE+ ~0.20) |
| Per-source score normalisation | CHANGE if absent | ~0 | removes corpus-size bias |
| Domain weight sweep {0.35, 0.45, 0.6} | KEEP; do not go higher | – | in-domain cost of generality ≈ 0.5-1 pt at 50% |
| Protected slice as coverage rule; allow up to 0.10-0.15 | CHANGE | ~0 | TB-Coverage +4.6-6.4 pts on generic evals |
| HOPE F split-half stability + pooled shrinkage | ADD | minutes | defensive for thin domains |
| Polymath = SE keep + round-robin coverage + HOPE fill | ADD (vs normalised-sum control) | one QP/layer | ~1-5 pt polymath cost vs domain masks |
| OptEP/reconstruction selection | DEFER | new hidden-state pass | big only at <40% kept; our GLM null |
| Fisher/gradient/causal | DO NOT ADD | backward on 763B | causal estimate failed (r=0.05) |
| Layer-adaptive | KEEP uniform | – | 0-1 pt with REAP/HOPE; EASY-EP saw harm |
| Router-only KD first heal | ADD to stage F options | ~hours | consistent recovery on fine-grained MoE |
| Hallucination/omission eval items | ADD | small set | catches failures utility metrics miss |
