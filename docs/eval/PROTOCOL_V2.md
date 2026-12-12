# U312 evaluation protocol v2: local only, published-reference comparison

Drafted 2026-12-06, before any v2 data. It covers **U312** (DeepSeek-V4.1-Flash-1017, 312/384 routed experts, ~1.77
bpw experts, NVFP4 dense overlay, vision tower, native MTP drafter, FP4 KV) on **one Jetson AGX Thor**, with one stream
and no batching. It replaces `docs/EVAL_PROTOCOL.md` §2 (the frontier panel) for as long as the API base arm is
deferred. Everything else in that file still applies: register before data, pin generation, assert identity, publish
per-item scores. Estimates are marked *(est.)*. Everything else is either a rule or a cited number.

## 0. What this protocol can and cannot claim

- **The claim it supports.** For each suite: "U312's score is consistent with / below / above the base model's
  published score, within a stated CI". Across suites: a **pooled retention ratio** (score ÷ reference).
- **No base arm, so no paired build-vs-base delta.** At these item counts, one suite on its own detects only gross
  regressions of about **6–12 points** (§4). The pooled retention detects about **5 points**.
- **The base for 1017 publishes almost no classic benchmarks.** The 1017 card reports HLE, agentic and visual-agent
  suites. Classic numbers come from the V4.1-Flash 0909 card, the V4-Flash cards, Artificial Analysis (AA), and one
  third-party measurement of the 1017 base model (§2). Each reference is labelled with its settings, and any
  mismatch is flagged.

## 1. Suite table (Tier 1 = registered core)

**Throughput assumptions.**
- Decode: **27 tok/s blended**, i.e. 97.2k tok/h. Measured: 24.9 AR and 29.0 speculative at 8k; 23.4 and 28.0 at
  200k. At 100k+ context, plan **25 tok/s**.
- Prefill: **330 tok/s** at ≤8k (measured 324–360). At 100k–1M, assume **300 tok/s** *(est., unmeasured above 200k;
  pilot gate G3)*.
- Speculation stays on. With rejection sampling it is **distribution-exact**, not token-identical, under T = 1.0.

**Generation settings.**
- **T-mode** (thinking): `thinking_mode=thinking`, `reasoning_effort=75`, `temperature=1.0`, `top_p=0.95`, no
  top_k, min_p or penalties.
  - `top_p 0.95` is the V4.1 card's instruct-eval setting. `75` is the server's "high" (`encoding_dsv41.h`
    `effort_budget`). The published runs used `100`; see §2 for why we run 75.
- **C-mode** (chat): `thinking_mode=chat`, greedy.
- Every item gets a fixed seed = crc32(`suite/item_id/sample`). The subset seed is **20261206**. Only the final
  `content` is scored, never `reasoning_content`.

**Caps.** `C_op` is the stage boundary and `C_max` the ceiling (§3). `C_op` is set by the pilot. The values shown are
starting values.

| # | Suite (HF id) | n (subset method) | Mode | Scorer | C_max | est tok/item | Mtok | Thor h (decode + prefill) |
|---|---|---|---|---|---|---:|---:|---:|
| 1 | GPQA Diamond (`Idavidrein/gpqa`, `gpqa_diamond`) | **198** (all), seeded choice shuffle | T | regex `Answer: X`, AA parser order | 64k | 6.0k | 1.19 | 12.2 + 0.05 |
| 2 | MMLU-Pro (`TIGER-Lab/MMLU-Pro`, test) | **168** = 12 × 14 categories, stratified random | T | regex, 10 options | 64k | 2.5k | 0.42 | 4.3 + 0.05 |
| 3 | AIME 2025 (`MathArena/aime_2025`) | **30 × 2 samples** | T | `\boxed{}` integer + math-verify | 96k | 10k | 0.60 | 6.2 + 0 |
| 4 | LiveCodeBench (`livecodebench/code_generation_lite`, release_v6, window 2025-02-01..2025-05-01) | **60**, seeded random within window | T | official LCB execution (CPU sandbox, off-Thor) | 96k | 9k | 0.54 | 5.6 + 0.05 |
| 5 | IFBench (`allenai/IFBench_test`) | **294** (AA's single-turn set) | T | official IFBench verifier, prompt-level **loose** (AA) and strict | 32k | 1.2k | 0.35 | 3.6 + 0.05 |
| 6 | BFCL v4 (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`) | **150** = simple 40 + multiple 40 + parallel 30 + live 40, seeded | T, native tools | BFCL AST checker (FC mode) | 32k | 0.8k | 0.12 | 1.2 + 0.3 |
| 7 | Global-MMLU-Lite (`CohereLabs/Global-MMLU-Lite`) | **700** = the same 100 items (50 CS + 50 CA) × {en, zh, es, ar, hi, ja, sw} | C | regex; plus reply-language ID (fastText lid.176) | 8k | 0.3k | 0.21 | 2.2 + 0.1 |
| 8 | MMMU-Pro, standard 10-option (`MMMU/MMMU_Pro`) | **100**, stratified by subject | T + image | regex, 10 options | 64k | 4.0k | 0.40 | 4.1 + 0.25 |
| 9 | DocVQA val (`lmms-lab/DocVQA`) + ChartQA test (`HuggingFaceM4/ChartQA`) | **150 + 150**, seeded | C + image | ANLS; relaxed accuracy (5%) | 2k | 40 | 0.01 | 0.1 + 0.8 |
| 10 | AA-LCR v1.1 (`ArtificialAnalysis/AA-LCR`) | **100** (all), ordered by document set for prefix cache | T, ~100k ctx | local LLM equality judge (§5) | 64k | 3.0k | 0.30 | 3.3 + 2.8 |
| 11 | OpenAI-MRCR, 8-needle (`openai/mrcr`) | **17** = (64k,128k] 8 + (256k,512k] 6 + (512k,1M] 3 | T, long ctx | official SequenceMatcher grader | 32k | 3.0k | 0.05 | 0.6 + 5.2 |
| 12 | KernelBench L1 (`ScalingIntelligence/KernelBench`), **continuation** | **84** = the S10 L2 U312 items truncated at 4,096 | C, greedy, replay S10 argv and seqmax 65536 | KernelBench correctness + fast_1, scored on a 3090 worker | 32k | +5.0k | 0.42 | 4.3 + 0.35 |
| | Staged-continuation re-prefill overhead | ~10% of T items *(est.)* | | | | | | 0 + 0.5 |
| | **Total Tier 1** | **2,231 generations** | | | | | **4.61** | **47.7 + 10.6 ≈ 58.3 h** |

**Token arithmetic.** 4.61M output tokens ÷ ~97k tok/h ≈ 47.7 h of decode. Prefill: AA-LCR's 30 document sets total
2.98M tokens, about 2.8 h if each set is prefilled once and then prefix-cached. MRCR is 0.8M + 2.4M + 2.4M = 5.6M
tokens at 300 tok/s, about 5.2 h. Images and tool schemas add about 1.5 h. Total: **≈ 58 h**, against a hard stop of
**60 h**.

The per-item token figures are **estimates**. The pilot (§3.1) replaces them before the main run.

**Budget rule (registered).**
- Each suite gets a token budget B_s = its Mtok column. After the pilot, n_s = min(n_planned, ⌊B_s / μ̂_s⌋), where
  μ̂_s is the pilot's mean tokens per item, extensions included.
- **Floors:** GPQA 150, MMLU-Pro 140, AIME 30 × 1, LCB 50, IFBench 200, MMMU-Pro 80, AA-LCR 60.
- If the floors do not fit in 60 h, suites are dropped in reverse priority: 9, 7, 6, 11, 4, 3, 8, 2, 10, 5, 12, 1.
  GPQA goes last.
- Unspent budget funds Tier 2 in this order:
  1. HLE text-only (`cais/hle`), 60 items, about 6.2 h, local judge.
  2. τ²-bench telecom, 20 tasks, about 3.6 h, local user simulator.
  3. HMMT Feb 2026 (`MathArena/hmmt_feb_2026`), 30 items, about 3.7 h.
  4. KernelBench L1 in T-mode, 50 seeded items, about 5.1 h.

**Server launches.** Each launch is recorded in every result header, and each is asserted three times per
`ops/eval/README.md`.
- **A:** seqmax 65536, for #12 only. This keeps the S10 splice exact: memory note *seqmax perturbs greedy*.
- **B:** seqmax 131072, for #1–9.
- **C:** the largest seqmax that allocates, target 1,048,576, for #10–11.

All jobs run detached (setsid or systemd). Nothing else runs on the GPU beside the server. Code and kernel execution
happens off-Thor.

## 2. Published reference numbers (what U312 is compared against)

**Rule.** The primary reference is the closest available measurement of the base model's own checkpoint. If 1017 has
none, the V4.1-Flash 0909 number is a **proxy**. 1017 is a "minor update", but on the card it moved HLE from
36.8 to 42.6 and Terminal-Bench 4.0 from 31.2 to 42.3, so 0909 is roughly a lower bound. **⚠** marks a settings
mismatch.

| Suite | Base-model reference (primary) | Other base-family | Peers | Settings / flags |
|---|---|---|---|---|
| GPQA-D | **90.4** (1017 base, effort 75, 12k thinking cap, 198 × 1) [B] | 90.9 (V4.1-0909, effort 100) [C2]; V4-Flash 87.4 High / 88.1 Max [C3]; V4-Flash-0731 90.8 [Q][AA2] | Qwen3.8-Flash-Next 91.7 [Q]; GLM-5.3 88.1, K3 92.9 [C2] | [B] is the closest match to our settings (we use effort 75 and a *larger* cap) |
| MMLU-Pro | **86.4** (V4-Flash High) / 86.2 (Max) [C3] | V4.1-Flash-Base 74.1 (5-shot base, ⚠ not comparable) [C2] | none found for 2026 peers | ⚠ predecessor model, not 1017 |
| AIME 2025 | **91.7** (1017 base, effort 75, 12k cap, 30 × 4) [B] | V4-Flash HMMT-Feb-26 91.9 High / 94.8 Max [C3] (Tier 2) | none verified (the Qwen AIME26 figure is from a community card only) | [B]: 4 samples, ours 2 |
| LiveCodeBench | **88.4** (V4-Flash High) / 91.6 (Max) [C3] | V4-Flash-0731 90.6 (v6) [Q] | Qwen3.8-Flash-Next 91.9 (v6) [Q] | ⚠ [C3] does not state its window. We use the v6 window to match [Q]. Read the V4 tech report and pin the window if it differs |
| IFBench | none for 1017 | V4-Flash-0731 79.2 [Q] | Qwen3.8-Flash-Next 81.3 [Q]; REAP256 cut of 1017 = 77.0 (n 300, effort 75) [B] | ⚠ loose vs strict not stated in [Q]. AA uses loose. We report both |
| BFCL v4 | **none** | — | REAP256 cut multi-turn 59 (n 100) [B] | descriptive only |
| Global-MMLU-Lite | **none** | V4.1-Base MGSM 80.2 (⚠ base, 8-shot) [C2] | — | within-model contrast: each language vs **en on the same items** |
| MMMU-Pro | **81** (1017 Max, AA) [AA1] | 77 (V4.1-0909 Max, AA) [AA3]; V4.1-Base 56.5 (⚠ 4-shot base) [C2] | — | ⚠ AA used Max effort and all 1,730 items |
| DocVQA / ChartQA | none (V4.1-Base DocVQA 95.6, ⚠ base 4-shot, LLM judge) [C2] | — | — | vision-tower smoke check, absolute only |
| AA-LCR | **82.7** (1017 Max) [AA1] | 84.0 (0909 Max) [AA3]; V4-Flash-0731 79.7 [AA2] | — | ⚠ AA judge is GPT-5.6 Luna; ours is a local judge (validated, §5) |
| MRCR | MRCR 1M MMR **76.9** High / 78.7 Max (V4-Flash) [C3] | — | — | ⚠ needle count is not stated in [C3]. We use 8-needle as the hardest, and compare only the (512k,1M] bin |
| KernelBench L1 | none; internal S10: U312 0.18 vs A192 0.32 (C-mode, 4,096 cap) | — | — | within-model: the same 84 items, capped vs extended |
| HLE-text (T2) | **29.5** (1017 base, effort 75, 12k cap, 217 items) [B] | 44.0 (1017, effort 100) [C1]; AA 43.3 (Max) [AA1] | Qwen3.8-FN 35.9 (⚠ GPT-4o judge) [Q]; GLM-5.3 42.0 [C2] | very budget-sensitive: compare with [B] only |

**Why effort 75, not 100.**
- At 25–29 tok/s, effort 100 with a cap of ≥256k (the card's recommendation, [C1][C4]) costs hours per item.
- The one same-checkpoint measurement at effort 75 ([B]) reproduces the official GPQA within 0.5 points (90.4 vs
  90.9). Effort 75 with *more* budget than [B] is therefore the fairest affordable setting.
- HLE is the exception (29.5 vs 44.0), which is why HLE sits in Tier 2 and is compared only against [B].

**Contamination.**
- Every Tier 1 item set predates the base model's 2026-09 release. A contaminated set biases build and base in the
  same direction, so it does not invalidate the *retention* question.
- Knowledge that lives in dropped experts is exactly what pruning removes, so retention on these sets is still
  informative.
- No absolute "capability" claim is made from them. A post-release LCB window (contest_date ≥ 2026-10-17) is a Tier 2
  option, if one is published.

## 3. Truncation and looping rule (pre-registered)

**Problem.**
- In S10 L2 (C-mode, greedy, 4,096 cap) 16.3% of U312 items truncated, and 84% on KernelBench. 212 of the 402
  truncations had loop tails.
- A shared cap scores tokens-to-answer, not capability (memory: *fixed budget measures economy*).
- Compressed models think longer. The REAP256 cut of the same base gained +5.5 points of GPQA going from a 12k to a 24k
  thinking cap [B]. So a cap that is fine for the base is biased against the build.

**Lab and AA practice.**
- DeepSeek recommends max_tokens ≥256K [C1][C2], and 384K for high/max [C4].
- Qwen allows 262,144 reasoning tokens plus 131,072 answer tokens [Q].
- GLM-5.3 caps generation at 65,536 tokens for Terminal-Bench, 128K for TB 3.0 and 163,840 for HLE [G].
- AA uses the creator's disclosed maximum and retries failures up to 30 times [AA0].
- Nobody publishes a truncation rate. Our rule has to make truncation visible instead.

### 3.1 Mechanism: staged ceiling with exact continuation

1. **Continuation, not rerun.** An item that hits a stage cap is resumed: prompt + partial tokens are re-prefilled and
   sampling continues.
   - Under sampling this is distributionally identical to an uncapped run. Under greedy it is token-identical at
     unchanged seqmax.
   - So the cap affects **cost only, never the score**, up to `C_max`. A re-prefill of 30k tokens costs about 90 s.
   - **Server prerequisite:** a raw-token continuation request, prompt ids + partial ids → continue.
     - Gate G2: 10 greedy items are split at 2,048 and continued. Each must be token-identical to the unsplit run.
     - If G2 fails, there is no continuation. Every T-suite then runs at `C_op = C_max` and the budget re-plans.
2. **Pilot at the ceiling.**
   - The first max(10, 10%) items of each suite, in seeded order, run once with no stage boundary (`C_op = C_max`).
     The loop detector runs passively.
   - Pilot items count toward the final scores (same settings).
   - The pilot sets `C_op` = the P90 of naturally ended pilot lengths, rounded up to 4k, with a minimum of 8k. It
     also sets μ̂_s for the budget rule (§1).
   - Values freeze in a dated amendment **before** the main run.
3. **Breadth first.**
   - Phase A: every Tier 1 item runs to `C_op`.
   - Phase B: unfinished, non-loop items extend to `C_max`, in suite-priority order.
   - Running out of budget therefore widens bounds (below); it never deletes suites.

### 3.2 Loop detector

The detector runs at each stage boundary and at `C_max`, on the last 8,192 generated tokens. Both rules are
registered and frozen after the pilot.

- **R1** (S10 rule, kept for continuity): one non-empty line of ≥8 characters occurs ≥5 times in the last 3,000
  characters.
- **R2**: the distinct-32-gram ratio over the window is < 0.5. In other words, more than half of all token
  32-grams are repeats.
- **Loop** = R1 or R2 fires at the boundary **and** again 2,048 tokens later (persistence check). Generation then
  stops.
- **Calibration, pilot only.** Apply R1/R2 post hoc to every pilot trace that ended naturally. The false-positive rate
  on naturally ended traces must be ≤2%; otherwise raise the thresholds. A hand audit of 30 flagged and 30 unflagged
  traces over 16k tokens is reported.

### 3.3 Outcome classes and scores (reported for every suite)

| Class | Definition | Strict score |
|---|---|---|
| **E** | natural EOS (or a tool call); scored normally | as scored |
| **L** | stopped by the loop detector, or reached `C_max` with R1/R2 firing | wrong |
| **U** | reached `C_max`, no loop signal (unfinished reasoning) | wrong |
| **X** | server or harness error after 3 retries | excluded, listed |

Each suite reports the following:

1. **Strict** (headline, comparable to lab practice): L and U count as wrong.
2. **Budget bound**: [strict, strict + U/n]. This is a Manski-style interval that brackets what any larger cap could
   achieve. Loops are never credited.
3. **Forced answer** (MC and numeric suites): for U items, append `</think>` + "Final answer:" and allow a 2k-token
   continuation. This is s1-style budget forcing [S1], and its cost is prefill only. Reported as "strict+forced".
4. **Completed-only accuracy** over E: diagnostic only. It is selection-biased and never a headline.
5. Rates of E/L/U/X; output length P50, P90 and P99; tokens-to-answer, i.e. economy.

**Escalation.** If U/n > 3% in a suite, its headline is flagged **budget-limited**. Its U items get the first call on
unspent budget, at a cap of 2 × `C_max`.

## 4. Statistics

- **CIs.** Binary suites: Wilson 95%. Continuous suites (MRCR, ANLS, BFCL subscores): item bootstrap, 10k
  resamples. Multi-sample suites (AIME): cluster bootstrap by item.
- **Against a reference p₀.**
  - Δ = p̂ − p₀, with SE = √(p̂(1−p̂)/n + Var(p₀)). Var(p₀) comes from the reference's n × repeats where known;
    otherwise p₀ is treated as fixed, which is optimistic and flagged.
  - Verdicts:
    - *consistent*: the 95% CI contains p₀;
    - *below*: the upper bound < p₀, with BH q < 0.05 across suites;
    - *above*.
  - Retention = p̂ / p₀ with a CI.
- **Pooled retention.** The mean of the suite retentions, equally weighted, over the suites that have a base-family
  reference (1, 2, 3, 4, 8, 10). MRCR is excluded because n is too small. Hierarchical bootstrap: suites first, then items.
- **Within-model paired contrasts.**
  - KernelBench: the same 84 items, 4,096-capped (S10) vs extended. McNemar. The S10 A192 arm is the historical
    context.
  - Global-MMLU: each language vs en on identical items. McNemar per language; pooled with an item-cluster
    bootstrap.
  - Reply-language fidelity (the share of non-en answers in the prompt language): a binomial CI. The failure mode
    this targets: the 1017 REAP256 cut fell from 42/44 to 15/44 [B].
- **Minimum detectable difference** (two-sided α 0.05, power 0.8, MDD ≈ 2.80·SE, at the expected p):

| Suite | n | expected p | 95% CI ± | MDD (pts) |
|---|---:|---:|---:|---:|
| GPQA-D | 198 | .88 | 4.5 | 6.5 |
| MMLU-Pro | 168 | .85 | 5.4 | 7.7 |
| AIME 2025 (30 × 2, effective n ≈ 40) | 60 | .90 | 9.3 | 13.3 |
| LiveCodeBench | 60 | .88 | 8.2 | 11.7 |
| IFBench | 294 | .78 | 4.7 | 6.8 |
| BFCL | 150 | .80 | 6.4 | 9.1 |
| Global-MMLU (per-language paired gap) | 100 pairs | .85 | ~7 | ~10 (pooled over 6 languages ≈ 4–5) |
| MMMU-Pro | 100 | .80 | 7.8 | 11.2 |
| DocVQA / ChartQA | 150 each | .93 / .88 | 4.1 / 5.2 | 5.8 / 7.4 |
| AA-LCR | 100 | .80 | 7.8 | 11.2 |
| KernelBench continuation | 84 | .30 | 9.8 | 14.0 (paired: smaller) |
| MRCR | 17 | continuous | wide | spot check; no verdict below (512k,1M] n = 3 |
| HLE-text (T2) | 60 | .35 | 12.1 | 17.2 |
| **Pooled retention** (6 suites, equal weight) | ~690 | — | ~±3.5 | **~5** |

- **No IRT subsets.** tinyBenchmarks [TB] anchors were fitted on 2024 Open-LLM-Leaderboard models, and the 2026
  frontier sits near the ceiling, where IRT extrapolation is weakest. tinyBenchmarks also ships no anchors for GPQA,
  MMLU-Pro, LCB or IFBench. Seeded, stratified random subsets are unbiased and have known CIs, so we use those.

## 5. Implementation notes

**Driver.**
- `ops/eval/run.py`: it already does identity assertion, a pinned GenConfig, per-item jsonl and a McNemar
  `compare`.
- New suite classes port prompts and scorers from the reference implementations below. Do not reinvent them.
- Add a stage/continuation scheduler and the R1/R2 detector (extending `ops/eval/l2_loops.py`).

| Suite | Reference implementation (prompt + scorer) | Notes |
|---|---|---|
| GPQA, MMLU-Pro, MMMU-Pro, Global-MMLU | `openai/simple-evals` prompts (`Answer: $LETTER`), AA parser fallback order [AA0] | last match wins; seeded GPQA choice shuffle |
| AIME | `huggingface/Math-Verify`; `lighteval` aime25 task | integer 0–999 |
| LiveCodeBench | `LiveCodeBench/LiveCodeBench` `lcb_runner` (OpenAI-compatible) | executes on an x86/CPU host, never on Thor |
| IFBench | `allenai/IFBench` evaluation | report loose (AA) and strict |
| BFCL | `ShishirPatil/gorilla` `berkeley-function-call-leaderboard`, OpenAI-compatible FC handler | AST categories only; no exec-API categories |
| MMMU-Pro, DocVQA, ChartQA | `open-compass/VLMEvalKit` (OpenAI-API model wrapper) or port its scorers | DocVQA test needs the RRC server, so use val |
| AA-LCR | dataset card prompt and judge prompt (v1.1) | prefix-cache by document set (gate G3) |
| MRCR | `openai/mrcr` card grader | the 1M bin needs launch C |
| KernelBench | `ScalingIntelligence/KernelBench` eval scripts | compile and run on a 3090 worker (sm_86). fast_1 is relative to torch on the same GPU |
| τ²-bench (T2) | `sierra-research/tau2-bench` (LiteLLM → `base_url`) | user simulator = local model, ⚠ published runs use a GPT-class simulator |
| HLE (T2) | `centerforaisafety/hle` judge prompt | local judge |

**Local judge.**
- Used for AA-LCR and, in Tier 2, HLE. It is a pinned open model on the 3090 workers, e.g. Qwen3.8-27B. It is not
  U312 (that would be self-judging and cost Thor time).
- Validation, registered: the judge must agree ≥95% with hand labels on 50 AA-LCR items, with gold answers from the
  dataset and answers from the pilot. Its own CI is reported. No API judges.

**Pilot gates** (all must pass before Phase A):
- **G1** extraction: <2% parse failures among E items.
- **G2** continuation exactness.
- **G3** long context: one 1M MRCR item completes and its prefill time is logged. The second AA-LCR question on the
  same document set prefills in under 10% of the first question's time. If not, AA-LCR prefill is re-budgeted at about
  9.3 h and MRCR drops its 1M bin to 1 item.
- **G4** lengths → `C_op` and μ̂_s, written as an amendment.

**Licences and gating.**
- **Gated, no rehost:** GPQA (canary string; never publish item text), HLE.
- **Open:**
  - MMLU-Pro: MIT.
  - AA-LCR: Apache-2.0.
  - openai/mrcr: MIT.
  - BFCL: Apache-2.0.
  - KernelBench: MIT.
  - Global-MMLU-Lite: Apache-2.0.
  - τ²-bench: MIT.
- **Licence to verify at fetch time:** LCB, IFBench, MathArena AIME/HMMT, MMMU-Pro. ChartQA is GPL-3.0.
- **Restricted:** DocVQA (RRC terms: research use).
- **Publication:** per-item scores only. Text only where the licence allows (EVAL_PROTOCOL rule 6).

**Outputs.**
- `docs/EVAL_U312_V2.md`: amendments, the §3.3 columns per suite, the §2 comparison with verdicts, and pooled
  retention.
- The per-item dataset is appended to the existing scores dataset.

## 6. Out of scope (and why)

- **SWE-bench Verified / Pro, DeepSWE, Terminal-Bench 2.x–4.x.**
  - Cost: each task takes 50–500 agent steps at 25 tok/s, roughly 1–3 h per instance *(est.)*. 20 instances would
    give an MDD of about 40 points.
  - SWE-bench images are x86_64. Thor is aarch64, so the harness would have to run on an x86 host.
  - DeepSeek's numbers use the unreleased "DeepSeek Harness", so they cannot be reproduced.
  - Revisit with the API base arm. A 10-task Terminal-Bench smoke run is optional and gives no verdict.
- **AA Intelligence Index v5.** Most of its components are private (Briefcase, GDP.pdf, FrontierCode-AA,
  Omniscience-judged). Never claim an index number.
- **HLE w/ tools, BrowseComp, agentic web.** They need live web access and the vendor's tool stack.
- **RULER, NoLiMa, HELMET, LongBench v2.**
  - None has a published instruct reference for V4.x.
  - RULER is near saturation for frontier models.
  - LongBench v2 has only a base-model 1-shot number (45.2) and is expensive (503 items up to 2M words).
  - AA-LCR plus MRCR cover realistic and needle-style long context, and both have references.
- **MathVista, OCRBench, CharXiv.** No V4.x reference; MMMU-Pro plus DocVQA/ChartQA cover vision at lower cost.
- **API base arm, batching, Codeforces rating.** Deferred, not applicable, and not reproducible locally,
  respectively.
- **Effort-100 headline replication.** Unaffordable at ≥256k caps. Effort sensitivity is documented by [B] instead.

## Amendment 2026-12-09 (before any eval data): TempQuant is on

The server multiplies every sampled temperature by 1.04 (Gate 0's registered rule chose T* = 1.04; the server check passed
the same day). The protocol fixed `temperature=1.0` before this default existed, so this settles which setting the eval
uses:

- **T-mode requests still send `temperature=1.0`, and the server default stays on, so the effective temperature is 1.04.**
  Reason: the eval measures the product as shipped. T* was chosen by KL to the unpruned teacher; no eval item was used.
- C-mode is greedy and unaffected.
- The run header records `/health`'s `tempquant`. Any value other than 1.04 voids the run.
- The write-up states the effective temperature wherever T-mode scores sit beside published base-model scores (T = 1.0).

## Amendment 2026-12-09b (before any eval data): continuation details

Writing the section 3.1 scheduler (`ops/eval/v2/staged.py`) settled three points the text left open.

- **Seeds.** Stage 0 keeps the registered seed, crc32(`suite/item/sample`). Continuation stage k ≥ 1 uses
  crc32(`suite/item/sample/ck`). Reusing the first seed would restart the same random stream, so the resumed draws would
  repeat earlier ones and the result would not be distributionally identical to an uncapped run.
- **Image suites (8 and 9) are not continued.** A continuation sends raw token ids, which carry no pixels. They run
  with `C_op = C_max`. This changes cost only.
- **Context limit.** If prompt + `C_max` does not fit the server's seqmax, the item's ceiling is what the context
  leaves.

## Amendment 2026-12-10 (before any eval data): BFCL details

- **BFCL (suite 6) is not continued.** The raw-id endpoint has no tool schemas, tool grammar or call parser, so a
  continued answer would be read differently from one that wasn't. It runs with `C_op = C_max` (32k). This changes cost
  only.
- **Groups.** "Simple 40" is `simple_python`. "Live 40" is drawn from `live_simple` and `live_multiple` pooled.
- **No call, no pass.** An answer whose server-parsed `tool_calls` is empty fails, as upstream's decoder does. An item on
  which upstream's checker itself crashes fails too, and is listed.

## Amendment 2026-12-10b (before any eval data): KernelBench continuation (suite 12)

- **Both arms come from the new run.** The S10 rows hold no token ids and were made with the older RTN overlay, while the
  eval serves the shipped GPTQ overlay, so S10's text can't be extended exactly. The 84 items stay those S10 cut at 4,096.
  The capped arm is the new run's first 4,096 tokens; the full arm is its whole answer. How many capped texts equal S10's
  is reported. S10's own scores are historical context.
- **Two readings.** The McNemar contrast scores the last code block in each arm, however the answer ended: that is S10's
  rule, applied alike to both. The suite's headline stays section 3.3's strict score (L and U wrong).

## Amendment 2026-12-10c (before any eval data): KernelBench token budget

- **Suite 12's token budget is 0.764 Mtok, not 0.42.** The table counted only the tokens past 4,096. Since amendment
  2026-12-10b the run also generates the first 4,096 itself, so B_12 = 0.42M + 84 x 4,096. Left alone, the budget rule
  would have cut the 84 items to about 46. The estimated total rises by about 3.5 h to about 62 h, above the 60 h hard
  stop. The hard stop doesn't move: what doesn't fit is dropped by the registered rules.

## Amendment 2026-12-10d (before any eval data): no continuation

- **Finding.** The G2 re-check on the pinned server gave: session cache on, 10/10 identical; session cache off, 9/10 (one
  item differs from continuation token 86, as on 2026-12-06). The registration of 2026-12-06 let the first arm govern
  because "the eval never re-prefills a split cold". That premise is wrong. Phase B resumes items after other items have
  used the cache, so every phase-B continuation would be the cold case, which fails the gate.
- **Decision: section 3.1's rule for a G2 failure applies.** Every suite runs each item once, uninterrupted, at
  `C_op = C_max`. This is stricter than the arm that passed.
- **What it costs.** Phase A no longer gives every item a short first pass, and loops are detected only at `C_max`. The
  budget rule is unaffected: its mean token counts already come from pilots run at `C_max`.
- The section 3.3 forced answer is still a cold continuation. It stays a separate column, and the write-up says so.

## References

- [C1] DeepSeek-V4.1-Flash-1017 card (HLE 42.6 / 44.0†, TB 4.0 42.3; T 1.0, top_p 1.0, max_tokens ≥256K):
  https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
- [C2] DeepSeek-V4.1-Flash card (GPQA 90.9, HLE 39.1†; base table incl. MMMU-Pro 56.5, DocVQA 95.6; instruct evals
  at `reasoning_effort=100`, T 1.0, top_p 0.95): https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
- [C3] DeepSeek-V4-Flash card (Non-Think/High/Max: MMLU-Pro, GPQA, HLE, LCB, HMMT-Feb-26, MRCR 1M, SWE-V):
  https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash
- [C4] DeepSeek-V4-Flash-0731 card (384K max output for high/max; top_p 0.95 agentic, 1.0 otherwise):
  https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731
- [B] BUCKHU, DeepSeek-V4.1-Flash-1017 REAP256 card: measured uncut base vs cut, SGLang, effort 75, 12k thinking and
  16k answer caps, 1 sample (AIME 4): https://huggingface.co/BUCKHU/DeepSeek-V4.1-Flash-1017-Uncensored-REAP256-4bit
- [Q] Qwen3.8-Flash-Next card (GPQA, HLE, LCB v6, IFBench, incl. a DeepSeek-V4-Flash-0731 column; 262k + 131k output
  budgets): https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- [G] GLM-5.3 card (generation caps per benchmark): https://huggingface.co/zai-org/GLM-5.3
- [AA0] Artificial Analysis Intelligence Benchmarking methodology (v5.0.2; temperature, max output, retry rule,
  answer parser, legacy eval settings): https://artificialanalysis.ai/methodology/intelligence-benchmarking
- [AA1] AA, DeepSeek V4.1 Flash 1017 (Max: MMMU-Pro 81, AA-LCR 82.7, HLE 43.3; index 32):
  https://artificialanalysis.ai/models/deepseek-v4-1-flash-1017
- [AA2] AA, DeepSeek V4 Flash 0731 (GPQA 90.8, AA-LCR 79.7): https://artificialanalysis.ai/models/deepseek-v4-flash
- [AA3] AA, DeepSeek V4.1 Flash 0909 (MMMU-Pro 77, AA-LCR 84.0):
  https://artificialanalysis.ai/models/releases/deepseek-v4-1-flash
- [S1] Muennighoff et al., *s1: Simple test-time scaling* (budget forcing), arXiv:2501.19393.
- [TB] Polo et al., *tinyBenchmarks*, arXiv:2402.14992.
- Datasets: openai/mrcr (8 bins to 1M, SequenceMatcher grader), ArtificialAnalysis/AA-LCR (100 q, 30 sets, 2.98M
  tokens, Apache-2.0); suite papers as in `docs/EVAL_PROTOCOL.md`.
- Internal: `docs/S10_L2_STATS.md`, `docs/S10_L2_LOOPS.md` (truncation and loop baseline);
  `cuda/include/encoding_dsv41.h` (effort mapping low/high/max = 50/75/100).
