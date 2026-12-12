# Standard eval protocol for compressed MoE builds

Patrick Devaney, 2026-12-03. The standing evaluation for every compressed model we publish: DeepSeek-V4.1-Flash-1017
U312 first, then any GLM-5.3-Flash revisit. It is designed to give defensible answers in about 2–3 days of Thor time,
plus a small API bill. Figures marked *(est.)* are estimates; everything else is a rule.

## The three questions

| # | Question | Method | Where it runs |
|---|---|---|---|
| 1 | How close is the build to its base model? | Teacher-forced fidelity, plus paired benchmark deltas against the base on an identical harness | Thor (fidelity), Thor + API (deltas) |
| 2 | How does it do on frontier-difficulty work? | A compact, contamination-resistant panel, paired against the base | Thor + API |
| 3 | Does it still cover most areas of human knowledge? | The base model's routing onto dropped experts, plus per-subdomain fidelity, anchored by MMLU-Pro and Global-MMLU | Thor |

## Rules that make it defensible

1. **Register before data.** Write each gate, sample, seed and pass rule into the sprint log before the run that
   decides it. Any amendment is dated and gives the reason.
2. **Pin generation.** Fix reasoning effort, temperature, max tokens, chat template and stop rules, and record them in
   every result header. A new arm replays the baseline header's argv, not card defaults. Servers disagree on
   defaults, and that alone has voided head-to-heads before.
3. **Pair everything.** Run the same items through both arms, then compare them with McNemar (binary) or a paired
   bootstrap (scores). Report Δ with a 95% CI, and Benjamini–Hochberg q across suites.
4. **Validate the harness before quoting public numbers.** Run the base model through *our* harness on a subset. Quote
   a delta against published numbers (lab cards, Artificial Analysis) only if our base score reproduces the published
   one within its CI. Otherwise report only our own paired delta. Never call our number an "AA Intelligence Index"; some
   of AA's components are not public.
5. **Assert identity.** Every result records the served model id, keep-set hash, binary sha256 and overlay. A
   mismatch stops the run.
6. **Publish per-item scores.** No token ids. Text only for suites whose licence allows redistribution.
7. **Measure, then estimate.** A number on a card or in a paper must come from a file. Estimates are labelled.

## 1. Fidelity to the base

### 1a. Teacher-forced closeness (local, no labels, the core metric for quantized models)

- **Metrics.**
  - kl32: KL(teacher ‖ build) over the teacher's top-32 tokens.
  - top-1 agreement.
  - **Flip rate:** the share of benchmark answers whose correctness changes between base and build. This follows
    Dutta et al. 2024, "Accuracy is not all you need": matched accuracy can hide many changed answers.
- **Text scored.**
  1. The held-out rows (S10 L1/L1b panels; already exist).
  2. **The base model's own answers to the frontier panel below**, generated once by API. On Thor this is
     prefill-speed work (~324–360 tok/s), so it is cheap. It measures fidelity on frontier reasoning rather than on
     calibration-style text.
- **Teacher.** The unpruned base runs on Thor layer-streamed (the S1 teacher pass). It is slow but free. The NVMe ≥60
  GiB floor sets the chunk size.

### 1b. Paired benchmark deltas against the base

- Run the base by API (official or OpenRouter) on exactly the items, prompts, effort and caps the build gets on Thor.
- Report Δ(build − base) with a CI per suite and pooled.
- **Cost:** about 1,000 items × ~4k output tokens ≈ 4M tokens: a few to a few tens of dollars *(est.)*.

## 2. Frontier panel

| Suite | Items | Notes |
|---|---:|---|
| GPQA Diamond | 198 (all) | Graduate-level science. Reported by every lab and AA |
| Humanity's Last Exam, text-only | 250 (random, seeded) | Frontier difficulty |
| AIME 2025 + AIME 2026 | 60 × 4 samples | Four samples per problem to tame variance; report pass@1 and its mean |
| LiveCodeBench (latest window after the base's cutoff) | ~100 | Contamination-resistant code |
| IFBench (or IFEval) | ~300 | Instruction following |
| Agentic: τ²-bench (one domain) or Terminal-Bench subset | 30–50 | Real tool use. L1b already covers tool-call fidelity |
| Model-specific add-ons | ~50–100 | GLM-5.3-Flash: a cyber set (CyberSecEval or a Cybench subset). V4.1: KernelBench L1 (its one known regression) |

- **Resolution.** With ~200–300 paired items, the design detects ≈3–5-point differences *(est.)*. That is the useful
  resolution for "did compression hurt it". AIME is reported but never drives a decision alone (60 items).
- **Breadth suites** may use IRT-selected subsets (tinyBenchmarks, Polo et al. 2024: ~100 items estimate the full
  score within about 2 points). The subset is fixed before data.

## 3. Coverage of subdomains

1. **Router coverage (mechanistic, local).**
   - During a teacher pass, keep the base model's own routing.
   - For each subdomain, report the share of router mass that lands on dropped experts, per layer and pooled.
   - This measures the original model's dependence on what we removed, not a proxy computed from the build.
2. **Per-subdomain fidelity (label-free, local).**
   - ~2k tokens of licence-clean text from each of **150–300 subdomains**: languages, sciences, programming languages
     incl. Rust and Verilog, law, medicine, humanities, arts, trades.
   - Report kl32 and top-1 for each subdomain. A subdomain fails if its kl32 is an outlier above a registered threshold
     (e.g. > Q3 + 3·IQR of the subdomain distribution, or the base's own router-mass flag).
   - Teacher cost ≈ 0.3–0.6M tokens, a few teacher passes *(est.)*.
3. **Answer-keyed anchor.** MMLU-Pro (14 disciplines, ~30 items each) and a Global-MMLU subset (multilingual), paired
   against the base.

**What it supports claiming:** "no subdomain is an outlier", or a named subdomain that is, which is then targeted by
the cold tier (dropped experts pulled from NVMe) or by expert upgrades.

## Time budget (U312 on one Jetson AGX Thor)

| Block | Thor time *(est.)* | Notes |
|---|---:|---|
| Frontier + anchor panel, build arm (~1,000 items × ~4k tokens) | ~35–40 h single stream | DSpark K=3 on (token-identical to plain decode, ~29 tok/s). No concurrent streams: on a bandwidth-bound MoE each stream reads its own experts |
| Teacher passes for 1a (base answers) and 3 (subdomains) | ~10–20 h | Prefill-speed scoring on the build side; disk-bounded on the teacher side |
| API base arm | 0 Thor h | A few to a few tens of dollars |
| **Total** | **~2–3 days** | Instead of weeks of lab-style campaigns |

**Explicitly out of scope:** week-long extended or truncated generation-length campaigns. Long-context quality is
spot-checked (needle and multi-hop at 128k/200k) rather than swept.

## Outputs

- `docs/EVAL_<build>.md`: the registered gates, every table, and the deltas with CIs.
- A per-item scores dataset on Hugging Face.
- A model-card "Evaluation" section that copies only measured numbers and links both.

## References

- Dutta et al., *Accuracy is Not All You Need* (2024), flips and KL for compressed models.
- Polo et al., *tinyBenchmarks: evaluating LLMs with fewer examples* (2024).
- Artificial Analysis Intelligence Index methodology (public components only).
- GPQA (Rein et al. 2023); Humanity's Last Exam (Phan et al. 2025); LiveCodeBench (Jain et al. 2024); IFBench / IFEval;
  τ²-bench; Terminal-Bench; MMLU-Pro (Wang et al. 2024); Global-MMLU (Singh et al. 2024).
