# S1 data: tool-call / multilingual / long-session / knowledge teacher pass for V4.1-Flash-1017

Stage S1 of the combined-arms compression plan (private planning notes; §3.2 "Calibration data", §6, §7 S1 row). The plan asks for three things:
- a 50k-token DSML held-out slice first;
- then a ~1.5M-token teacher pass over tool calls, multilingual text, long sessions and knowledge;
- a g²-weighted imatrix capture, with ≥5,120 effective tokens for ≥90% of kept experts and DSML ≥10% of tokens.

The corpus protects the orchestrator capabilities named in OWNER_VISION:
- tool-call and delegation format fidelity;
- long-context state;
- knowledge;
- clean termination (stop-token log-probs are banked).

Status as of 2026-11-23 17:20 EST: both corpora are built and verified, the slice teacher pass is running, and the full pass is queued behind a validation gate (see "Status" at the end).

## 1. Sources and licences

Rules:
- Only permissive licences: CC-BY-4.0, Apache-2.0, MIT, ODC-By.
- Excluded: non-commercial, share-alike (Wikipedia, Stack Exchange), clinical-scope, gated or no-train data, and evaluation sets.
- Excluded: the owner's Claude Code transcripts and any private repo text.
- Where a row names its generator model, the row is dropped if that model's terms restrict training on its outputs (deny list in `build_corpus.GEN_DENY`). Nemotron-v1 rows are also checked against their per-row `license` field.
- Every source is pinned to a revision. `$V41_WORK/s1/dl/fetch_manifest.json` records each revision with the byte windows or row groups read, sizes, sha256 and the live licence tag. Downloads live in `$V41_WORK/s1/dl/<source>/` (513 MB) and were read with `python -I`.

| key | source (revision) | licence | generator | used in |
|---|---|---|---|---|
| nemo2_tool | nvidia/Nemotron-SFT-Agentic-v2 `tool_calling` (7c80483342) | CC-BY-4.0 | synthetic: DeepSeek-V3.2 / GPT-OSS-120B / GLM-4.6, per-row `sdg_model` | toolcall, slice |
| nemo2_agent | same repo, `interactive_agent` | CC-BY-4.0 | synthetic: DeepSeek-V3.2 (customer-service multi-turn) | toolcall, slice, composed long |
| nemo2_search | same repo, `search` | CC-BY-4.0 | synthetic web-search trajectories | toolcall, slice |
| nemo1_tool | nvidia/Nemotron-Agentic-v1 `tool_calling` (650d590978) | CC-BY-4.0 (per row) | synthetic: Qwen3-235B-A22B-2507 | toolcall, slice |
| nemo1_agent | same repo, `interactive_agent` | CC-BY-4.0 (per row) | synthetic | toolcall, slice |
| swe_rebench | nebius/SWE-rebench-openhands-trajectories (35455389ab), row group 5, first 900 | CC-BY-4.0 | **real agent runs**: Qwen3-Coder-480B in OpenHands 0.54 on real GitHub issues | longsession, slice |
| composed | sessions of nemo2_agent joined into one session | CC-BY-4.0 | **synthetic composition**: task switches are mid-conversation `<｜System｜>` turns | longsession |
| composed_swe | several swe_rebench runs joined into one multi-issue session | CC-BY-4.0 | **synthetic composition** of real runs | longsession |
| fw2_* (20 languages) | HuggingFaceFW/fineweb-2 (af9c13333e): cmn_Hani, jpn_Jpan, kor_Hang, rus, ukr, arb, fas, heb, hin, ben, tha, vie, ind, tur, deu, fra, spa, por, ita, pol | ODC-By | human web text | multilingual |
| aya | CohereLabs/aya_dataset (f9ea04583f), non-English only, Chinese at 3× rate | Apache-2.0 | human-written | multilingual |
| mintaka | amazon-science/mintaka @ b6146ff `mintaka_train.json` | CC-BY-4.0 | human QA; answer labels from Wikidata | knowledge |
| fineweb_edu | HuggingFaceFW/fineweb-edu sample-10BT (87f09149ef), int_score ≥ 3 | ODC-By | human web text | knowledge |
| fineweb | HuggingFaceFW/fineweb sample-10BT (9bb295ddab) | ODC-By | human web text | general |

Considered and rejected:
- Salesforce/xlam-function-calling-60k: gated.
- open-thoughts/AgentTrove: tool calls in its terminus-2 text format rather than structured calls, and GPT-5-family teachers.
- PopQA and TriviaQA: no licence, or an unknown one, on the hub card.
- Wikipedia and Stack Exchange: share-alike.
- SWE-smith trajectories: Claude / GPT generators.
- The owner's transcripts and repos: private.

## 2. What was built

Builder: `ops/s1/build_corpus.py`. It is deterministic: a rerun reproduces the slice byte for byte, and the builder asserts this before writing anything else. Both corpora use the s03 corpus format (`tokens.npy`, `types.npy`, `valid.npy`, `rows.jsonl`, `manifest.json`) plus `flags.npy`. Summary: `$V41_WORK/s1/corpus_summary.json`.

### 2.1 Held-out DSML slice: `$V41_WORK/s1/corpus_dsml50k`

- **52,572 tokens, 9 rows, 14 sessions, all rows `heldout`.** They are teacher-scored and routed, but never enter a calibration accumulator.
- Documents come only from hash stratum `sha1(source:id) % 10 == 0`. The full corpus never reads that stratum.
- Mix by tokens:

| source | tokens |
|---|---:|
| swe_rebench (2 real runs, prefix-fit ≤8k) | 15,117 |
| nemo2_agent | 11,503 |
| nemo2_tool | 7,219 |
| nemo2_search | 6,750 |
| nemo1_agent | 6,227 |
| nemo1_tool | 5,756 |

- Contents: 24 tool calls, 286 `｜DSML｜` tokens, 1,958 DSML-block tokens, 1,123 decision tokens, 12,883 assistant tokens.
- This slice validates the pass and gives a first tool-call KL bucket. It is **not** the L1b eval set: L1b needs ≥2,000 tool-call turns (§6.2), which is a separate eval build.

### 2.2 Full teacher-pass corpus: `$V41_WORK/s1/corpus_full_{a..e}`

Totals:
- **1,533,566 tokens, 177 rows.**
- Cut into 5 passes of 305-308k tokens each, by greedy token balance in interleaved order. The reason is disk (§4.3).
- Every pass has the same bucket mix; rows are interleaved by tokens and never blocked by domain.
- Every 10th row of each bucket is held out, plus the shortest long-session row: 134,851 tokens in total. These rows are banked (teacher and routing) but excluded from the accumulators, for S6's per-layer accept tests.

| bucket | tokens | rows | content |
|---|---:|---:|---|
| toolcall | 600,754 | 96 | nemo2_tool 179k, nemo2_agent 149k, nemo1_tool 108k, nemo2_search 91k, nemo1_agent 73k. 378 tool calls, 9,695 decision tokens. Thinking-mode sessions keep reasoning (tools disable `drop_thinking`). |
| multilingual | 402,524 | 50 | zh first: fineweb-2 cmn 119.9k (30%), jpn 28.3k, kor 20.9k. Then 17 languages at ~7.5-10.6k each: other non-Latin scripts 66.5k (ru, uk, ar, fa, he, hi, bn, th), Latin 70.4k (vi, id, tr, de, fr, es, pt, it, pl). Plus aya chats 96.5k (Simplified + Traditional Chinese 35.4k, Yoruba, Vietnamese, Sinhala, Gujarati, Telugu, Somali, ...). |
| longsession | 325,907 | 5 | one 127,511-token multi-issue SWE session; composed customer-service sessions of 62.3k and 54.3k; real SWE runs of 47.7k and 34.1k (the 34.1k one is held out). 346 tool calls, 52,416 DSML-block tokens. |
| knowledge | 150,677 | 19 | Mintaka 74.9k as 8-question chats (en 31.4k; hi, it, es, de, fr, ar, pt, ja 43.5k), 11,223 answer-span tokens; fineweb-edu 75.8k |
| general | 53,704 | 7 | fineweb |

**DSML share.**
- Tool-calling documents make up **60.4%** of tokens (toolcall + longsession). This is the definition the domain s02 gate uses (≥10% tool-calling tokens), and it is met 6×.
- The DSML call blocks themselves (from `<｜DSML｜ calls>` to `</｜DSML｜ calls>` inside assistant turns) are **5.1%** of tokens: 77,931 tokens.
- If the plan's "DSML ≥10%" means block tokens only, it is **not met**. Real agent transcripts are dominated by tool results and reasoning, so no licence-clean source tried gets past ~7-10%. The remedy is to weight the decision tokens instead: `flags.npy` marks them, and the plan already up-weights tool data ×2 in the imatrix (§3.2).

**Long-context caveat.** One row reaches 127.5k and the rest are 34-62k. The existing s03 bank has 10 longctx rows of 32-65k. Rows above 128k were not built: they exceed the `LONG_MAX` used here and the s03 memory fence's tested range.

### 2.3 Per-token decision flags (`flags.npy`, uint8)

The logit at position t predicts token t+1, so a scorer reads `flags[t+1]`.

| bit | meaning |
|---:|---|
| 1 | assistant-generated |
| 2 | inside a DSML calls block |
| 4 | tool name |
| 8 | parameter key |
| 16 | parameter value |
| 32 | DSML structure |
| 64 | EOS that ends an assistant turn |
| 128 | knowledge answer span |

DSML spans are looked for only inside assistant turns, because the system prompt's tools section contains an example block. These flags give L1b-style decision-token KL, the knowledge answer-span bucket and the termination check without re-tokenizing.

## 3. Template verification against the checkpoint

- **Renderer.** Every chat document is rendered by the checkpoint's own `~/models/DeepSeek-V4.1-Flash-1017/encoding/encoding.py` (`encode_messages`) and tokenized with its `tokenizer.json`. Both sha256 values are in each manifest.
  - Thinking-mode documents use `reasoning_effort="max"` (100), the effort the owner pins.
  - Tools go on the leading system turn; tool results become `<tool_result>` blocks in user turns (`merge_tool_messages`).
- **Official goldens.** `tests/test_input_{1..5}.json` encode to `test_output_{1..5}.txt` exactly, as in `test_encoding.test_examples_encoding_golden_outputs`: **5/5 pass**. This covers the V4.1 spaced DSML tags (`<｜DSML｜ calls>`, `invoke`, `parameter`) and the numeric effort prefix.
- **Token round trip.** For every document, `decode(encode(prompt)) == prompt`.
- **Strict DSML round trip.** Every assistant turn of every tool-calling document is cut out of the rendered prompt and parsed back with the checkpoint's `parse_message_from_completion_text`. The parsed tool calls must equal the source's, in order, with names equal and arguments JSON-normalised. A document that fails is dropped.
  - Result: 0 documents failed the round trip.
  - Rejections were "no tool call in the session" (42 rows) and a first assistant turn longer than the cap (1).
- **Token ids.** `｜DSML｜` is a single special token, id 128825, as are EOS 1, `</think>` 128822, `<think>` 128821, `<｜User｜>` 128803, `<｜Assistant｜>` 128804 and `<｜System｜>` 128799. The s03 head asserts these ids against the tokenizer.
- **Spot check.** A decoded slice row shows `</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="GetChartImgLink">\n<｜DSML｜ parameter name="json" string="false">{...}`, which is the README format.

## 4. Teacher pass on Thor

### 4.1 Where the teacher lives

`~/models/DeepSeek-V4.1-Flash-1017` is read-only, MXFP4 experts and FP8 dense (it is the s03 teacher). Its files are spread over two disks:

| shards | location |
|---|---|
| 1-43, which include all 40 decoder layers (shards 3-42) | symlinks to the Seagate `v41_staging/backbone/` |
| 44-46 (MTP / drafter) | on the NVMe |
| 47-48 (Engram tables, layers 1 and 14) | symlinks to the Seagate `v41_1017_engram/` |

So every pass reads ~7.4 GB per layer, plus two ~94 GB Engram sweeps, from the USB Seagate. Reading the Seagate is allowed; nothing writes to it.

### 4.2 How the layered teacher forward works

This is `ops/s03_saliency.py`, the same machinery that built the 4.98M bank.
- **Layer-major order.** Each unit is its own process and loads one decoder layer, then pushes every corpus row through it. The residual stream (4 hyper-connection copies, bf16, 40,960 B/token) lives in one on-disk array.
- **Crash safety.** A journal, then an accumulator checkpoint, then the apply step; `run` resumes from the ledger.
- **Reclaim.** `drop_caches` runs between units, and the run must get MemAvailable back to ≥100 GiB.
- **Cross-layer attention state.** KV, index keys, top-k and candidates are published per row by their source layer.
- **Units:**
  - `hash`: Engram n-gram hash ids. CPU.
  - `engram L1 / L14`: one sequential sweep of each 384M-row table, gathering the rows the corpus uses. CPU and IO.
  - `embed`, then `layer 0..39`, then `head`. GPU.

**What the existing s03 banks (per pass):**
- `teacher/top32_logprob.npy`, `top32_ids.npy`, `lse.npy`, `nll_next.npy`.
- `routing/L{0..39}_{idx,w}.npy`: top-6 ids and weights for every token, held-out rows included.
- `bank/L*.npz`: REAP/HOPE saliency per bucket, unweighted `x2_in` and g²-carrying `x2_mid` per expert, amax, Super-Expert fmax and HOPE F.

**S1 additions** (only when `V41_S1=<tag>` is set; without it, s03 is byte-for-byte the old behaviour):
- Paths: `$V41_WORK/s1/corpus_<tag>` is read, `$V41_WORK/s1/s03_<tag>` is written, and that directory has its own ledger. The accumulator rows are the manifest's 5 buckets.
- `FFNStats(g2=True)` adds two per-bucket statistics:
  - `x2g_in[B, E, 5120]` = Σ g² x² of the w1|w3 input. This is the **g²-weighted imatrix** the plan asks for, because the expert output is g·f(x).
  - `x2g_mid[B, E, 2304]`, the w2-input statistic per bucket.
  - Per-bucket rows allow the plan's domain re-weighting (tool ×2, multilingual ×2).
  - It is a diagonal imatrix. A full Hessian per expert (5120² per expert) does not fit, so LDLQ stays optional, as §3.2 allows.
- The head also writes:
  - `teacher/special_logprob.npy [T, 9]`: the teacher's log-prob of EOS, `</think>`, `<think>`, `｜DSML｜`, `<｜User｜>`, `<｜System｜>`, `<｜Assistant｜>`, `</` and `<` at every position. Top-32 often misses the stop and DSML tokens.
  - `teacher/entropy.npy`: full-vocab entropy, for the entropy-weighted KL of B8 SYN-4.
- Tests:
  - `ops/tests/test_s1_g2.py` (CPU): `x2g_in` equals a brute-force per-slot computation (max rel diff 0); `Σ_b x2g_mid == x2_mid`; `g2=False` leaves the keys and values unchanged.
  - The existing `ops/tests/test_s03_vectorized.py` still passes.

### 4.3 Driver, gates, disk

**`ops/s1/run_pass.sh <tag>`** runs one pass:
- `hash` and both Engram sweeps run **outside** the GPU lane, under `systemd-run --scope -p MemoryMax=6G`. They use no GPU, so they do not hold the lane for the S0 jobs.
- Then the GPU units go through the lane: `GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh s1-<tag> env V41_S1=<tag> .venv/bin/python ops/s03_saliency.py run --taps none --min-avail-gib 100`.
- Then `ops/s1/validate_pass.py` runs.

**Validation** (`validation.json`; any hard failure stops everything). The checks:
- top-32 log-probs finite, sorted, total mass ≤ 1; lse finite; entropy ≥ 0;
- NLL finite everywhere except each row's last token;
- per-flag and per-bucket NLL, teacher top-1, and the in-top-32 rate;
- P(EOS) where an assistant EOS follows, and P(`｜DSML｜`) inside blocks;
- `special_logprob` agrees with the NLL at EOS positions;
- routing ids in range, weights > 0;
- per layer: experts hit, per-expert count min / p10 / median, the count with ≥5,120 tokens, and the experts most enriched on DSML-block tokens;
- bank shapes;
- coverage against the existing bank.

These gates were written before any pass output existed:

| gate | threshold |
|---|---|
| teacher top-1 on DSML structure tokens | ≥ 0.90 |
| tool name in top-32 | ≥ 0.80 |
| mean P(EOS) at assistant turn ends | ≥ 0.50 |
| overall NLL | in [0.2, 4.0] |
| experts hit per layer | ≥ 256 |

A wrong template would fail the first gate.

**`ops/s1/chain_full.sh`** is running now, detached. It works like this:
- It waits for the slice and continues **only** if the slice's s03 run and its validation both returned 0. The full pass is never started otherwise.
- It then runs `full_a`..`full_e` one at a time.
- Before each pass:
  - no `$V41_WORK/s1/HOLD` file (create it to pause the chain between passes);
  - the Engram restore has finished (`pgrep -f ops/restore_engram_rows.sh`);
  - NVMe avail − (pass tokens × 56 KB × 1.1) ≥ 60 GiB.
- After each pass, `ops/s1/retire_pass.py` runs:
  - it merges the bank into `$V41_WORK/s1/bank` (sum; max for amax and fmax);
  - it deletes the stream, the journals and the state;
  - it hole-punches the Engram rows of non-held-out rows. Held-out rows stay readable at global offsets for `ops/lib/replay.py`.
- Teacher outputs and routing are kept: ~1.3 KB/token, ≈2 GB for everything.
- Failures are appended to `$V41_WORK/s1/STATUS`.

**Disk.** s03 scratch is ~55 KB/token: stream 40,960 B, Engram rows 12,672 B, routing 960 B, teacher ~340 B, plus attention state.
- The Engram restore is filling the NVMe: 101 of ~189 GiB at 17:16, 171 GiB free. When it finishes, about 83 GiB will be free.
- With the 60 GiB floor, one pass can use ~20 GiB, i.e. ≤~330k tokens. Hence 5 passes, not 1 (a single pass would need ~83 GB).
- A per-pass bank is ~6 GB (float64 [5, 384, 5120] `x2g_in`), so banks are merged after each pass rather than kept.

### 4.4 Thor-hour estimate

Measured unit rates from the earlier s03 runs on this box (logs `ops/logs/s03.log`, `$V41_WORK/dom/s03_*/s03.log`):

| corpus | layer unit | embed | head |
|---|---:|---:|---:|
| 697k tokens | ≈380 s | 158 s | 291 s |
| 1.64M tokens | ≈1,000 s | — | 813 s |

That is ≈0.55-0.61 ms per token per layer, including ≈40-60 s per layer to load a 7.4 GB shard from the Seagate. An uncontended Engram sweep took 1,120-1,780 s per table.

| item | GPU lane | IO outside the lane | wall |
|---|---:|---:|---:|
| 50k slice | ≈1.1-1.3 h (40 × ~100 s + embed/head) | 2 × ~95 min today (sweep contended by the Engram restore: ~60 s per 1 GiB window, 92 windows per table) | ≈4.5 h |
| one full pass (~307k) | ≈2.7-2.9 h (40 × [~50 s load + 307k × 0.58 ms] + ~5 min) | ≈0.6-1.0 h (uncontended sweeps) | ≈3.5-4 h |
| 1.53M as 5 passes | **≈14 h** | ≈3-5 h | **≈18-20 h** after the slice, plus any wait for the restore |

The plan's estimate was ≈11.8 h + 0.4 h (7.85 h/1M, no per-pass overhead). The difference is the 5-pass split forced by disk (40 shard loads and 2 Engram sweeps per pass) and the slice's fixed Engram cost.

Possible savings:
- One multi-corpus Engram sweep for all passes would save ~3 h of IO, but needs ~19 GB of Engram rows on the NVMe at once.
- Renting R2 (8×H200, ~$200-240, plan §7) would do the whole pass in ~8 h.

### 4.5 Coverage (the ≥5,120 criterion)

- **The existing 4.98M bank already covers the criterion** (`$V41_WORK/s03/bank`, valid routed tokens per expert):
  - 99.8% of all 15,360 experts have ≥5,120 tokens;
  - Kish n_eff on gate weights: 99.7%;
  - 99.99% of the top-288 per layer by REAP-sum (worst layer 99.65%);
  - the median over layers of the per-layer p10 is 23k tokens.
- **But that bank has 0 DSML tokens and an unweighted `x2_in`.** The g²-weighted, per-bucket statistic exists only for the S1 tokens (1,398,715 non-held-out tokens).
- **Projection for the S1 pass alone:** scaling the bank's p10 by 1.40/4.93 gives p10 ≈ 6.5k per expert, so ≈90% of experts would reach ≥5,120. That is borderline and must be confirmed from `validation.json` (`coverage_vs_bank`).
- **Fallback (§7):** shrinkage toward the layer statistic with n₀ = 5,120, or a g² re-capture over the old 4.98M corpus. The latter needs another full layered forward (~33 h) because the old stream is gone.

## 5. Files

Code (repo):
- `ops/s1/fetch.py`
- `ops/s1/build_corpus.py`
- `ops/s1/run_pass.sh`
- `ops/s1/validate_pass.py`
- `ops/s1/retire_pass.py`
- `ops/s1/chain_full.sh`
- `ops/s03_saliency.py` (guarded `V41_S1`)
- `ops/lib/hooks.py` (`FFNStats(g2=True)`)
- `ops/tests/test_s1_g2.py`

Data (`$V41_WORK/s1/`):
- `dl/`
- `corpus_dsml50k/`
- `corpus_full_{a..e}/`
- `corpus_summary.json`
- `s03_<tag>/`
- `bank/` (merged)
- `STATUS`
- `old/split3/`: the earlier 3-pass split of the same rows, kept only to show the 5-pass split has the identical token multiset.

Logs (`ops/logs/s1/`):
- `fetch.log`
- `build_full.log`
- `pass_<tag>.log`
- `chain_full.log`
- `s03_dsml50k.log`: the first attempt, which ran the Engram sweep inside the lane. It was stopped by PID after 3 min and resumed outside the lane.

## 6. Status (2026-11-23 17:20 EST)

- **Running:**
  - `ops/s1/run_pass.sh dsml50k`, detached. `hash` is done; the Engram L1 sweep is at window 7 of 92 (~1 window/min). It is followed by the L14 sweep, then the GPU units through the lane as `s1-dsml50k`, then validation.
  - `ops/s1/chain_full.sh`, detached, waiting on the slice's STATUS line.
- **Expected:** slice GPU units start ≈20:20, slice validated ≈21:30-22:00. `full_a` starts once the Engram restore has finished and the disk gate holds. All five passes done ≈ +18-20 h after that.
- **To pause:** `touch ~/models/v41-work/s1/HOLD` takes effect between passes. To stop a running pass, kill it by PID; it resumes from its ledger.
- **Not done in S1 yet:**
  - the L1b eval set (≥2,000 tool-call turns);
  - chosen-K coverage, because K is an S2 decision;
  - any multilingual tool-call transcripts: no licence-clean zh tool-call set was found, so multilingual is text and chat only.

## 7. 1214 corpus (2026-12-14): `$V41_WORK/s1/corpus_x1214`, V41_WORK=`~/models/v41-work/1214`

The 1214 SHIP rebuilds the shipped U312g recipe on deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 1589ebaa, with ONE teacher pass of at most 1,533,566 tokens. Both 1017 saliency banks (old s03 bank, 9 buckets; S1 bank, 5 buckets) are therefore fed by one 14-bucket corpus.

**How it was built.** Builder: `ops/r1214/corpus_x1214.py --scale 0.60 --check-rebuild`, CPU only, 26 s per build. Summary: `$V41_WORK/s1/corpus_summary_x1214.json`. It has two families, recorded in `families` in the manifest and `family` in rows.jsonl:
- **s1**: the S1 recipe of section 2, with buckets prefixed `s1_`.
  - `build_corpus.py` is reused through `V41_SRC`/`V41_WORK`. `$V41_WORK/s1/dl` is a read-only symlink to the same Seagate `dl/`.
  - Bucket targets are 0.60× the 1017 targets.
  - At 0.60× the 127.5k multi-issue SWE session plus one composed session filled `s1_longsession` on their own, so one real SWE run (43,045 tokens) was added. It is the held-out long row, as in 1017.
- **old**: whole rows of the 1017 s02 corpus `$W/corpus`, read-only. That is 7 rows of 8,192 tokens per bucket, and 1 longctx row of 58,789 tokens, evenly spaced over each pool. The vision rows keep their image spans and `valid=0` pad. Image paths point into `$W/corpus/images`.

**Rendering under 1214.**
- The 1214 `encoding.py` renders byte-identical prompt TEXT. What changed is tokenization: `encode_messages` returns a `_Prompt` that carries control-token spans, and `tokenize_prompt` gives control ids only inside those spans.
- Under 1214, `Renderer.encode` tokenizes a `_Prompt` span-aware, with offsets. Every document's ids are asserted equal to `encoding.tokenize_prompt`. The 1017 path is unchanged: `build_corpus.py --only-slice` with the default env still reproduces `corpus_dsml50k` exactly.
- Checks:
  - 1214 official goldens: 5/5.
  - Tokenizer: byte-identical to 1017.
  - Strict DSML round trip: 0 failures.
  - S1 chat documents: 0 of 752 get different ids from the 1017 whole-string encode.
- **Old chat documents.** The s02 pools keep ids only, not messages, so each chat piece was checked two ways:
  - A control-id grammar check: every control id must sit at a template position. Those positions are the only places where the 1214 ids can differ from the 1017 ids.
  - Complete simple chat documents were parsed back, re-rendered by 1214 and compared id for id: **1,256 identical, 0 different**. The other 52 were skipped as parse-ambiguous.
  - **28 pieces DO differ under 1214.** They are OpenCodeReasoning-2, agentic and math traces whose reasoning text contains a literal `<think>`. 1017 encoded it as the control token; 1214 encodes it as plain text. The 16 rows holding them were skipped, so every old row that was kept is the 1214 rendering. Raw-text and image documents are copied as-is: they have no template.

**Parallel slice** (inside `s1_toolcall`):
- Source: nemo tool and agent traces.
- Merge rule: consecutive assistant tool-call turns with only tool results between them. A later call joins only if no argument leaf value appears in an earlier result of the group without already being in the context before the run, and it does not repeat an earlier call.
- Folding: the turns become one assistant turn holding every invoke in one DSML calls block, followed by all the results in call order, then the next assistant turn.
- 12 documents, 42,818 tokens:
  - 9 in the calibration rows (28,761 tokens = 7.9% of the non-slice toolcall tokens; up to 4 invokes per turn);
  - 3 in the held-out slice.
- All 12 parse back with ≥2 invokes.
- Caveat: the rule is lexical. A call that is logically gated (verify, then fetch the profile) but uses only user-given values counts as independent.

**Held out** (never calibrates):
- Every 10th row per bucket; for `s1_longsession`, the shortest row.
- The whole DSML slice from hash stratum 0: 51,231 tokens, 9 rows, including 3 parallel-call documents.
- Total: 19 rows, 157,883 tokens.
- The old buckets have 7 rows each, so the every-10th rule holds none of them out.

| bucket | tokens | rows | held-out tokens | tool calls | DSML-block tokens |
|---|---:|---:|---:|---:|---:|
| general | 57,344 | 7 | 0 | 0 | 0 |
| multilingual | 57,344 | 7 | 0 | 0 | 0 |
| agentic | 57,344 | 7 | 0 | 0 | 0 |
| code | 57,344 | 7 | 0 | 0 | 0 |
| vision | 57,344 | 7 | 0 | 0 | 0 |
| math | 57,344 | 7 | 0 | 0 | 0 |
| science | 57,344 | 7 | 0 | 0 | 0 |
| finance | 57,344 | 7 | 0 | 0 | 0 |
| longctx | 58,789 | 1 | 0 | 0 | 0 |
| s1_toolcall | 412,601 | 68 | 82,203 (incl. slice 51,231) | 258 | 17,867 |
| s1_multilingual | 244,752 | 30 | 24,576 | 0 | 0 |
| s1_longsession | 224,853 | 3 | 43,045 | 270 | 40,142 |
| s1_knowledge | 90,723 | 12 | 8,059 | 0 | 0 |
| s1_general | 30,420 | 4 | 0 | 0 | 0 |
| **total** | **1,520,890** | **174** | **157,883** | **528** | **58,009** |

- Family totals: old 517,541 tokens, s1 1,003,349 tokens.
- Calibration tokens (not held out): 1,363,007.
- DSML: tool-calling documents are 41.9% of tokens; DSML call blocks are 3.8%; there are 4,966 `｜DSML｜` tokens and 38,243 decision tokens.
- Deterministic: a second build is byte-identical in every file (`rebuild_check.json`).

**After the pass.**
1. `ops/s1/retire_pass.py x1214` merges into `$V41_WORK/s1/bank_x1214`, because the manifest has `families`; 1017 corpora still merge into `s1/bank`. It keeps `teacher/` and `routing/`.
2. `ops/r1214/split_bank.py` writes `$V41_WORK/s03/bank` (9 old buckets) and `$V41_WORK/s1/bank` (5 S1 buckets, prefix dropped) plus `merged.json`, so `ops/s5/solver.py` reads them unchanged with `V41_WORK=$W/1214`.
   - Keys that have a bucket axis are split exactly: `sum` / `sq` / `cnt` / `nrm` / `nsq` / `gat` / `gsq` / `x2g_in` / `x2g_mid`.
   - All other keys are whole-pass values and are copied into both banks:
     - The max keys are exact.
     - `osum` / `x2_*` / `n_tok` are self-consistent per bank. `s5/quant.py` sums the two `n_tok`, so it double-counts the shrinkage n; this is noted in `split.json`.

**Validation.** `ops/s1/validate_pass.py` now scores only positions whose next token is a valid text token; for all-text corpora this changes nothing. `ops/r1214/corpus_selftest.py` runs a synthetic 14-bucket pass through validate, retire and split: PASS.

**G-KL rows.** `$W/1214/gates/gkl_rows.json` holds 16 held-out rows, 120,506 scored tokens:
- 11 `s1_toolcall` rows, including 2 rows with the 3 parallel-call documents, and the real SWE code-agent row 91;
- 3 `s1_multilingual` rows;
- 1 `s1_knowledge` row;
- the `s1_longsession` row 152, scored on positions [0, 16384) only.

There is no general-text or math row, because neither family holds one out.
