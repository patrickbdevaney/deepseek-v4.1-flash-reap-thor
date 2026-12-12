# How U312 was made

The recipe behind the U312 build of DeepSeek-V4.1-Flash-1017 for one 128 GB Jetson AGX Thor: what was done, how each
choice was tested, and what did not work. Numbers are measured on the Thor and copied from the report named beside
them. `kl32` is the KL divergence from the unpruned model over its top-32 tokens; lower is closer.

**Status: v1.1, 2026-12-12.** v1.1 ships the U312 build with the GPTQ overlay ("U312g"). Every experiment that could
have changed it for v1.1 has ended; none passed (section 7). Open work is in section 8.

## 1. The problem and the plan

The model has 384 routed experts in each of 40 layers, plus 203 GB of Engram (n-gram lookup) tables. The Thor has
about 117 GiB usable. U312 closes that gap with three moves:

1. **Engram goes to NVMe.** Each token needs only a few rows, read directly from disk (p95 1.2 ms per token with a
   0.5 GB/s background stream).
2. **Prune lightly.** Keep 312 of 384 experts per layer (81%).
3. **Quantize hard.** The kept experts average 1.767 bits per weight, 90.9 GiB in total.

The weights that are read on every token (attention, the sparse indexer, the shared expert) are handled separately:
they set the decode speed, so they go into a 3.42 GiB NVFP4 overlay.

## 2. Calibration

- **Corpus.** Five passes of the unpruned model over general, code, math, science, finance, agentic, multilingual,
  tool-call, long-session and knowledge text. Sources are permissively licensed and pinned to a revision. Evaluation
  sets are excluded (`docs/S1_DATA.md`).
- **Tool calls stay in.** The calibration for the earlier A192 build had stripped them.
- **Held-out rows** are scored by the unpruned model but never enter a calibration statistic.
- **One pass was not enough.** Going from pass a to a+b changed 4.1% of the top-288 experts per layer (limit: 2%), and
  only 71.3% of kept experts had 5,120 or more effective tokens (target: 90%). So passes c, d and e ran before selection.

## 3. Choosing which experts to keep

1. **Measure saliency.** Record each expert's routing mass and output norm, per domain.
2. **Solve for an allocation** at 256, 288 and 312 experts per layer, under two limits: total expert bytes at or below
   97,564,262,400, and predicted loss in every domain no worse than A192. With the super-experts protected, about 312
   per layer is the most that fits.
3. **Choose by measurement.** The solver's cheap proxy preferred 288. Replaying the candidates on held-out rows gave
   kl32 0.6652 (U256), 0.6706 (U288) and 0.6482 (U312). U312 had the lowest kl32, and the registered rule picks the
   larger build on a tie (it tied with U256).
4. **Confirm against A192** on the real engine, 23 rows: kl32 0.718 against 1.026, d −0.308 [−0.472, −0.170]
   (`docs/S5_H2H.md`).

## 4. Quantization

| Format | Expert slots | Used for |
|---|---:|---|
| IQ1_M (1.75 bpw) | 12,359 | The bulk |
| MXFP4, source bytes unchanged | 77 | Super-experts with outsized activations |
| IQ2_XXS / IQ2_XS | 27 / 13 | Sensitive experts |
| Q3_K | 4 | The most sensitive |

- IQ1_M here is ggml's format bit for bit. The IQ2 grids are re-fitted so that every table entry is an exact E4M3
  value, which lets the CUDA kernel use it directly (`docs/D2_KERNEL.md`).
- **The dense overlay is rounded with GPTQ** using the unpruned model's activations. Format, bytes and kernels are the
  same as plain rounding. On 69 held-out rows kl32 fell from 0.4901 to 0.4730, d −0.0172 [−0.0244, −0.0103], at 25.08
  tok/s against 25.16 (`docs/levers/LEVER1_RESULT.md`).

## 5. Runtime

- **CUDA engine (`cuda/`).** Custom expert kernels for the mixed formats, direct NVMe Engram reads, the model's own
  FP4 KV format, speculative decoding with the model's own draft layers, and a prefix cache. Every kernel change must
  reproduce the same greedy tokens.
- **Sampling temperature.** The build is slightly overconfident. Dividing logits by 1.04 lowers held-out kl32 by 0.015
  [0.006, 0.025], so the server does this by default when sampling. Greedy output is unchanged
  (`docs/levers/GATE0_RESULT.md`).
- **GGUF.** The same build for llama.cpp, on our fork. It passed its check against the CUDA engine: kl32 0.7648 against
  0.7824 on 12 rows. Our first attempt failed that check because of a bug in our CUDA patch. The bug dropped some
  experts' outputs, and one tool call degenerated into a single repeated character.

| Single stream on Thor | Decode | With speculation | Prefill |
|---|---:|---:|---:|
| CUDA engine, 8k context | 24.9 tok/s | 29.0 tok/s | 324 tok/s |
| CUDA engine, 200k context | 23.4 tok/s | 28.0 tok/s | 360 tok/s |
| GGUF, llama-bench | 9.0 tok/s | not measured | 114 tok/s |
| GGUF, llama-server, one 32k prompt | | | 44.3 tok/s |

## 6. How choices were tested

- **Rules first.** Each gate's rule is written in the project log before its data exists. Later amendments are dated
  and explained, and any made after seeing data are marked as such.
- **Paired comparisons.** Both arms score the same rows. Confidence intervals resample whole rows, because tokens
  within a row are not independent.
- **Three levels.** Closeness to the unpruned model on 69 text rows (L1), the same on tool-call tokens (L1b), and
  free-running answers on 21 suites (L2).

| | U312 | A192 |
|---|---:|---:|
| L1 kl32 / top-1 agreement | **0.490 / 0.793** | 0.764 / 0.743 |
| L1b kl32 / top-1, tool-call tokens | **0.0649 / 0.9447** | 0.1469 / 0.9198 |
| L2 domain pass rate | **0.460** | 0.407 |
| L2 guard pass rate | **0.816** | 0.744 |
| L2 answers truncated (lower is better) | 0.163 | **0.116** |

S10 scored U312 with the plainly rounded overlay. The shipped GPTQ overlay scores 0.475 on the domain pool, not
significantly different from 0.460 (p 0.10).

## 7. What did not work

Each row failed a rule that was registered before its data, or was stopped before it ran.

| Tried | Result |
|---|---|
| 206 experts per layer, mostly Q2_K | Better than A192 overall, but worse in five domains. Failed its gate |
| FP8 attention | Cut decode from about 25 to 20.2 tok/s. Failed on speed |
| Matching router frequencies to the unpruned model (lever 2) | Routing moved closer; kl32 did not (d −0.0004 [−0.0041, +0.0034]) |
| Re-allocating the 44 upgraded expert slots | No gain (d +0.0004 [−0.0032, +0.0039]); four domains got worse |
| Swapping three experts to protect flagged topics (lever 2b) | No gain on 69 rows (d −0.0004 [−0.0015, +0.0005]); finance got worse (d +0.0007 [+0.0001, +0.0014]) (`docs/levers/LEVER2B_RESULT.md`) |
| Training the norm gains to stop loops (lever 3) | Loops on 150 Rust items fell from 27 to 2, and pass@1 was 0.160 against 0.127, not significant (p 0.36). kl32 on 12 rows was not shown to improve: d +0.027 [−0.121, +0.186]. Not shipped (`docs/screens/L3c.md`) |
| Detecting loops and redrawing (A1) | Loops on the eight gate suites fell from 136 to 118; the gate required half. Rust pass@1 unchanged (19 of 150 both ways). Not shipped (`docs/A1_GATE.md`) |
| GPTQ rounding for the IQ1_M experts (G1M) | kl32 +0.021 [−0.141, +0.164] and teacher top-1 −0.025 on 12 rows; the rule allowed a top-1 drop of at most 0.005. Not shipped (`docs/screens/G1M.md`, records in `docs/levers/g1m_records/`) |
| Learned rounding (GSQ) for the IQ1_M experts | Skipped. Too slow: about 471 h for all 40 layers (extrapolated from part of one layer) against a 96 h limit. Quality not measured |
| Batching four requests in the engine (step 6) | 1.63× throughput (41.8 against 25.6 tok/s), identical greedy and sampled tokens across rows, mid-run admission works. The sampled-head accuracy check (B-4) failed: total variation up to 2.8×10⁻⁸ against a limit of 2×10⁻⁹, over 8,091 rows. The same counters appear without batching, so the error is in the existing sampler head, not in batching. `--slots` is not shipped |
| The DSpark drafter on the GGUF build (P2) | Speed passed: median 1.32× over plain decoding on 12 prompts, 74% of drafted tokens accepted. Memory failed: with the drafter and the vision projector loaded at 16k context, free memory fell to 2.82 GiB, below the 3 GiB limit. The GGUF card lists the drafter as optional, not as the default |

## 8. Known limits and open work

- **Looping in long code generation** is the main regression. KernelBench falls from 0.32 (A192) to 0.18. It
  measured 0.10 with the shipped overlay, not significantly different from 0.18 (p 0.08). Neither repair attempt
  (lever 3, A1) passed its gate.
- **Pruning still costs something everywhere.** Putting all 384 experts back, at the same IQ1_M precision, lowers kl32
  in all 135 subdomains tested, by 0.116 on average. Code loses most (0.215). That version does not fit in memory, so
  this is a ceiling and not a build option.
- **Next engine (v1.2): load pruned experts on demand.** A replay that keeps U312 resident and pulls the other 72
  experts per layer into a 16-slot cache per layer (fetched one token late) closes 0.925 [0.897, 0.960] of the kl32
  gap between U312 and all 384 experts (`docs/levers/C2A_RESULT.md`). It needs about 4 fetches and 31.6 MB of
  NVMe reads per token, about 16.6 ms per token at the drive's measured 1.9 GB/s (an estimate; the fetch path is
  not built or timed in the engine yet). It is not in v1.1.
- **GGUF build.** It decodes at 9.0 tok/s against the CUDA engine's 24.9. The drafter is optional because of its
  memory margin (section 7). Image input passed its check (12 of 12). Loops on 60 code items were within the
  registered margin of the CUDA engine (7 against 11).
- **No claim yet against the unpruned model or other models on standard benchmarks.** That run is pre-registered
  (`docs/eval/PROTOCOL_V2.md`) and is deferred until after v1.1. The 764-subdomain coverage panel is built but not
  yet scored.
- **A close peer.** ISTA-DASLab released a GGUF of the same base model (`ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF`),
  pruned to half its experts and calibrated on code and agentic data. It runs on upstream llama.cpp and decodes
  faster on the Thor (llama-bench 14.4 against 9.0 tok/s; its Engram rows were served from RAM in that run, so this
  favours it). On our 12 held-out rows U312 is closer to the unpruned model (kl32 0.78 against 1.76), as it is
  in 130 of 135 coverage subdomains (`docs/h2h/H2H_ISTA.md`). These panels come from our own corpus, not from its
  target workload, and no task-level comparison (for example SWE-bench) has been run. The two releases make
  different trade-offs; neither result is a general verdict.

## 9. Where things are

| Stage | Code |
|---|---|
| Calibration corpus and passes | `ops/s1/`, `ops/s03_saliency.py` |
| Allocation solver and build | `ops/s5/`, `ops/d2/` |
| Dense overlay and levers | `ops/s07_quant.py`, `ops/lib/gptq.py`, `ops/levers/` |
| Evaluation | `ops/s10_eval.py`, `ops/eval/` |
| Engine | `cuda/` |
| GGUF | `ops/gguf/` |

Full results index: `docs/RESULTS.md`.
