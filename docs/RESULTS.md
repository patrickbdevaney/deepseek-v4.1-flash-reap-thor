# Results index: DeepSeek-V4.1-Flash-1017 U312 on Jetson AGX Thor

Index of measured results. Kept current by the supervisor each time a report lands. Last updated 2026-12-09.

Every number is copied verbatim from the cited report. Nothing here is recomputed. "(estimate)" marks a number the
source itself calls an estimate. "n/a" means the source gives no CI or spread. SPRINT_LOG rows cite the log timestamp.
`~/v41-s5/docs/...` is the s5-build checkout's docs directory, as cited by the in-repo reports.

## 1. Builds glossary

| Build / arm | Definition (as the docs define it) | Source |
|---|---|---|
| A192 | Earlier published REAP-192 Thor build: 192 of 384 experts per layer, ~2.85 bpw; its eval files are `A192p.e2` | docs/S10_WRITEUP.md, docs/U312_ARCHITECTURE.md |
| FA206 | F-A build: K206 uniform Q2_K (one L39 w2 Q3_K upgrade), keep-set @87f548e9 | docs/FA_RESULTS.md |
| U256 / U288 / U312 (S2-lite arms) | Solver arms keeping 256 / 288 / 312 experts per layer under the 97,564,262,400 B cap | docs/S2LITE_RESULTS.md, docs/U312_ARCHITECTURE.md |
| KU312 | The U312 expert layer files: 312/384 experts per layer, 12,480 slots (12,359 IQ1_M, 77 MXFP4 bit-exact, 27 IQ2_XXS, 13 IQ2_XS, 4 Q3_K), 1.767 bpw | docs/U312_ARCHITECTURE.md §4.2 |
| U312 | KU312 + full NVFP4 dense overlay (RTN, `overlay_nvfp4/`), the build scored in S10 | docs/S10_WRITEUP.md |
| U312g | KU312 + GPTQ-rounded NVFP4 overlay (`overlay_nvfp4_gptq/`); lever 1, shipped config since 2026-12-03 | docs/levers/LEVER1_RESULT.md, docs/U312_ARCHITECTURE.md §4.3 |
| U2a | Lever 2 arm 2a: KU312_2a (byte-neutral re-allocation of the 44 upgrade slots) + GPTQ overlay | docs/levers/LEVER2_PLAN.md, SPRINT_LOG 2026-12-03 17:12 |
| U2b | Lever 2 arm 2b: KU312_2b (3 expert swaps: L13 148→188, L14 358→297, L18 72→46, swap-only) + GPTQ overlay | docs/levers/LEVER2_PLAN.md, SPRINT_LOG 2026-12-06 06:03 |

## 2. S10 fidelity (U312 vs A192 vs FA206)

Plan: `~/v41-s5/docs/S10_EVAL_PLAN.md` (registered 2026-11-27). L1/L1b are teacher-forced kl32 to the unpruned
teacher (lower = closer); L2 is free-running chat, greedy, max_tokens 4,096. d = U312 − other.

### 2.1 L1 (69 held-out text rows, 521,895 tokens)

| Result | Build/arm | Number | CI / spread | Date | Source |
|---|---|---|---|---|---|
| kl32 / top-1 | U312 | 0.490 / 0.793 | n/a | 2026-11-28 | docs/S10_WRITEUP.md (from `~/v41-s5/docs/S10_L1.md`) |
| kl32 / top-1 | A192 | 0.764 / 0.743 | n/a | 2026-11-28 | docs/S10_WRITEUP.md |
| kl32 / top-1 | FA206 | 0.648 / 0.755 | n/a | 2026-11-28 | docs/S10_WRITEUP.md |
| d kl32 (U312 − A192) | U312 vs A192 | −0.274 | [−0.371, −0.186] 95% row-cluster | 2026-11-28 | docs/S10_WRITEUP.md |
| d kl32 (U312 − FA206) | U312 vs FA206 | −0.158 | [−0.213, −0.105] 95% row-cluster | 2026-11-28 | docs/S10_WRITEUP.md |

### 2.2 L1b (tool-call decision tokens; 130 rows, 2,122 held-out tool calls, 949,535 scored tokens; FA206 not scored)

| Result | Build/arm | Number | CI / spread | Date | Source |
|---|---|---|---|---|---|
| Achievable held-out calls in 24 h teacher cap (density probe) | panel | 3,256 | n/a (prefix token counts are an estimate) | 2026-11-30 | docs/S10_L1B_DENSITY.md |
| decision tokens kl32 / top-1 (n 38,561) | U312 / A192 | 0.0649 / 0.9447 vs 0.1469 / 0.9198 | d −0.0820 [−0.1102, −0.0527] | 2026-12-02 | docs/S10_L1B.md |
| tool name (n 8,374) | U312 / A192 | 0.0012 / 0.9989 vs 0.0033 / 0.9983 | d −0.0021 [−0.0041, −0.0007] | 2026-12-02 | docs/S10_L1B.md |
| argument key (n 4,521) | U312 / A192 | 0.0117 / 0.9925 vs 0.0185 / 0.9923 | d −0.0068 [−0.0110, −0.0031] | 2026-12-02 | docs/S10_L1B.md |
| argument value (n 23,730) | U312 / A192 | 0.1022 / 0.9122 vs 0.2328 / 0.8721 | d −0.1306 [−0.1644, −0.0893] | 2026-12-02 | docs/S10_L1B.md |
| end of call (n 1,936) | U312 / A192 | 0.0065 / 0.9979 vs 0.0139 / 0.9959 | d −0.0074 [−0.0131, −0.0025] | 2026-12-02 | docs/S10_L1B.md |
| all scored tokens (informational) | U312 / A192 | 0.7529 / 0.7900 vs 0.9322 / 0.7701 | d −0.1793 [−0.1905, −0.1691] | 2026-12-02 | docs/S10_L1B.md |

### 2.3 L2 (21 suites, 2,472 prompts per arm; pooled domain n 1,922 binary, guard n 250)

| Result | Build/arm | Number | CI / spread | Date | Source |
|---|---|---|---|---|---|
| pooled domain pass | U312 / A192 / FA206 | 0.460 / 0.407 / 0.411 | McNemar p: vs A192 8.42e-08; vs FA206 1.3e-06 | 2026-11-30 | docs/S10_L2_STATS.md |
| pooled domain pass | FA206 vs A192 | 0.411 vs 0.407 | McNemar p 0.728 | 2026-11-30 | docs/S10_L2_STATS.md |
| pooled guard pass | U312 / A192 / FA206 | 0.816 / 0.744 / 0.780 | McNemar p: U312 vs A192 0.00643; U312 vs FA206 0.222; FA206 vs A192 0.136 | 2026-11-30 | docs/S10_L2_STATS.md |
| mlsys.kernelbench_l1 pass (only suite where U312 is significantly worse) | U312 vs A192 | 0.180 vs 0.320 | p 0.00434, q 0.017 | 2026-11-30 | docs/S10_L2_STATS.md |
| pooled domain truncation rate | U312 / A192 / FA206 | 0.202 / 0.138 / 0.184 | n/a | 2026-11-30 | docs/S10_L2_STATS.md |
| truncated / 2,464 items (rate), repetitive-tail loops | A192 | 287 (0.116), 94 loops | n/a | 2026-11-30 | docs/S10_L2_LOOPS.md |
| truncated / 2,464 items (rate), repetitive-tail loops | U312 | 402 (0.163), 212 loops | n/a | 2026-11-30 | docs/S10_L2_LOOPS.md |
| truncated / 2,464 items (rate), repetitive-tail loops | FA206 | 382 (0.155), 144 loops | n/a | 2026-11-30 | docs/S10_L2_LOOPS.md |
| code-gen trunc / loop (882 items) | A192 / U312 / FA206 | 100/40, 270/155, 144/77 | n/a | 2026-11-30 | docs/S10_L2.md |
| non-code trunc / loop (1,582 items) | A192 / U312 / FA206 | 187/54, 132/57, 238/67 | n/a | 2026-11-30 | docs/S10_L2.md |
| S10 recommendation (registered rule 2026-11-27) | U312 | U312 recommended over FA206 | n/a | 2026-12-02 | docs/S10_WRITEUP.md |

### 2.4 L2-U312g (informational, no gate)

| Result | Build/arm | Number | CI / spread | Date | Source |
|---|---|---|---|---|---|
| pooled domain pass | U312g vs U312 | 0.475 vs 0.460 | McNemar p 0.103 | 2026-12-05 | docs/S10_L2_STATS_U312g.md |
| pooled domain pass | U312g vs A192 | 0.475 vs 0.407 | McNemar p 1.27e-10 | 2026-12-05 | docs/S10_L2_STATS_U312g.md |
| pooled guard pass | U312g vs U312 / vs A192 | 0.816 vs 0.816 / vs 0.744 | p 1 / p 0.0051 | 2026-12-05 | docs/S10_L2_STATS_U312g.md |
| pooled domain truncation rate | U312g / U312 / A192 | 0.196 / 0.202 / 0.138 | n/a | 2026-12-05 | docs/S10_L2_STATS_U312g.md |
| mlsys.kernelbench_l1 pass | U312g vs U312 | 0.100 vs 0.180 | p 0.0768, q 0.189 | 2026-12-05 | docs/S10_L2_STATS_U312g.md |
| mlsys.kernelbench_l1 pass | U312g vs A192 | 0.100 vs 0.320 | p 2.74e-05, q 0.000259 | 2026-12-05 | docs/S10_L2_STATS_U312g.md |
| truncated / 2,464 items (rate), loops | U312g | 394 (0.160), 173 loops | n/a | 2026-12-05 | docs/S10_L2_LOOPS_U312g.md |

### 2.5 Earlier selection gates (feed into the U312 choice)

| Result | Build/arm | Number | CI / spread | Date | Source |
|---|---|---|---|---|---|
| S2-lite overall kl32 / top-1 (162,087 tokens, 25 rows) | FA / U256 / U288 / U312 | 0.8073 / 0.7318; 0.6652 / 0.7693; 0.6706 / 0.7679; 0.6482 / 0.7698 | U312 d vs FA −0.1591 [−0.2397, −0.0881] | 2026-11-26 | docs/S2LITE_RESULTS.md |
| S2-lite pick | U312 | U312 (ties ['U256']) | n/a | 2026-11-26 | docs/S2LITE_RESULTS.md |
| F-A L1 overall kl32 (287,864 tokens, 42 rows) | FA206 vs A192 | 0.6643 vs 0.8078 | d −0.1435 [−0.2349, −0.0678] | 2026-11-25 | docs/FA_RESULTS.md |
| F-A gate verdict | FA206 | FAIL (buckets worse beyond CI: code, finance, general, math, science) | n/a | 2026-11-25 | docs/FA_RESULTS.md |

## 3. Quality levers

| Result | Build/arm | Number | CI / spread | Date | Source |
|---|---|---|---|---|---|
| Lever 1 verdict (GPTQ NVFP4 overlay) | U312g vs U312 | PASS, shipped | n/a | 2026-12-03 | docs/levers/LEVER1_RESULT.md |
| Lever 1 overall kl32 (69 rows) | U312 → U312g | 0.4901 → 0.4730 | d −0.0172 [−0.0244, −0.0103] | 2026-12-03 | docs/levers/LEVER1_RESULT.md |
| Lever 1 8k AR | U312g vs U312 | 25.082722157704634 vs 25.16128497344987 tok/s | n/a (floor 24.0) | 2026-12-03 | docs/levers/LEVER1_RESULT.md |
| Lever 2 budget: min MemAvailable, 200k spec K=3 | U312g | 4.35 GiB → B_max 0.35 GiB (byte-neutral) | n/a | 2026-12-03 | docs/levers/LEVER2_PLAN.md |
| Lever 2a verdict | U2a vs U312g | FAIL | n/a | 2026-12-04 | docs/levers/LEVER2_RESULT.md |
| Lever 2a overall kl32 | U312g → U2a | 0.4730 → 0.4734 | d +0.0004 [−0.0032, +0.0039] | 2026-12-04 | docs/levers/LEVER2_RESULT.md |
| Lever 2a buckets significantly worse | U2a | finance, s1_knowledge, s1_multilingual, science | per-bucket CIs in source | 2026-12-04 | docs/levers/LEVER2_RESULT.md |
| Lever 2a 8k AR | U2a vs U312g | 25.062236694919772 vs 25.153576375047493 tok/s | n/a (floor 24.0) | 2026-12-04 | docs/levers/LEVER2_RESULT.md |
| Lever 2a expert bytes | U2a vs control | 97,563,156,480 vs 97,564,262,400 | n/a | 2026-12-04 | docs/levers/LEVER2_RESULT.md |
| Lever 2b verdict | U2b vs U312g | FAIL: d −0.0004, finance significantly worse | [−0.0015, +0.0005] | 2026-12-06 | docs/levers/LEVER2B_RESULT.md |
| Lever 2b selection | U2b | 3 swaps, leftover 0 B → swap-only, C2 skipped | n/a | 2026-12-06 06:01 | docs/levers/LEVER2_PLAN.md |
| Lever 2b 8k AR (already measured) | U2b (KU312L2b_c8k_ar) | 25.10 tok/s mean; prefill ~326 tok/s | min 25.03, max 25.14 (3 runs) | 2026-12-06 16:21 | docs/SPRINT_LOG.md |
| Lever 3 Gate-0 check 1 (torch forward memory) | U312g torch replay | PASS: peak alloc 32.4 GiB, peak reserved 33.0 GiB | n/a | 2026-12-06 | docs/levers/LEVER3_PLAN.md |
| Lever 3 Gate-0 check 2 (fidelity to engine, cov_d r0 / r1) | U312g torch vs engine | 0.4141 vs 0.4174 (d −0.0033); 0.3706 vs 0.3717 (d −0.0012): PASS | tol 0.01 | 2026-12-06 | docs/levers/LEVER3_PLAN.md |
| Lever 3 Gate-0 check 3 (step time × budget) | U312g | ~25 min per 16k-token step, ~0.9M tokens in 24 h (estimate); skip-mode timing run queued | n/a | 2026-12-06 | docs/levers/LEVER3_PLAN.md, SPRINT_LOG 2026-12-06 08:17 |
| Lever 3 Gate-0 check 4 (NVMe) | — | status only, no verdict yet | n/a | 2026-12-06 06:07 | docs/SPRINT_LOG.md |
| Lever 3 Gate-0 check 5 (teacher availability) | — | OK | n/a | 2026-12-06 06:07 | docs/SPRINT_LOG.md |
| Lever 3 screen (norm gains): kl32, 12 rows | L3c vs U312g | FAIL: 0.8091 vs 0.7824, d +0.0268 | [−0.1214, +0.1864] | 2026-12-08 | docs/SPRINT_LOG.md |
| Lever 3 screen: loops / truncated, 150 Rust items | L3c vs U312g | 2 vs 27 / 3 vs 34 | loops exact McNemar p 6.0e-08 | 2026-12-08 | docs/SPRINT_LOG.md |
| Lever 3 screen: Rust pass@1, rescored (reported) | L3c vs U312g | 0.160 vs 0.127 | p 0.359 | 2026-12-08 | docs/SPRINT_LOG.md |
| A1 loop guard (detect + redraw) | U312g + guard vs U312g | FAIL: loops 136 → 118 (needed half) | n/a | 2026-12-08 | docs/A1_GATE.md |
| Gate 0 coverage kl32: all 384 experts at IQ1_M (not buildable on Thor) | U384r vs U312r | 0.3687 vs 0.4845, d −0.1158 | [−0.1307, −0.1021] | 2026-12-09 | docs/levers/GATE0_RESULT.md |
| Gate 0 subdomain-mean gap (135 subdomains) | U312r − U384r | +0.1162; build_wave_c = true | [+0.1111, +0.1222] | 2026-12-09 | docs/levers/GATE0_RESULT.md |
| TempQuant T* = 1.04: held-out kl32 | U312r at 1.04 vs 1.00 | d −0.01527, ships as sampling default | [−0.02473, −0.00622] | 2026-12-09 | docs/levers/GATE0_RESULT.md |

## 4. Knowledge coverage (queue item a)

Rule registered 2026-12-04 12:18 (SPRINT_LOG). m = teacher top-6 routing weight on experts U312 dropped; k = token-mean
kl32 of U312g vs teacher, doc-bootstrap 95% CI. 135 panel subdomains.

| Result | Build/arm | Number | CI / spread | Date | Source |
|---|---|---|---|---|---|
| m fences | KU312 keep set | median 0.0662, Q3 0.1091, IQR 0.0594, Q3+3IQR 0.2874, 2 x median 0.1323 | n/a | 2026-12-06 | docs/COVERAGE_RESULT.md |
| k fences | U312g | median 0.4725, Q3 0.5319, Q3+1.5IQR 0.7278, Q3+3IQR 0.9237 | n/a | 2026-12-06 | docs/COVERAGE_RESULT.md |
| Flag (a) router dependence: code:CSS | U312g | m 0.3819, k 0.6337 | k [0.5444, 0.7180] | 2026-12-06 | docs/COVERAGE_RESULT.md |
| Flag (b) fidelity: lang:zul_Latn | U312g | m 0.0500, k 1.1851 | k [1.1457, 1.2135] | 2026-12-06 | docs/COVERAGE_RESULT.md |
| Family median / max m | github_code; hdl; essential_web; fw2 | 0.1901 / 0.3819; 0.2048 / 0.2496; 0.0604 / 0.1113; 0.0477 / 0.1418 | n/a | 2026-12-06 | docs/COVERAGE_RESULT.md |

## 5. Speed and memory (single stream, Thor, seqmax 524288 unless noted)

| Result | Build/arm | Number | CI / spread | Date | Source |
|---|---|---|---|---|---|
| 8k AR decode | U312 (KU312, s5-build engine) | 24.91 tok/s | min 24.56 | 2026-11-26 16:34 | docs/SPRINT_LOG.md |
| 8k spec K=3 decode | U312 | 29.04 tok/s (ids md5 == AR) | n/a | 2026-11-26 16:34 | docs/SPRINT_LOG.md |
| 200k AR decode; 200k prefill | U312 | 23.35 tok/s; 360 tok/s | n/a | 2026-11-26 16:34 | docs/SPRINT_LOG.md |
| 200k spec K=3 decode | U312 | 28.03 tok/s (ids md5 == AR) | n/a | 2026-11-26 17:11 | docs/SPRINT_LOG.md |
| Memory floors, 8k/200k | U312 | AR ~9-13 GiB, spec ~5.5 GiB MemAvailable | n/a | 2026-11-26 16:34 | docs/SPRINT_LOG.md |
| 8k prefill | U312 | 324 tok/s (vs ~556 for K-quant builds) | n/a | 2026-11-27 11:39 | docs/SPRINT_LOG.md, docs/S10_WRITEUP.md |
| 200k AR: prefill, decode, min MemAvailable | U312g (engine ef6c59cd975d) | 357.4-358.2 tok/s; 23.37 tok/s; 10.70 GiB | decode 23.29-23.45 (3 runs) | 2026-12-03 16:52 | docs/SPRINT_LOG.md |
| 200k spec K=3: prefill, decode, min MemAvailable | U312g | 359.2 tok/s; 28.15 tok/s; 4.35 GiB (drafter 7.39 GiB) | decode 27.84-28.47 | 2026-12-03 16:52 | docs/SPRINT_LOG.md |
| 460k AR: decode, prefill | U312g | 21.57 tok/s; 1,446.8 s (~318 tok/s, computed in source) | n/a (1 run) | 2026-12-05 19:40 | docs/SPRINT_LOG.md |
| 460k spec K=3: decode, prefill, min MemAvailable | U312g | 24.68 tok/s; 1,450.0 s (~317 tok/s); 4.31 GiB (AR arm 12.04 GiB) | n/a (1 run) | 2026-12-05 20:38 | docs/SPRINT_LOG.md |
| 8k AR decode | U2b | 25.10 tok/s | min 25.03, max 25.14 | 2026-12-06 16:21 | docs/SPRINT_LOG.md |
| S7 FP8 attention (gate FAIL on speed): 8k AR / 200k AR | U312 + FP8 attention | 20.21 / 19.04 tok/s | n/a | 2026-11-27 02:28 | docs/SPRINT_LOG.md |
| FA206 G3: 8k AR / 8k spec / 200k AR / 200k spec | FA206 | 25.67 / 34.32 / 23.86 / 31.72 tok/s | 25.64-25.68 / 34.27-34.36 / 23.71-24.10 / 31.54-31.91 | 2026-11-25 | docs/FA_RESULTS.md |
| A192 control: 8k AR / 8k spec | A192 | 25.02 / 32.81 tok/s | 24.99-25.04 / 32.07-33.25 | 2026-11-25 | docs/FA_RESULTS.md |
| Resident memory ledger | U312 | experts 90.9 GiB; overlay 3.42 GiB; disk 111.75 GiB; 10.5 GiB MemAvailable with engine resident (12-03) | n/a | 2026-12-03 | docs/U312_ARCHITECTURE.md §4.4 |
| Engram NVMe lookup p95 | U312 | 1.2 ms per token (0.5 GB/s background stream) | n/a | 2026-12-03 | docs/U312_ARCHITECTURE.md §2 |
| 1M-context gate (prefill 65,536 at seqmax 1,048,576): decode, engine state | U312g | PASS: 23.38 tok/s; 1.83 GiB | n/a | 2026-12-06 | docs/SPRINT_LOG.md |
| Batching, 4 streams (step 6) | U312g | FAIL on B-4 only: TV max 2.84e-8 vs limit 2e-9; throughput 1.634x (41.78 vs 25.56 tok/s); not shipped | n/a | 2026-12-09 | docs/SPRINT_LOG.md |
| GGUF validation, 12 rows: kl32 / top-1 | GGUF vs engine U312g | PASS: 0.7648 / 0.7339 vs 0.7824 / 0.7327 | d kl32 −0.0176 [−0.0337, −0.0050] | 2026-12-09 | docs/SPRINT_LOG.md |
| GGUF speed (llama-bench, after the fix) | GGUF | pp512 114.0, pp2048 114.0, tg128 9.0 tok/s | ±1.1, ±0.4, ±0.0 | 2026-12-09 | docs/SPRINT_LOG.md |
| H2H vs ISTA-DASLab Coder IQ2_XXS: kl32 / top-1, 12 rows | U312g engine vs ISTA | 0.7824 / 0.7327 vs 1.7644 / 0.6121 | d −0.9821 [−1.7384, −0.4076] | 2026-12-08 | docs/h2h/H2H_ISTA.md |

The H2H report's "U312 GGUF" arm was measured on the build with the CUDA bug fixed on 2026-12-09; do not cite it.

## 6. Eval protocol V2

| Result | Build/arm | Number | CI / spread | Date | Source |
|---|---|---|---|---|---|
| Protocol V2 (local-only, published-reference comparison) | U312 | Registered 2026-12-06 before any v2 data; amended 2026-12-06 and 2026-12-09. Not yet run. | n/a | 2026-12-09 | docs/eval/PROTOCOL_V2.md |
