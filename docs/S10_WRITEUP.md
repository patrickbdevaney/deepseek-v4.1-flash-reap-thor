# S10 write-up: which DeepSeek-V4.1-Flash-1017 build to run on Jetson AGX Thor

Final, 2026-12-02 (supervisor tick 95), after L1, L1b and L2 were all reported.

Plan: `~/v41-s5/docs/S10_EVAL_PLAN.md`. Every number below is copied from a measured report; estimates are marked.

## Builds compared

| build | what it is |
|---|---|
| **U312** | KU312 experts + full NVFP4 dense overlay, `v41_decode` / `v41_server` (s5-build) |
| FA206 | F-A 206-expert build @87f548e9 |
| A192 | the earlier published REAP-192 Thor build (A192p.e2 eval files) |

## Decision rule (registered 2026-11-27, before data)

FA206 is recommended only if it beats U312 on L1 overall **and** is not worse on pooled L2. Otherwise U312.

## L1: teacher-forced closeness to the unpruned teacher (`~/v41-s5/docs/S10_L1.md`)

69 held-out text rows, 521,895 tokens. Lower kl32 = closer to the teacher.

| | U312 | A192 | FA206 |
|---|---|---|---|
| kl32 | **0.490** | 0.764 | 0.648 |
| top-1 agreement | **0.793** | 0.743 | 0.755 |

- d(U312 − A192) = −0.274 [−0.371, −0.186]; d(U312 − FA206) = −0.158 [−0.213, −0.105] (95% row-cluster CIs).
- U312 is better or tied in every bucket. Largest gain: multilingual (0.437 vs 1.658 vs 1.046). Ties: math, code
  (vs A192), dsml50k and s1_toolcall (vs FA206).

## L1b: tool-call decision tokens (`docs/S10_L1B.md`)

130 held-out rows (11 teacher chunks, l1b_a..k), **2,122 held-out tool calls**, 949,535 scored tokens. Teacher-forced,
scored at decision tokens only. U312 vs A192; FA206 was deferred for time (~18 h per arm, measured cost) and is not
in this table.

| tokens | n | U312 kl32 / top-1 | A192 kl32 / top-1 | d (U312 − A192) |
|---|---:|---|---|---|
| decision (all) | 38,561 | **0.0649** / **0.9447** | 0.1469 / 0.9198 | −0.0820 [−0.1102, −0.0527] |
| tool name | 8,374 | **0.0012** / 0.9989 | 0.0033 / 0.9983 | −0.0021 [−0.0041, −0.0007] |
| argument key | 4,521 | **0.0117** / 0.9925 | 0.0185 / 0.9923 | −0.0068 [−0.0110, −0.0031] |
| argument value | 23,730 | **0.1022** / **0.9122** | 0.2328 / 0.8721 | −0.1306 [−0.1644, −0.0893] |
| end of call | 1,936 | **0.0065** / 0.9979 | 0.0139 / 0.9959 | −0.0074 [−0.0131, −0.0025] |
| all scored tokens (informational) | 949,535 | **0.7529** / 0.7900 | 0.9322 / 0.7701 | −0.1793 [−0.1905, −0.1691] |

- U312 is closer to the teacher than A192 on every decision-token class; every CI excludes 0. The gap is mostly in
  argument values (kl32 less than half of A192's; top-1 0.912 vs 0.872).
- 2,122 calls meets the registered 2,000-call target (minimum 1,000). The density probe registered 3,256 achievable
  calls; the teacher chain stopped after 11 of 21 chunks on the NVMe floor
  rule (SPRINT_LOG 2026-12-01 08:42).
- Skew: 73% of the full panel's calls come from nemo2_tool (short tool episodes, not long agentic or SWE traces).

## L2: free-running answers (`docs/S10_L2.md`)

21 suites, 2,472 prompts per arm (1,922 domain-binary + 250 guard + 300 eai_goal), chat mode, greedy, max_tokens 4,096. *(Corrected 2026-12-02: first written as 2,572, an arithmetic slip; the item files hold 2,472 per arm.)*

| pool | U312 | A192 | FA206 |
|---|---|---|---|
| domain (1,922 binary items) | **0.460** | 0.407 | 0.411 |
| guard (250) | **0.816** | 0.744 | 0.780 |

- U312 vs A192 domain: McNemar p 8.4e-08. U312 vs FA206 domain: p 1.3e-06. U312 vs A192 guard: p 0.0064.
- U312 is significantly worse than A192 on one suite: KernelBench L1 (0.18 vs 0.32, q 0.017).

### Truncation (loop) rate

| arm | truncated / 2,464 | rate | repetitive-tail loops |
|---|---|---|---|
| A192 | 287 | 0.116 | 94 |
| U312 | 402 | 0.163 | 212 |
| FA206 | 382 | 0.155 | 144 |

U312's excess is all in code generation (270 truncated / 155 loops vs A192 100 / 40, over 882 items). Outside
code generation U312 truncates less than A192 (132 vs 187).

## Speed (measured, U312 on Thor)

- 8k context: AR 24.9 tok/s, speculative 29.0 tok/s.
- 200k context: AR 23.4 tok/s, speculative 28.0 tok/s.
- Prefill at 8k: 324 tok/s, vs ~556 for the K-quant builds (D2 batched-prefill kernel is queued).

## Limitations

- L1/L1b are teacher-forced; they measure closeness to the teacher, not task success.
- L2 is chat mode only (no thinking), one greedy sample, a 4,096-token cap; the loop column is a heuristic.
- U312 loops on long code generation, and that costs it KernelBench. A distillation recovery adapter (lever 3) is
  eligible because of this; it is not yet run.
- L1 buckets have 5–9 rows each; per-bucket CIs are wide.
- L1b skew toward short tool episodes (see above); L1b compares U312 with A192 only (FA206 not scored).

## Recommendation

**U312.** By the registered rule (2026-11-27), FA206 is recommended only if it beats U312 on L1 and is not worse on
pooled L2. It loses both (L1 d −0.158 in U312's favour; pooled domain L2 0.411 vs 0.460). U312 is also the closest
build to the teacher on L1 (every bucket), on L1b tool-call decision tokens (every class), and on pooled L2 domain and
guard pass rates.

Its one measured regression is looping on long code generation (L2 truncation 0.163 vs A192 0.116, excess all in
code-gen; KernelBench L1 0.18 vs 0.32). That makes the distillation recovery adapter (quality lever 3) eligible.
