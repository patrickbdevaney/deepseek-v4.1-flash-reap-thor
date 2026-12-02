# S10 write-up: which DeepSeek-V4.1-Flash-1017 build to run on Jetson AGX Thor (DRAFT)

**DRAFT, prepared 2026-12-01 (supervisor tick 60) while the L1b teacher pass runs. Not final.** The L1b section is a
placeholder until `docs/S10_L1B.md` exists. The final file is `docs/S10_WRITEUP.md`; it is written only after L1b is
reported, and it alone counts for STATE.md step 4 / 4b.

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

## L1b: tool-call decision tokens

*Pending `docs/S10_L1B.md`.* Panel: 21 held-out chunks, 3,256 calls registered; the 24 h teacher cap is expected to
cover ~13 chunks (estimate). Known skew: 73% of calls come from nemo2_tool (short tool episodes, not long agentic or
SWE traces).

## L2: free-running answers (`docs/S10_L2.md`)

21 suites, 2,572 prompts per arm, chat mode, greedy, max_tokens 4,096.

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
- L1b skew toward short tool episodes (see above).

## Recommendation

*Pending L1b.* On L1 and L2 the registered rule selects **U312** (FA206 loses L1 and pooled L2).
