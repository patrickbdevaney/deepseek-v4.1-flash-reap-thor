# Lever 2 result, arm 2b: byte-neutral expert swap (3 swaps, swap-only)

Gate registered 2026-12-06 05:58 (docs/levers/LEVER2_PLAN.md "Arm 2b: REGISTERED"), before data. Written 2026-12-06T21:52:46-0500 by ops/levers/l2b_report.py. All numbers measured.

**Verdict: FAIL.**

- G1 (2a gate verbatim): overall d = -0.0004 [-0.0015, +0.0005] (upper < 0: no); buckets significantly worse: ['finance']; 8k AR 2b 25.095719896928813 vs control 25.153576375047493 tok/s (floor 24.0: yes); expert bytes 97,564,262,400 vs 97,564,262,400; control kl32 0.4730 vs lever-1 0.4730 (within 0.01).
- C1 code:CSS d k = +0.0049 [-0.0011, +0.0133] (upper < 0: no).
- C2 lang:zul_Latn d k = -0.0066 [-0.0089, -0.0042]: skipped (swap-only: 0 leftover bytes, rule step 5).
- C3: new flags none; families with d k CI-lower > 0: none (pass).

Engine sha256 65d8443c758bd5d1.

| bucket | rows | tokens | control kl32 / top-1 | 2b kl32 / top-1 | d (2b - control) [95% CI] |
|---|---|---|---|---|---|
| overall | 69 | 521,895 | 0.4730 / 0.7984 | 0.4725 / 0.7984 | -0.0004 [-0.0015, +0.0005] |
| agentic | 7 | 57,337 | 0.1549 / 0.8660 | 0.1536 / 0.8657 | -0.0013 [-0.0020, -0.0007] |
| code | 7 | 57,337 | 0.0476 / 0.9717 | 0.0480 / 0.9718 | +0.0004 [-0.0001, +0.0009] |
| dsml50k | 9 | 52,563 | 0.8652 / 0.7604 | 0.8616 / 0.7622 | -0.0036 [-0.0104, +0.0033] |
| finance | 6 | 49,146 | 0.4243 / 0.7484 | 0.4251 / 0.7473 | +0.0007 [+0.0001, +0.0014] |
| general | 7 | 57,337 | 0.4908 / 0.7584 | 0.4918 / 0.7571 | +0.0010 [-0.0003, +0.0026] |
| math | 6 | 49,146 | 0.1884 / 0.9212 | 0.1884 / 0.9219 | -0.0000 [-0.0017, +0.0013] |
| multilingual | 6 | 49,146 | 0.4191 / 0.7435 | 0.4196 / 0.7432 | +0.0005 [-0.0001, +0.0012] |
| s1_knowledge | 1 | 8,058 | 0.8953 / 0.6886 | 0.8921 / 0.6888 | -0.0032 [-0.0032, -0.0032] |
| s1_multilingual | 5 | 36,923 | 0.9165 / 0.6483 | 0.9192 / 0.6462 | +0.0026 [-0.0004, +0.0051] |
| s1_toolcall | 9 | 55,756 | 0.9104 / 0.7522 | 0.9083 / 0.7537 | -0.0021 [-0.0078, +0.0030] |
| science | 6 | 49,146 | 0.3884 / 0.7697 | 0.3872 / 0.7709 | -0.0012 [-0.0024, -0.0003] |

| coverage family | d k (2b - control) [95% CI] |
|---|---|
| essential_web | +0.0001 [-0.0008, +0.0010] |
| fw2 | -0.0000 [-0.0014, +0.0013] |
| github_code+hdl | -0.0019 [-0.0034, -0.0004] |
