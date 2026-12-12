# Lever 2 result, arm 2a: re-allocated sensitive-expert upgrades (byte-neutral)

Gate registered 2026-12-03 16:55 (docs/levers/LEVER2_PLAN.md), before data. Written 2026-12-04T19:31:31-0500 by ops/levers/l2_report.py. All numbers measured.

**Verdict: FAIL.** Quality d = +0.0004 [-0.0032, +0.0039] (pass iff upper < 0: no); 8k AR lever 25.062236694919772 tok/s vs control 25.153576375047493 (floor 24.0: yes); buckets significantly worse: ['finance', 's1_knowledge', 's1_multilingual', 'science']; expert bytes 97,563,156,480 vs 97,564,262,400; control kl32 0.4730 vs lever-1 U312+GPTQ 0.4730 (within 0.01).

Engine sha256 65d8443c758bd5d1.

| bucket | rows | tokens | control kl32 / top-1 | 2a kl32 / top-1 | d (2a - control) [95% CI] |
|---|---|---|---|---|---|
| overall | 69 | 521,895 | 0.4730 / 0.7984 | 0.4734 / 0.7974 | +0.0004 [-0.0032, +0.0039] |
| agentic | 7 | 57,337 | 0.1549 / 0.8660 | 0.1538 / 0.8657 | -0.0011 [-0.0029, +0.0008] |
| code | 7 | 57,337 | 0.0476 / 0.9717 | 0.0475 / 0.9724 | -0.0001 [-0.0006, +0.0005] |
| dsml50k | 9 | 52,563 | 0.8652 / 0.7604 | 0.8549 / 0.7590 | -0.0103 [-0.0230, +0.0017] |
| finance | 6 | 49,146 | 0.4243 / 0.7484 | 0.4306 / 0.7478 | +0.0063 [+0.0027, +0.0096] |
| general | 7 | 57,337 | 0.4908 / 0.7584 | 0.4873 / 0.7535 | -0.0035 [-0.0125, +0.0033] |
| math | 6 | 49,146 | 0.1884 / 0.9212 | 0.1835 / 0.9216 | -0.0049 [-0.0070, -0.0027] |
| multilingual | 6 | 49,146 | 0.4191 / 0.7435 | 0.4196 / 0.7446 | +0.0005 [-0.0031, +0.0053] |
| s1_knowledge | 1 | 8,058 | 0.8953 / 0.6886 | 0.9160 / 0.6850 | +0.0206 [+0.0206, +0.0206] |
| s1_multilingual | 5 | 36,923 | 0.9165 / 0.6483 | 0.9435 / 0.6439 | +0.0270 [+0.0162, +0.0369] |
| s1_toolcall | 9 | 55,756 | 0.9104 / 0.7522 | 0.9023 / 0.7518 | -0.0081 [-0.0296, +0.0095] |
| science | 6 | 49,146 | 0.3884 / 0.7697 | 0.3926 / 0.7696 | +0.0042 [+0.0018, +0.0064] |

Per-bucket: gate criterion 2 fails the lever if any bucket's CI lower bound is > 0 (buckets have 5-9 rows).
