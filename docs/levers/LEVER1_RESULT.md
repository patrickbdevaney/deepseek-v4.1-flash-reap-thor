# Lever 1 result: GPTQ-rounded NVFP4 overlay (U312)

Gate registered 2026-12-02 19:09 (docs/levers/LEVER1_GPTQ_OVERLAY.md), before data. Written 2026-12-03T15:08:03-0500 by ops/levers/l1_report.py. All numbers measured.

**Verdict: PASS.** Quality d = -0.0172 [-0.0244, -0.0103] (pass iff upper < 0: yes); 8k AR lever 25.082722157704634 tok/s vs control 25.16128497344987 (floor 24.0: yes); control kl32 0.4901 vs S10 L1 U312 0.4901 (within 0.01).

Engine sha256 65d8443c758bd5d1.

| bucket | rows | tokens | control kl32 / top-1 | GPTQ kl32 / top-1 | d (GPTQ - control) [95% CI] |
|---|---|---|---|---|---|
| overall | 69 | 521,895 | 0.4901 / 0.7928 | 0.4730 / 0.7984 | -0.0172 [-0.0244, -0.0103] |
| agentic | 7 | 57,337 | 0.1679 / 0.8584 | 0.1549 / 0.8660 | -0.0130 [-0.0154, -0.0106] |
| code | 7 | 57,337 | 0.0517 / 0.9707 | 0.0476 / 0.9717 | -0.0041 [-0.0054, -0.0029] |
| dsml50k | 9 | 52,563 | 0.8873 / 0.7553 | 0.8652 / 0.7604 | -0.0221 [-0.0496, +0.0122] |
| finance | 6 | 49,146 | 0.4433 / 0.7420 | 0.4243 / 0.7484 | -0.0190 [-0.0239, -0.0141] |
| general | 7 | 57,337 | 0.5482 / 0.7444 | 0.4908 / 0.7584 | -0.0574 [-0.0799, -0.0333] |
| math | 6 | 49,146 | 0.1826 / 0.9208 | 0.1884 / 0.9212 | +0.0058 [-0.0007, +0.0127] |
| multilingual | 6 | 49,146 | 0.4373 / 0.7382 | 0.4191 / 0.7435 | -0.0182 [-0.0237, -0.0129] |
| s1_knowledge | 1 | 8,058 | 0.8950 / 0.6811 | 0.8953 / 0.6886 | +0.0003 [+0.0003, +0.0003] |
| s1_multilingual | 5 | 36,923 | 0.9455 / 0.6431 | 0.9165 / 0.6483 | -0.0289 [-0.0477, -0.0148] |
| s1_toolcall | 9 | 55,756 | 0.9107 / 0.7483 | 0.9104 / 0.7522 | -0.0003 [-0.0289, +0.0350] |
| science | 6 | 49,146 | 0.4068 / 0.7636 | 0.3884 / 0.7697 | -0.0184 [-0.0262, -0.0108] |

Per-bucket rows are informational only (buckets have 5-9 rows; wide CIs).

Overlay build: {'gptq': 328}; calibration proxy ratio GPTQ/RTN median 0.378 (min 0.033, max 0.541); 49152 calibration tokens, rows [22, 133, 152, 258, 320, 423].
