# A1 gate result (loop detect + redraw, U312g + loopguard vs cached U312g)

Verdict: **FAIL** {"P1_loops_halved": false, "P2_pass_not_lower": true, "S1_no_significant_drop": true, "complete": true, "verdict": "FAIL", "pass_at_1_improved_significant": false}

| suite | n | fired (re-run) | pass base | pass arm | arm-only | base-only | McNemar p | loops base | loops arm | trunc base | trunc arm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gamedev.humanevalpack_rust (primary) | 150 | 28 | 19 | 19 | 0 | 0 | 1.0 | 27 | 26 | 34 | 35 |
| gamedev.humanevalpack_cpp | 150 | 1 | 135 | 135 | 0 | 0 | 1.0 | 3 | 2 | 6 | 6 |
| mlsys.kernelbench_l1 | 100 | 19 | 10 | 10 | 0 | 0 | 1.0 | 18 | 19 | 80 | 80 |
| quantum.qiskit_he | 138 | 12 | 59 | 59 | 0 | 0 | 1.0 | 12 | 10 | 16 | 15 |
| quantum.qiskit_he_hard | 138 | 40 | 26 | 28 | 2 | 0 | 0.5 | 28 | 21 | 50 | 45 |
| rtl.rtllm | 50 | 10 | 4 | 4 | 0 | 0 | 1.0 | 12 | 13 | 18 | 19 |
| rtl.verilogeval_v2 | 156 | 20 | 18 | 18 | 0 | 0 | 1.0 | 20 | 17 | 34 | 33 |
| quant.financereasoning_pot | 237 | 37 | 196 | 196 | 0 | 0 | 1.0 | 16 | 10 | 52 | 51 |

Detector false positives (frozen config, U312g replay, all completed L2 suites): 7/2070 self-finished rows = 0.0034.
Proxy: {"requests": 167, "fired": 161, "redraws_total": 565, "cap_hits": 132}.
