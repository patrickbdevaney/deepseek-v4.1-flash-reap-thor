# Screen: G1M vs U312g

Generated 2026-12-11T20:45:20-0500 by `ops/levers/screen.py report` (rule `standard`). Verdict: **FAIL**.

12 fixed gguf_validate rows, 86547 scored tokens; engine 65d8443c758b, ckpt `/home/patrickd/models/v41-work/gptq_iq1m/full/KU312g1m`, overlay `/home/patrickd/models/v41-work/thor/overlay_nvfp4_gptq`.

| metric | candidate | U312g | cand - U312g [95% row-cluster CI, 10,000, seed 1207] |
|---|---:|---:|---|
| mean kl32 | 0.80373 | 0.78235 | +0.02138 [-0.14051, +0.16430] |
| teacher top-1 | 0.70758 | 0.73270 | -0.02512 (binding: drop <= 0.005 EXCEEDED) |

Per panel (d kl32 / d top-1): dsml50k -0.2485 / +0.0011; full_a -0.0549 / -0.0182; full_b +0.1119 / -0.0358; full_d -0.0746 / -0.0052; full_e +0.0798 / -0.0098; old_confirm +0.2246 / -0.0703

Plumbing: P2 candidate kl32 differs from U312g on 6 of 6 panels.
