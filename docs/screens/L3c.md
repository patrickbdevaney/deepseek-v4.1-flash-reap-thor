# Screen: L3c vs U312g

Generated 2026-12-08T15:35:54-0500 by `ops/levers/screen.py report` (rule `l3-1207`). Verdict: **FAIL**.

12 fixed gguf_validate rows, 86547 scored tokens; engine 65d8443c758b, ckpt `/home/patrickd/models/v41-work/lever3/cand`, overlay `/home/patrickd/models/v41-work/thor/overlay_nvfp4_gptq`.

| metric | candidate | U312g | cand - U312g [95% row-cluster CI, 10,000, seed 1207] |
|---|---:|---:|---|
| mean kl32 | 0.80911 | 0.78235 | +0.02676 [-0.12136, +0.18637] |
| teacher top-1 | 0.75397 | 0.73270 | +0.02127 (reported: drop <= 0.005 ok) |

Per panel (d kl32 / d top-1): dsml50k +0.2281 / +0.0039; full_a +0.0074 / +0.0178; full_b -0.0008 / +0.0392; full_d +0.0813 / +0.0057; full_e +0.0026 / +0.0210; old_confirm -0.1009 / +0.0320

Plumbing: P2 candidate kl32 differs from U312g on 6 of 6 panels; P1 noop == U312g bit for bit: True.

## Loops: gamedev.humanevalpack_rust (150 items, control `U312g.l2`, control argv replayed)

| | candidate | control | discordant (cand-only / ctrl-only) | exact McNemar p |
|---|---:|---:|---|---:|
| loops | 2/150 | 27/150 | 0 / 25 | 0.0000 |
| pass@1 | 0.1000 | 0.1267 | 8 / 12 | 0.5034 |
| truncated | 3 | 34 | | |

## Addendum (2026-12-08, supervisor tick 201): pass@1 rescored (reported, not a gate)

The 66 candidate Rust items that were still pending in the table above (the verifier was refused at MemAvailable
~2 GiB while v41_server was up) were rescored with no model process running (ops/levers/l3_rust_rescore.sh,
$W/screens/L3c/pass1_rescored.json):

| | candidate | control | discordant (cand-only / ctrl-only) | exact McNemar p |
|---|---:|---:|---|---:|
| pass@1 (150, 0 pending) | 0.1600 | 0.1267 | 12 / 7 | 0.359 |

The difference is not significant. The verdict is unchanged: the registered kl32 screen FAILs, so lever 3 is not in v1.1.
