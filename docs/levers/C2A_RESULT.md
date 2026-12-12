# C2a lazy-fill KL screen (wave C2a)

Generated 2026-12-12T08:27:22-0500 by ops/levers/c2a_lazy.py report from $W/c2a/report.json. Registered in docs/SPRINT_LOG.md before any data. A reported lever screen, not a release gate.

Policy: U312 resident + a per-layer LRU of k pulled tail experts, fetch latency d tokens, cold at each row; missing tail experts are excluded from the token's top-6 (U312 masking) and fetched. References U312r/U384r are Gate 0's own replay metrics on the same rows. 406916 scored tokens.

| arm | k | d | kl32 | closure [95% CI] | d vs U312r [95% CI] | fetches/tok | MB/tok | served | hit |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| U312r (Gate 0) | 0 | - | 0.5476 | 0 | 0 | | | | |
| U384r (Gate 0) | 72 | 0 | 0.4411 | 1 | | | | | |
| U312L-k8 | 8 | 1 | 0.4544 | 0.875 [0.838, 0.917] | -0.0932 [-0.1133, -0.0761] | 6.70 | 51.9 | 0.701 | 0.701 |
| U312L-k16 | 16 | 1 | 0.4491 | 0.925 [0.897, 0.960] | -0.0985 [-0.1189, -0.0809] | 4.08 | 31.6 | 0.818 | 0.818 |
| P384L | pool C312 q2.5 | 1 | 0.4662 | 0.764 [0.703, 0.825] | -0.0813 [-0.1013, -0.0647] | 1.87 | 14.5 | 0.916 | 0.916 |
| P384L-C154 | pool C154 q2.5 | 1 | 1.1694 | -5.843 [-7.455, -4.535] | +0.6218 [+0.5476, +0.6976] | 2.50 | 19.3 | 0.455 | 0.455 |
| P384L-C62 | pool C62 q2.5 | 1 | 2.1245 | -14.818 [-18.553, -11.782] | +1.5769 [+1.4186, +1.7356] | 2.50 | 19.3 | 0.251 | 0.251 |

NVMe time at the MEASURED 1.9 GB/s (SN5000S sequential): U312L-k8 27.3 ms/token, U312L-k16 16.6 ms/token, P384L 7.6 ms/token, P384L-C154 10.2 ms/token, P384L-C62 10.2 ms/token; per-token fetch totals over 40 layers (p90/p99/max): U312L-k8 13/24/76, U312L-k16 8/15/76, P384L 4/29/54, P384L-C154 0/40/40, P384L-C62 0/40/40. P384L uses a per-layer fill bucket (q/40 per layer, depth 10), not the sim's global queue (layer-major replay); its kept-expert misses/token: 4.292; P384L-C154 (40% cache, hottest-154 seed, REPORTED ONLY, not a GO arm; the Ergo-on-Thor cache-aware-routing proxy) kept-expert misses/token: 75.696; P384L-C62 (16% cache, Kimi proxy, REPORTED ONLY): 129.696.

Expert record 7741440 B (tail384 L00 header). Tail reads: U312L-k8 0.0934, U312L-k16 0.0935, P384L 0.0932, P384L-C154 0.0921, P384L-C62 0.0906 of all routed reads (unmasked request).

## Closure by set

| arm | set | closure [95% CI] | gap U312r-U384r | rows |
|---|---|---|---:|---:|
| U312L-k8 | all | 0.875 [0.838, 0.917] | +0.1064 | 53 |
| U312L-k8 | validate | 0.918 [0.582, 1.954] | +0.0717 | 12 |
| U312L-k8 | coverage | 0.868 [0.848, 0.887] | +0.1158 | 41 |
| U312L-k16 | all | 0.925 [0.897, 0.960] | +0.1064 | 53 |
| U312L-k16 | validate | 0.985 [0.770, 2.123] | +0.0717 | 12 |
| U312L-k16 | coverage | 0.915 [0.900, 0.928] | +0.1158 | 41 |
| P384L | all | 0.764 [0.703, 0.825] | +0.1064 | 53 |
| P384L | validate | 0.943 [0.408, 2.274] | +0.0717 | 12 |
| P384L | coverage | 0.734 [0.691, 0.771] | +0.1158 | 41 |
| P384L-C154 | all | -5.843 [-7.455, -4.535] | +0.1064 | 53 |
| P384L-C154 | validate | -4.956 [-38.560, -1.286] | +0.0717 | 12 |
| P384L-C154 | coverage | -5.991 [-7.309, -4.910] | +0.1158 | 41 |
| P384L-C62 | all | -14.818 [-18.553, -11.782] | +0.1064 | 53 |
| P384L-C62 | validate | -14.152 [-101.195, -4.394] | +0.0717 | 12 |
| P384L-C62 | coverage | -14.929 [-17.888, -12.502] | +0.1158 | 41 |

**Decision (registered):** {"rule": "max(closure(U312L-k16, P384L)) >= 0.5 with that arm's 95% CI lo > 0", "per_arm": {"U312L-k16": {"closure": 0.9251519802266349, "lo": 0.8969242314801679, "hi": 0.9603258160137605}, "P384L": {"closure": 0.763996808579523, "lo": 0.7028235720131346, "hi": 0.8245684975213731}}, "qualifying": ["U312L-k16", "P384L"], "winner": "U312L-k16", "go_wave_c2_engine": true, "verdict": "GO (U312L-k16)", "k8": {"closure": 0.8753295702624964, "lo": 0.8378172156562831, "hi": 0.9167217875371426}}

Gate 0 decision: {"primary": {"rule": "D >= 0.0172 and CI lo > 0", "pass": true}, "secondary": {"rule": "family mean gap >= 0.05 and CI lo > 0", "prenamed_pooled": true, "multilingual_fw2": true}, "build_wave_c": true, "scope": "general (all subdomains)"}; comparable True.

