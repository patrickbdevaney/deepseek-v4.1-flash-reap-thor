# V4.1-Flash-1017 on Thor: fastest gated schedule (written 2026-11-24, Thor-only, no rentals)

Two tracks run at once:
- the **GPU lane** (`ops/zenith/gpuq.sh`, one model job at a time, MemAvailable >= 108 GiB);
- **code work** (CPU and short lane microbenches), which never holds the lane for more than ~15 min.

Every date below assumes the lane never sits idle. The S1 pass length is the main uncertainty: the slice measured 136 s/layer for 52.6k tokens. If cost scales with tokens, a 308k pass takes ~9 h; the S1_DATA estimate was ~3 h. `full_a`'s receipt settles it, and every date after it shifts by the difference.

## Measured going in (S0, 11-23)
- A192 on today's engine at seqmax 524k: AR 25.3 / 23.4 / 21.4 tok/s at 8k / 200k / 460k; spec-3 33.1 / 33.0 / 27.2. **G0a PASS**.
- Prefill: 8k 14.6 s, 200k 5.9 min, 460k 16.6 min. A per-session prefix cache is mandatory.
- NVMe: seq ~1.87 GB/s, random QD16 2.25 GB/s. Engram p95 under a background stream: 1.2 ms at 0.5 GB/s, 2.2 at 1.0, 4.6 at 1.5. **G0b FAIL** as written. The cold tier gets a hard **0.5 GB/s** cap and background-only fill (skip-on-miss). The 0.25 GB/s point (p95 40 ms) is an outlier to rerun.
- S1 slice validated (fp16-underflow false alarm fixed, c1ffc66). The chain is waiting on disk; REAP192 upload + delete clears it.

## Milestone 1: first gated build = F-A (K208, 2 MXFP4 + 206 Q2_K, existing `k_kqm` kernels)

| when (EST) | GPU lane | code track |
|---|---|---|
| Tue 11-24 | S1 `full_a`, then `full_b` (chain); `hold_after_b.sh` sets HOLD so c..e wait | F-A builder dry run on CPU: s04 K208 select with worst-bucket saliency on old bank + dsml50k (+a when merged); s07 alloc (2 MX + 206 Q2_K/layer, Q3_K where the layer error says so, byte-matched to A192's 107 GiB); G3 gate script. D2 items 1-2 start |
| Wed 11-25 | merge a+b into bank → F-A quantize + assemble (thor-v1) → G3 speed/determinism (8k + 200k AR/spec, 3-run md5, spec==AR K<=7) | D2 items 2-3 |
| Thu 11-26 | F-A L1 vs A192 on the same held-out rows (kl32, top-1, per bucket incl. DSML slice + multilingual) | D2 item 4; S2-lite harness |
| **Fri 11-27** | **Gate F-A**: ships as the daily-driver spine if kl32 < A192 overall and no bucket is worse, G3 pass. Then `rm HOLD` → S1 c..e | D2 item 5 (wiring + graph) |

F-A is the "a week or less, all on Thor" build. It needs no new kernels. Its upside is calibration (tool-call + multilingual bank) plus +16 experts/layer at lower bits.

## Milestone 2: K288-D2 v1 (the recipe)

| when | GPU lane | code track |
|---|---|---|
| Fri 11-27 – Sun 11-29 | S1 `full_c..e` (~9 h each if linear); 0.25 GB/s G0b rerun | D2 items 1-5 finish; G2 bench on real converted experts |
| Mon 11-30 – Tue 12-01 | **S2-lite** (decide K): fake-quant replay arms U256 / U288 / U320 at matched bytes + F-A as the measured anchor, session-ordered rows | grid refit on real imatrix rows (heavy-tail triple) |
| Wed 12-02 – Fri 12-04 | **S5**: imatrix → e4m3 grids → per-bucket solver → K288 D2 build → **G3** (CUDA replay vs fake-quant within ±0.03 kl32; AR >= 24 @ 8k, >= 15 @ 200k; md5; spec==AR) | S6 recovery script (fold-only scale distill + router-bias match) |
| Sat 12-05 – Mon 12-07 | **S6** recovery (G4) + **S7** dense NVFP4/FP8 islands (G5) | prefix cache C1/C2 hardening |
| **Tue 12-08** | **K288-D2 v1 gated**, then S10 L1/L1b/L2 against F-A, A192, and the published IQ1_M bar (S3) | D2 prefill (item 6), S8 cold tier (optional, 0.5 GB/s cap) |

Total: first gated build **~4 days** (11-27); the recipe **~2 weeks** (12-08). L3/L4 evaluation afterwards is weeks of Thor time and runs while the spine is in use.

## Rules that shape the order
- Never two GPU/model jobs at once. Code-track benches go through gpuq with short tags.
- Bank merges, selection, alloc and conversion are CPU jobs under `systemd-run --user --scope -p MemoryMax=6G nice -n 19`. Quantize/assemble runs as an exclusive model job (cap 40G).
- MXFP4 master stays read-only. Each level is quantized once, from the master.
- The 1.5–2 GiB headless-boot saving (owner action) only matters at the K288 ledger margin (19.6 MB spare). Decide it before S5.
- Fallback at every gate: F-A fails → keep A192 and report. D2 G2 < 130 GB/s → K256 on Q2_K/IQ2_XXS via F-B. S2 shows nothing beats F-A → F-A is v1.
