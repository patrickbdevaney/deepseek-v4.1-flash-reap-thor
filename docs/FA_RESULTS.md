# F-A: first gated K>192 build of V4.1-Flash-1017 for Thor (milestone 1 of docs/SPRINT_SCHEDULE.md)

Written 2026-11-24, **before any F-A build, bench or L1 result existed**. The gate below is pre-registered. The only
section that may change after results exist is the one under the RESULTS marker, which `ops/fa/fa.py report` writes.
A change to the gate needs a dated amendment line below it, giving the reason. The numbers themselves are never edited.

## What F-A is, and how it differs from the request

The request was K208 routed experts per layer: 2 `MXFP4_SRC` plus 206 Q2_K, no larger than A192 (thor-v1, 114,754,314,496 B = 106.87 GiB), on the existing engine and `k_kqm` kernels. Two facts rule that out:

1. **Bytes.** A192's experts plus router rows come to 96,161,034,240 B. That figure is also the iso-byte cap in `ops/isobyte/gates.isobyte.json`.
   - The 2 MX + 206 Q2_K mix needs 97,273,512,960 B, which is 1.11 GB over the cap.
   - Even K208 with every expert at Q2_K needs 96,698,434,560 B, which is 537 MB over.
   - Q2_K is the lowest K-quant that `k_kqm` runs. So no K208 mix fits.
   - A192 fits only because 12 of its layers run at Q3_K. Moving them to Q2_K frees the bytes for 14 more experts per layer, and no more than that.
2. **Engine.** `bind_experts` (cuda/src/v41_model.cu) binds one format per layer: `ExpertTab::fmt13` / `fmt2`.
   - MXFP4 and Q2_K experts cannot share a layer without a change to the loader and the `moe_routed` dispatch.
   - That change is not a new kernel, but it is engine work, and it was out of scope.

**F-A as built** (ops/fa/fa_config.json):
- **K206**, uniform, all Q2_K. This is the largest uniform K under the cap.
- The ~392 MB of slack buys at most one w2 Q3_K upgrade, chosen by per-layer error.
- Taking K208 anyway is an owner waiver of the byte cap: set `k` 208, `name` FA208, `allow_over_cap` true. The cost would be +537 MB, all Q2_K, with the envelope margin at 1M context going from ~2.99 GB to ~2.45 GB (`ops/isobyte/out/points_cuda_a192.json`).

## Recipe (ops/fa/fa.py)

**Selection** (`select`, CPU):
- For each layer, take the REAP-sum share of every bucket over the non-guard experts:
  - the old s03 bank's 9 buckets;
  - the merged S1 bank's 5 buckets (`toolcall`, `multilingual`, `longsession`, `knowledge`, `general`).
- Guards are always kept: the drift protect lists plus the Super-Expert candidates over max(old, S1) fmax.
- **Floors:** every bucket must retain at least A192's share in that layer. So no bucket may fall below A192, and ballast/general cannot collapse.
- **Objective:** worst-bucket (maximin) retention.
  - A greedy fill meets the floors first, then serves the worst bucket.
  - Pair swaps then raise the worst bucket while every floor holds.
- K ≥ 192 in every layer.

**Allocation** (`alloc`, CPU):
- Error measure: imatrix-weighted RTN error of Q2_K and Q3_K, on 4 sampled experts per layer.
  - The importance is the old bank's x2, plus the S1 g²-imatrix with tool and multilingual rows weighted ×2.
  - Each layer's error is weighted by its kept REAP mass.
- Greedy Δerror/Δbyte upgrades (s07 `allocate`) under the cap.
- The byte table goes to `$V41_WORK/fa/<name>/bytes.json`.

**Build** (`build`, GPU lane, one exclusive job capped at 40G):
- Every layer whose types equal POOL384's is cut from POOL384, bytes verbatim. POOL384 is GPTQ'd from the MXFP4 source with all 384 experts under teacher routing.
- Every other layer is GPTQ-rounded from the MXFP4 source by the s07 two-phase replay (`gptq_layer`, gain 1.0). This uses 98,304 calibration tokens from the old corpus, streamed through the already-built F-A layers.
- The MXFP4 master is quantized once, from source.
- globals / vision / mtp are hard links to A192's files, which are byte-identical (sha256 checked).
- Shards 47/48 were deleted from the Seagate (2026-11-24). Every replay therefore runs with `V41_SRC=$V41_WORK/fa/src_mirror`. The mirror serves the four small Engram tensors of layers 1 and 14, copied from A192's layer files; the tables are never read.

## Pre-registered gate (F-A ships as the daily-driver spine only if ALL hold)

**G3 speed and determinism.** CUDA engine, `ops/fa/fa_arm.sh`, seqmax 524288, 256 decode tokens, 3 runs, the S0 prompts (`ops/logs/s0/ids/ids_{8192,200000}.txt`), dense NVFP4 overlay on, as in S0.
- AR (`V41_SFX=0`) mean ≥ **24.0 tok/s at 8k** and ≥ **15.0 tok/s at 200k**.
- **md5-deterministic:** every arm reports `deterministic` over its 3 runs.
- **spec == AR:** the md5 of the spec-3 output ids equals the md5 of the AR output ids at the same context. Spec K = 3 ≤ 7.
- The served checkpoint path in every JSON is the F-A build.
- A192 8k AR/spec arms run on the same binary as an untouched control. They are reported, not gated.

**L1 fidelity.** Per-token kl32 = Σ over the teacher's top-32 of p_t (log p_t − log p_s), and top-1 = student argmax == teacher argmax. Both are measured against the cached teacher with `lib/replay` (the s10 machinery), on identical held-out tokens for F-A and A192. Panels:
- `dsml50k`: the 52,572-token held-out DSML slice. Its bucket is `dsml50k`.
- `full_a`, `full_b`: the S1 held-out rows. Buckets are `s1_toolcall` and `s1_multilingual`.
- `old_confirm`: the 26 s10 confirm rows, 212,992 tokens, 9 buckets. The A192 side here is the cached s10 `thorA` metrics, from the same rows, teacher and replay code. That is the reference registered in `ops/isobyte/gates.isobyte.json`.
- Extra slices:
  - `dsml_block_tokens`: positions whose next token lies inside a DSML calls block (flags bit 2), across the S1 panels;
  - `multilingual_pooled`: old multilingual plus S1 multilingual.
- Row-cluster bootstrap, 2000 draws, 95% CI. Rows from different panels are distinct clusters.

The L1 tests:
- **Overall:** paired d kl32 (F-A − A192) over all panels pooled has CI upper bound **< 0**. That is, F-A's kl32 is below A192's beyond the CI.
- **No bucket worse beyond CI:** for every bucket and slice above, the paired d kl32 CI lower bound is **≤ 0**. A bucket whose whole CI lies above 0 fails F-A, under-sampled or not.
- All four panels are scored.
- Top-1 (McNemar z) and d NLL are reported, not gated.

**Verdict.** PASS → F-A becomes the spine, and the coordinator removes `$V41_WORK/s1/HOLD`. FAIL → keep A192 and report (sprint fallback).

## Commands (all from the repo root; the driver runs them in this order)

```
# CPU (each under: systemd-run --user --scope -p MemoryMax=6G nice -n 19 env V41_SRC=$V41_WORK/fa/src_mirror)
.venv/bin/python ops/fa/fa.py mirror
.venv/bin/python ops/fa/fa.py select --verbose          # needs full_a + full_b merged into $V41_WORK/s1/bank
.venv/bin/python ops/fa/fa.py alloc                     # ~45 min: sampled experts read from the Seagate
.venv/bin/python ops/fa/fa.py bytes
# GPU lane
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh fa-build-FA206 systemd-run --user --scope -p MemoryMax=40G \
    env V41_SRC=$V41_WORK/fa/src_mirror .venv/bin/python ops/fa/fa.py build
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh fa-g3-<tag> ops/fa/fa_arm.sh <tag> <ckpt> <keepset> 524288 <ids> 256 3 "<env>" "<args>"
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh fa-l1-<panel> systemd-run --user --scope -p MemoryMax=40G \
    env V41_SRC=$V41_WORK/fa/src_mirror V41_S1=<panel|empty> .venv/bin/python ops/fa/fa.py l1 <panel>
# CPU
.venv/bin/python ops/fa/fa.py report
```

Driver: `ops/fa/run_fa.sh`, detached as the systemd user unit `v41-fa` (log `ops/logs/fa/run_fa.log`). It waits for `full_a` and `full_b` to be retired and merged. Before the build it also waits for the `fa-smoke` lane job (`ops/logs/fa/smoke.log`), which cuts one pool layer, GPTQs layers 0-1 on two rows and replays one dsml50k row through layers 0-1. It refuses to build unless that log says `SMOKE OK`. `$V41_WORK/fa/HOLD` pauses it between steps. It never touches `$V41_WORK/s1/HOLD`.

## CPU dry run (2026-11-24 03:00-03:50, old s03 bank only; the S1 bank did not exist yet)

**Selection.** Keep-set `0da2e664`, in `$V41_WORK/fa/FA206/keepset.dryrun.json`:
- Floors held in 40/40 layers.
- On average 177.6 of the 192 A192 experts stay per layer.
- 1,621 experts are guarded in total.

Mean non-guard REAP retention, F-A vs A192:

| bucket | F-A | A192 |
|---|---:|---:|
| multilingual | 0.687 | 0.563 |
| longctx | 0.738 | 0.725 |
| agentic | 0.744 | 0.724 |
| general | 0.733 | 0.728 |
| code | 0.801 | 0.799 |
| math | 0.816 | 0.812 |

No bucket drops. The real selection reruns with the S1 buckets once `full_a` and `full_b` are merged.

**Allocation.**
- The one affordable upgrade is layer 39 w2 → Q3_K. Every other layer and part is Q2_K.
- Experts plus router come to 96,015,446,400 B, against A192's 96,161,034,240 B (145.6 MB of slack).
- The predicted build is **114,608,726,656 B = 106.74 GiB**, against A192's 106.87 GiB.
- 28 layers are cut from POOL384 and 12 are GPTQ'd: 0, 1, 2, 8, 14, 20, 28, 29, 36, 37, 38, 39.
- Full table: `$V41_WORK/fa/FA206/bytes.dryrun.json`.

<!-- RESULTS BELOW: written by ops/fa/fa.py report -->

## Results (2026-11-25T07:50:53-0500, `ops/fa/fa.py report`)

**Verdict: FAIL**  
Build `/home/patrickd/models/v41-work/thor/FA206`, keep-set `87f548e950aaf080`, v41_decode md5 `92f2768e03ba`.

### G3 speed and determinism (seqmax 524288, 256 tokens, 3 runs)

| arm | tok/s mean | min | max | runs | deterministic | spec K | tok/verify | ids md5 |
|---|---:|---:|---:|---:|---|---:|---:|---|
| FA206_c8k_ar | 25.67 | 25.64 | 25.68 | 3 | True | 0 | 1.000 | `d8014fb86297` |
| FA206_c8k_spec | 34.32 | 34.27 | 34.36 | 3 | True | 3 | 2.684 | `d8014fb86297` |
| FA206_c200k_ar | 23.86 | 23.71 | 24.10 | 3 | True | 0 | 1.000 | `f51961792398` |
| FA206_c200k_spec | 31.72 | 31.54 | 31.91 | 3 | True | 3 | 2.550 | `f51961792398` |
| A192_c8k_ar | 25.02 | 24.99 | 25.04 | 3 | True | 0 | 1.000 | `5a25e1fedaa9` |
| A192_c8k_spec | 32.81 | 32.07 | 33.25 | 3 | True | 3 | 2.602 | `5a25e1fedaa9` |

G3 gate: ar_8k_ge_24 = True, ar_200k_ge_15 = True, deterministic_all = True, spec_eq_ar_8k = True, spec_eq_ar_200k = True, spec_k_le_7 = True, served_identity = True, pass = True

### L1 kl32 / top-1, F-A vs A192 on identical held-out tokens (95% row-cluster bootstrap)

| slice | tokens | rows | F-A kl32 | A192 kl32 | d kl32 (F-A - A192) [95% CI] | F-A top-1 | A192 top-1 | McNemar z |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **overall** | 287864 | 42 | 0.6643 | 0.8078 | -0.1435 [-0.2349, -0.0678] | 0.7500 | 0.7372 | +18.72 |
| agentic | 40955 | 5 | 0.2132 | 0.2265 | -0.0133 [-0.0222, -0.0046] | 0.8478 | 0.8456 | +1.48 |
| code | 24573 | 3 | 0.0703 | 0.0607 | +0.0097 [+0.0076, +0.0113] | 0.9665 | 0.9687 | -2.32 |
| dsml50k | 52563 | 9 | 0.8892 | 1.0650 | -0.1758 [-0.2929, -0.0734] | 0.7325 | 0.7347 | -1.38 |
| finance | 24573 | 3 | 0.5066 | 0.4582 | +0.0483 [+0.0251, +0.0620] | 0.7347 | 0.7440 | -3.86 |
| general | 32764 | 4 | 0.5832 | 0.5545 | +0.0287 [+0.0053, +0.0455] | 0.7421 | 0.7523 | -4.99 |
| math | 8191 | 1 | 0.1611 | 0.1509 | +0.0102 [+0.0102, +0.0102] | 0.9285 | 0.9294 | -0.48 |
| multilingual | 24573 | 3 | 0.9473 | 1.7097 | -0.7624 [-1.0930, -0.4788] | 0.6278 | 0.4935 | +42.97 |
| s1_multilingual | 24573 | 3 | 1.5742 | 1.9863 | -0.4122 [-0.5723, -0.2356] | 0.5383 | 0.4743 | +22.09 |
| s1_toolcall | 25163 | 4 | 0.9777 | 1.2459 | -0.2681 [-0.3751, -0.1092] | 0.7163 | 0.7160 | +0.11 |
| science | 24573 | 3 | 0.5072 | 0.4466 | +0.0606 [+0.0295, +0.0770] | 0.7192 | 0.7401 | -8.57 |
| vision | 5363 | 4 | 0.3961 | 0.3663 | +0.0298 [-0.0177, +0.0698] | 0.8570 | 0.8646 | -1.94 |
| dsml_block_tokens | 3715 | 13 | 0.1211 | 0.1345 | -0.0134 [-0.0317, -0.0031] | 0.9295 | 0.9241 | +1.41 |
| multilingual_pooled | 49146 | 6 | 1.2608 | 1.8480 | -0.5873 [-0.8086, -0.3966] | 0.5830 | 0.4839 | +46.54 |
| panel dsml50k | 52563 | 9 | 0.8892 | 1.0650 | -0.1758 [-0.2929, -0.0734] | 0.7325 | 0.7347 | -1.38 |
| panel full_a | 14858 | 2 | 1.3638 | 1.6542 | -0.2904 [-0.3577, -0.2356] | 0.6193 | 0.5942 | +8.44 |
| panel full_b | 34878 | 5 | 1.2335 | 1.5936 | -0.3601 [-0.5049, -0.1839] | 0.6321 | 0.5976 | +14.52 |
| panel old_confirm | 185565 | 26 | 0.4376 | 0.5194 | -0.0818 [-0.2036, +0.0205] | 0.7875 | 0.7756 | +14.72 |

L1 gate: overall_d_kl32_hi_lt_0 = True, buckets_worse_beyond_ci = ['code', 'finance', 'general', 'math', 'science'], no_bucket_worse = False, all_panels = True, pass = False
