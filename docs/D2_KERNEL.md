# D2 e4m3-lattice expert GEMV (stage S4)

Branch `d2-lattice`, worktree `~/v41-d2`, forked from `f3b353b`. Bench only: nothing here is wired into the
model path. Plan context: the combined-arms compression plan (private planning notes) §3 (ledger row 15,
per layer 2 MXFP4 / 4 Q2_K / 8 IQ2_XS / 110 IQ2_XXS / 164 IQ1_M) and §4 (gate G2).

| file | what |
|---|---|
| `cuda/tools/d2/d2_ref.py` | CPU reference (numpy, run with `python3 -I`): ggml-semantics quantizers, D2 pack/unpack, table decode, grid re-fit sweep, golden writer, self-test |
| `cuda/tools/d2/d2_grids.npz`, `cuda/kernels/v41/v41_d2_grids.h` | generated grids (ggml IQ2 grids with re-fit magnitudes, IQ1 grid as is) |
| `cuda/kernels/v41/v41_d2_mma.cuh` | format constants, shared-memory table builder, `k_d2m` (decode GEMV), `k_d2h` and `k_d2p` (measured variants), `k_d2_dequant` (golden decode) |
| `cuda/tests/gate_d2.cu` | gate: table and decode vs Python bit-exact, GEMV vs fp64, M=1..8 identity, bandwidth bench, `--prof` for ncu |
| `docs/d2/` | refit JSON and logs, bench logs |

## 1. Verdict

**G2 as written is not met; every format and pass is in the 130-170 GB/s "accept" band at M=1, and M=1..8
bit-identity passes.** Best fixed configuration of `k_d2m` per format and pass, final clean run (stream read
232-236 GB/s, `k_kqm` Q2_K control 204-206 GB/s in the same process):

| format (bpw) | gate\|up M=1 | gate (≥170) | down M=1 | gate (≥150) | weights/s gate\|up |
|---|---:|---|---:|---|---:|
| IQ2_XXS (2.0625) | 155.7 | miss | 147.4 | miss by 1.7% | 604 G |
| IQ2_XS (2.3125) | 167.6 | miss by 1.4% | 164.5 | pass | 580 G |
| IQ1_M (1.75) | 140.1 | miss | 138.7 | miss | 640 G |
| control Q2_K `k_kqm` (2.625) | 205.7 | — | 202.9 | — | 627 G |

GB/s understates D2: what decode pays for is time per weight, and **D2 streams weights at the same rate as the
Q2_K control (580-640 vs 627 G weights/s)** with 22-33% fewer bytes. Through the plan's §4.3 step model (2.155 GB
of routed experts per token; byte split ~45% IQ1_M, ~42% IQ2_XXS, ~13% top tiers at ~180) the mix runs at
~149 GB/s → 14.5 ms experts → ~39.2 ms step → **~25.5 tok/s AR at 8k**, the 150 GB/s row: inside the plan's
"accept at −1 to −3 tok/s". No F-B / F-A fallback is triggered.

Correctness: the shared-memory tables match Python bit for bit. GPU decode matches the CPU reference bit for bit
on w1/w3/w2 for all three formats (0 of 11,796,480 values different per tensor; golden uses real V4.1 shapes
2304×5120 and 5120×2304, imatrix-weighted). The GEMV against an fp64 reference of the same dequantized weights
is 0 of 36,864 (gate|up) and 0 of 40,960 (down) outside tolerance max(2e-3·rms, 2 bf16 ulp). Max abs error is
0.0154 on rms 1.25-1.29 for gate|up and 0.0078 on rms 0.85-0.89 for down, which is bf16 output rounding. M=1..8
(MT=M and MT=8 units, both scale modes) vs per-token MT=1: 0 values different in all 32 cases per pass and
format.

## 2. Format

All three formats keep ggml's information content and bit budget exactly (IQ2_XXS 2.0625, IQ2_XS 2.3125,
IQ1_M 1.75 bpw). A D2 tensor is a lossless re-layout of a ggml tensor plus a re-fit grid: `d2_ref.py`
converts ggml blocks to codes to D2 and back bit-exactly, and its ggml-semantics dequant matches llama.cpp's
`dequantize_row_{iq2_xxs,iq2_xs,iq1_m}` on 0 of 147,456 values different.

**Grids.** The ggml IQ2 grids are built on magnitudes {8, 25, 43}; 25 and 43 are not e4m3 values. D2 keeps the
grid patterns and replaces the three magnitudes with e4m3-exact ones, so every table entry is directly an
mma A-operand byte (sign-magnitude, so the sign is the top bit). Chosen: **(10, 28, 48)** for both IQ2_XXS and
IQ2_XS. IQ1_M's values (ternary ±1/0 shifted by ±1/8 → {±0.125, ±0.875, ±1.125}) are already e4m3-exact:
**D2 IQ1_M is ggml IQ1_M bit for bit**, no re-fit.

**Scales** are applied in fp32 per mma: `m = fmaf(f, A, B)` with `f` = 1.0f with the 4-bit (IQ2) / 3-bit (IQ1_M)
sub-scale ORed into the mantissa; IQ2 `A = 4d, B = -3.875d` gives `(0.5 + s) d / 4`, IQ1_M `A = 16d, B = -15d`
gives `(2s + 1) d`. Exact in fp32, so the dequantized weights are exactly representable.

**Sign re-coding (IQ2).** ggml's 7 stored sign bits b0..b6 (b7 = even parity) become c = b0 b1 b2 p b4 b5 b6 with
p = b0^b1^b2^b3. Signs 0..3 then depend only on c0..c3 and signs 4..7 only on c3..c6, so each 4-weight half of an
8-weight grid entry is one contiguous 12/13-bit table index (grid index + 4 sign bits).

**Fragment order.** Rows in 16-row tiles, K in 256-weight superblocks, `idx = tile * nsb + sb`. mma step j
(0..15) covers weights 16j..16j+15 = ggml entries 2j (lanes t = 0, 1) and 2j+1 (t = 2, 3); lane 4g+t holds rows
g and g+8, weights 16j+4t..+3. Planes per idx (all 16-byte aligned, every warp load reads ≥128 contiguous bytes):

| format | bytes / idx (16 rows × 256) | layout |
|---|---|---|
| IQ2_XXS | 1056 | E 1024 B: `[b 0..7][g 0..7][4 u32: (g,2b) (g,2b+1) (g+8,2b) (g+8,2b+1)]`, u32 = entry 2j (15 b) \| entry 2j+1 << 15 \| 2 bits of the 4-bit block scale << 30; D: `[g] d_g \| d_g+8 << 16` (fp16) |
| IQ2_XS | 1184 | E as above with 16-bit entries; S: `[g] u64 row g, u64 row g+8` (16 × 4-bit step scales); D as above |
| IQ1_M | 896 | E 768 B: `[c 0..2][g][p 0..1][4 u32]`, per (row, p) a 192-bit stream of 12-bit entries (grid11 \| shift sign); S: `[g] u64 row g, u64 row g+8` (16 × 3-bit scales, fp16 d at bit 48) |

**Tables** (shared memory, built once per CTA from a 32 / 64 / 32 KiB global blob): IQ2_XXS `u32 T[h][4096]`,
IQ2_XS `T[h][8192]`, IQ1_M `T[idx12][h]`; each u32 is 4 e4m3 bytes = one A-fragment register with signs and the
IQ1 shift folded in. Per 4 weights a lane does `SHF` (funnel rotate the word so the field lands at bit 2/3) +
`LOP3` (mask, OR half base) + `LDS [R+UR]`. No int8 negate, no conversion.

**Why not the PRMT ternary LUT for IQ1_M.** The plan suggested 2-bit ternary codes expanded by a register PRMT
LUT to avoid a 64-128 KiB replica. With the shift sign folded in, IQ1_M needs 2048 × 2 entries × 2 halves ×
4 B = 32 KiB, the same as IQ2_XXS, one LDS per 4 weights. The PRMT path needs the 8 ternary codes unpacked (the
grid is indexed, not bit-packed per weight) plus the shift: more ALU per weight than one LDS, and the 32 KiB
table already leaves 2 CTAs/SM. Not built.

### 2.1 Grid re-fit error (CPU, `d2_ref.py refit`)

Gaussian rows 128 × 4096 (and Student-t5 rows), ggml-style quantizer (parity flip, σ sweep, LS refine, 4-bit
scale against fp16 d, re-assign), same quantizer for stock and re-fit grids. Relative error ε = Σw(x−x̂)² / Σwx².
Search weights and metric must match: the first sweep searched with ggml's no-imatrix x² weights but scored
unweighted MSE, which flatters the re-fit grids (−6%); kept as `refit_mixed_metric.log` for the record only.

| setting (search = metric) | format | stock ε | (10, 28, 48) | best triple | t5 rows, (10,28,48) |
|---|---|---:|---:|---|---:|
| uniform | IQ2_XXS | 0.10720 | 0.10682 (−0.36%) | (9, 26, 44) −0.38% | +3.75% |
| uniform | IQ2_XS | 0.08104 | not in top set; all candidates within −0.21..+0.20% | (6.5, 20, 36) −0.21% | best −4.47% (7.5, 24, 44) |
| x² (ggml default) | IQ2_XXS | 0.02872 | 0.02690 (−6.32%) | (6.5, 18, 30) −8.85% | — |
| x² (ggml default) | IQ2_XS | 0.01913 | 0.01802 (−5.78%) | (6.5, 18, 30) −8.06% | — |
| any | IQ1_M | — | grid already e4m3-exact | loss 0 | — |

Gate "≤3% loss vs ggml grids" passes: under uniform MSE the re-fit is neutral (±0.4%), under ggml's own
weighting it is 6-9% better. Heavy-tailed (t5) rows under uniform MSE are mixed (−4.5% to +3.75% depending on
the triple). (10, 28, 48) was picked as the triple that is near-best in both consistent settings on Gaussian
rows; the real choice should be re-run on imatrix-weighted real expert rows when the quantizer runs (a header
regenerate, no kernel change: the kernel is level-agnostic).

**Re-fit on real rows (integration item 1, 2026-11-24, `d2_ref.py refit-real`, `docs/d2/refit_real.{log,json}`).**
The sample is the master MXFP4 experts of layers 5, 20 and 35. Per layer it takes 7 experts: the top 3 by s03
saliency plus 4 random experts with ≥ 64 calibration tokens. Each tensor contributes 64 random rows, so the
sample is 63 tensors (w1/w3/w2). The s03 bank's per-expert mean x² (x2_in for w1/w3, x2_mid for w2) is the
imatrix. It is used both as the quantizer's search weights and as the metric, ε = Σ imat·(x−x̂)² / Σ imat·x².
The run screened 212 triples on 13 tensors × 16 rows, then evaluated the top 6 plus the incumbents on all 63
tensors. "Paired" is the mean per-tensor change, with a bootstrap 95% CI.

| format | stock ε | (10, 28, 48) (previous header) | picked | runner-up |
|---|---:|---:|---|---|
| IQ2_XXS | 0.05111 | 0.05245: **+2.62% pooled**, paired +0.17%, worse on 25/63 | **(8, 24, 44)**: −2.85% pooled, paired −0.51% [−0.66, −0.38], worse on 0/63 | (9, 26, 48) −2.55% |
| IQ2_XS | 0.03693 | 0.03804: **+3.01% pooled**, paired +1.36%, worse on 63/63 | **(10, 32, 60)**: −3.53% pooled, paired −0.99% [−1.17, −0.85], worse on 0/63 | (9, 28, 52) −3.15% (paired −1.05%) |
| IQ1_M | 0.10670 | e4m3-exact as is | — | — |

Honest reading:

- The "6-9% better" Gaussian x² result does not transfer to real rows. On real imatrix-weighted rows the gain
  of the best e4m3 triple over ggml's stock {8, 25, 43} is about 3% pooled and 0.5-1% per tensor.
- The previous header triple (10, 28, 48) is 2.6-3.0% **worse** than stock on real rows.
- The landscape is narrow: (8, 26, 44) is +0.9% / +0.7% worse on every tensor, while (8, 24, 44) is the best
  XXS triple.
- The synthetic −6% was a metric artefact. Its search weights were ggml's no-imatrix x², and the score was
  under the same x², on Gaussian rows whose x² weighting has no counterpart in real activations.

The header is regenerated to XXS (8, 24, 44) and XS (10, 32, 60), and the two formats now use different
triples. Everything that matters is the D2 grid being **e4m3-exact at no loss vs ggml**: the gate (≤ 3% loss)
passes with a small gain, not a 6% one.

## 3. Kernel

`k_d2m<F, MT, Unit, RT, PF, SM>` is `k_kqm`'s structure with the decode replaced: 256 threads = 8 warps, one
16-row tile per warp (RT tiles per warp), 128 rows per CTA, grid (rows / 128, units). x (e4m3) and its per-32
fp32 scales are staged in shared memory exactly as `k_kqm` stages them. Per superblock a lane issues one 16 B
coalesced load per plane, prefetched one superblock ahead, then 16 mma steps. IQ2_XXS chains two mmas per
32-weight block (the block scale is shared); IQ2_XS and IQ1_M run the two 16-weight halves as separate D0/D1
and combine `fmaf(s01, D1, s00 * D0)`. SM = 0 distributes each lane's quarter of the sub-scales by `shfl`,
SM = 1 recomputes them on the fly (fewer shuffles, more ALU; SM = 1 is faster on the IQ2 formats).

**Bit-identity across M.** Each output column's arithmetic (mma column, scale, x scale, fp32 accumulation in
ascending superblock order, bf16 rounding) does not depend on how many tokens share the unit. Tested: MT = M and
MT = 8 launches against per-token MT = 1 for M = 1..8, both scale modes, both passes, all formats.

**Measured variants that did not help** (kept in the header for the record, not for integration):

- `k_d2h`: e4m3 `mma.sync` is **emulated on sm_110a**: ptxas lowers each `m16n8k16.e4m3` to ~6
  `F2FP.F16.E4M3.UNPACK_B` + 2 `HMMA.1688.F32` + ~2 `FADD` (same in `k_kqm`). `k_d2h` stages x once as f16
  and unpacks only A (2 F2FP per 4 weights) into one native `HMMA.16816.F32`. Bit-identical to `k_d2m`, but
  0-10% slower at M=1 and much slower at M ≥ 5 (larger x stage → 1 CTA/SM at MT=8).
- `k_d2p`: persistent grid (table loaded once per CTA, contiguous work items, x restaged per unit change), with
  optional KS = 2 split of each tile's superblocks over two warps reduced in fixed order. 5-15% slower than
  `k_d2m` at M = 1. The per-CTA prologue (32-64 KiB table copy) is not the bottleneck.

## 4. Results

Raw logs: `docs/d2/bench_final.log` (two benches in one lane job, agree within ±3%), earlier runs
`bench_run1.log` / `bench_run2.log`; these used placeholder levels (8, 24, 44), and bandwidth does not depend on
the levels. Pools of 48 experts with 6 experts per launch and rotating sets: gate|up 248-327 MB, down
124-164 MB. Table: GB/s of `k_d2m` with the per-format best scale mode (SM1 for IQ2, SM0 for IQ1_M gate|up), RT1;
the M=1 down column is the best RT.

| format / pass | M=1 | M=2 | M=3 | M=4 | M=5 | M=6 | M=7 | M=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ2_XXS gate\|up | 155.7 | 142.5 | 141.5 | 139.8 | 138.2 | 136.4 | 133.0 | 122.4 |
| IQ2_XXS down | 147.4 | 134.2 | 131.3 | 127.9 | 127.5 | 124.1 | 118.0 | 113.4 |
| IQ2_XS gate\|up | 167.6 | 156.3 | 150.6 | 149.1 | 145.9 | 145.3 | 140.9 | 146.5 |
| IQ2_XS down | 164.5 (RT2) | 141.1 | 137.5 | 132.4 | 128.8 | 127.3 | 116.2 | 122.3 |
| IQ1_M gate\|up | 140.1 (SM0) | 133.6 | 131.8 | 130.6 | 129.1 | 126.7 | 126.2 | 122.6 |
| IQ1_M down | 138.7 (RT2) | 123.1 | 118.1 | 118.2 | 115.5 | 115.0 | 113.5 | 108.6 |

The persistent `k_d2p` KS1 is the better down kernel at M ≥ 4 for IQ1_M and IQ2_XXS (121-123 / 130-134 GB/s);
`k_d2m`, `k_d2h` and `k_d2p` KS1 produce identical outputs, so the dispatcher may pick among them per
(format, pass, M). `k_d2p` KS2's two-half reduction changes 4-10 of ~40k outputs by one bf16 ulp; it is
M-identical within itself, but if used it must be used for every M of that (format, pass), or spec != AR.

**Bottleneck** (ncu `--set full`, IQ2_XXS / IQ1_M gate|up and IQ2_XXS down at M=1, `docs/d2/ncu_run.log`).
DRAM is at 29-37% of peak during the kernel. Issue slots are 51-53% busy at IPC 2.05-2.14 with the ALU pipe 53-55%
active. Achieved occupancy is 31%: 122 registers cap it at 2 CTAs × 8 warps per SM. Warp stalls are spread over
long_scoreboard 23-43%, not_selected/selected ~30%, short_scoreboard/MIO (table LDS) up to 13% and
math-pipe throttle ~10%. There is no single wall: it is an instruction-issue plus latency budget at low
occupancy. Root cause: **sm_110a has no native e4m3 mma.sync.** Each `m16n8k16.e4m3` becomes ~10 SASS
instructions (6 F2FP unpacks + 2 HMMA.1688 + 2 FADD), so the loop runs ~3.4 instructions per weight against the
plan's 1.5-1.9 estimate. `k_kqm` pays the same tax but on 2.625 bpw, hence its higher GB/s at the same weight rate.
The f16-HMMA restructure (`k_d2h`) halves the unpack count but needs a 2× x stage and did not gain. That
points to ALU decode + latency, not the tensor pipe, as the limit.

**What would move it** (not done; item 7 below): 3 CTAs/SM via a ≤80-register variant (IQ1_M is at 114),
deeper prefetch on the 9-superblock down pass, or a non-mma M=1 path. Expected +5-15%, uncertain.

## 5. Integration plan

Day estimates are for one engineer-agent with the lane available. Every step keeps the existing `k_kqm` path
as the md5 control.

| # | work item | detail | days | gate |
|---|---|---|---:|---|
| 1 | **Converter** (offline) | `d2_ref.py` pack path → a C++/numpy tool that reads the quantizer's ggml blocks (or codes), applies the sign re-code and the D2 fragment re-layout per expert, writes D2 tensors + one table blob per format into the build's safetensors (4-byte alignment trap: pad planes to 16 B). Re-run `refit` on imatrix-weighted real expert rows first; levels are a header regenerate | 1.5 | round trip ggml → D2 → ggml bit-exact on every expert; `k_d2_dequant` vs llama.cpp dequant 0 diffs on a sample per layer |
| 2 | **Pool dispatch** | 3-4 typed contiguous id-range pools per layer (MXFP4 \| Q2_K \| IQ2_XS \| IQ2_XXS \| IQ1_M, small pools merged by promoting to the next format up), experts renumbered and router rows permuted at build time. The unit builder already groups (token, expert) pairs into units; split units by pool id range and launch one kernel per (pool, pass) with its own `units`/`units_n`, `KQTab` and table pointer (`k_d2m` already takes the table as a kernel arg; tables are 128 KiB total, resident). Down pass reads the gate\|up outputs of all pools, so pools only change launch count: +3 launches × 2 passes × 40 layers = 240 per token, inside the CUDA graph | 2-3 | md5-identical to single-pool on a Q2_K-only build; then per-pool vs single-format golden |
| 3 | **Tier rungs** T(Q2_K\|IQ1_M), T(Q3_K\|IQ2_XXS) | w1/w3: the top 768 of 2304 rows on the higher grid = row-range split at a 256-row boundary, i.e. two launches on disjoint `tile` ranges (`k_d2m` already selects rows by tile; add a `tile0` offset arg). w2: K split at the same boundary; the second sub-GEMV must add into the first's partial **in a fixed order in registers** (one kernel templated on two formats per K range), not via a second launch that rounds to bf16 twice | 2 | bit-exact vs the CPU reference of the mixed tensor; M=1..8 identity |
| 4 | **Router over 384 rows + miss telemetry** | bf16 router GEMV over all 384 rows (fp32 scores), noaux_tc bias selects among resident ids (mask from `slot_of[40][384]`), unbiased sigmoid weights; log the unmasked top-6 to a ring for the cold-tier stats. +78.7 MB per token | 1 | determinism (spec == AR md5), mask == pure function of token history |
| 5 | **Model wiring + graph** | replace `k_kqm` launches for the routed experts with the pool launcher; capture in the existing graph; spec verify widths M = 2..8 use the same kernel (bit-identical) | 1-2 | spec == AR md5 on the zenith prompts; decode tok/s vs the §4.3 model |
| 6 | **D2 prefill** | tcgen05 `k_kqt` pattern: decode each D2 tile once per 128 rows into smem (the table LDS is the same), then UMMA | 3-5 (can follow v1) | 8k prefill ≥450 tok/s; fallback: `k_d2m` with MT=8 tiles (~0.35× of `k_kqt`) |
| 7 | **Kernel follow-ups (optional)** | (a) register-budgeted IQ1_M variant (114 regs now): drop the shuffle path, test 3 CTAs/SM with a 32 KiB table; (b) 2-superblock-deep prefetch for the down pass (K = 2304 = 9 superblocks, ramp exposed); (c) a dp-style M=1 path that skips the emulated e4m3 mma (fp32 FMA on f16-unpacked A) — only if (a)/(b) fail | 2-3 | +10% on IQ1_M / down |

### 5.1 Status (branch d2-lattice; updated as items land)

| # | status | evidence |
|---|---|---|
| 1 | **PASS** | `tools/d2/d2_convert.py` (convert / verify / testbuild / golden / sidecar). Real experts (layers 5 and 35, one teacher expert each, every format, nsig 1): 18 matrices, every round trip ggml → D2 → ggml bit-exact; `verify` PASS. The IQ1_M real experts decoded through llama.cpp's own `dequantize_row_iq1_m` equal the D2 golden on 70,778,880 of 70,778,880 values. IQ2 at the D2 levels has no llama.cpp counterpart, so that chain is checked in two links: python == llama.cpp at stock levels (0 / 147,456 per format), and `k_d2_dequant` == python (GPU, gate_d2 `--golden`). Grid re-fit on real rows: §2.1, levels XXS (8, 24, 44) and XS (10, 32, 60). GPU (`gate_d2 --golden`, after the k_d2m inner loop moved into `d2m_tile`, which the rung kernels share): `k_d2_dequant` == python on the synthetic golden at the new levels and on both real-expert goldens. That is 0 differences on every w1/w3/w2 of all three formats, 11,796,480 values each, and the tables are host == python bit-exact. GEMV M = 1..8 == M = 1 bitwise in all variants, and every M = 1 result is within fp64 tolerance. The bench after the refactor: k_d2m M = 1 SM1 runs IQ2_XXS 157 / 146, IQ2_XS 165 / 155 and IQ1_M 149 / 136 GB/s (gate\|up / down), against k_kqm Q2_K at 202 / 200. That is within run-to-run spread of the pre-refactor `bench_final.log` (156 / 145, 168 / 152, 132 / 126). Logs: `docs/d2/item1_*.log` |
| 2 | **PASS** | `ExpertTab.pools[8]` (lo, hi, fmt per pass, D2 table), `k_pool_split` (contiguous unit runs per pool, binary search), one launch set per (pool, pass). The down pass reads every pool's gate\|up rows and k_combine is unchanged. Gate (`tests/gate_d2_pool.cu` A): md5 of the routed output, legacy single format vs 4 pools, on Q2_K-only, Q2_K/Q3_K and MXFP4-only layers at M = 1..8, 16, 64. Then B: a mixed 28-expert layer, per pair vs the direct single-kernel launch, verify == AR at M = 2..8, 16, 32, pool-split invariance. Result: A 0 differ, md5-identical at all 10 widths on all three layers. B1 48 pairs, 0 gate\|up and 0 down values differ (MXFP4 pairs covered by A/B2). B2 0 token rows differ. B3 5 pools vs the same layer split to 8: md5-identical. The first run reported a vacuous PASS (the A/B/C selector switched every test off); with that fixed, B3 overflowed `pools[MAX_POOLS]`. B3 now splits a 5-pool layer, and `moe_routed` aborts above MAX_POOLS. Log: `docs/d2/item23_gate_d2_pool.log` |
| 3 | **PASS** | `k_d2r13<QT, F>` (w1/w3: tiles below R on the K-quant hi part, the rest on D2) and `k_d2r2<QT, F>` (w2: the K-quant sum over superblocks [0, R/256) and the D2 sum over the rest, both in registers, combined as bf16r(kq_value + d2) in one fixed order); six (K-quant, D2) pairs instantiated. Gate (C): rows vs k_kqm / k_d2m, the zero-hi / zero-lo down split bitwise, mixed vs fp64, M = 1..8 identity, M = 1 bandwidth. Result, both T(Q2_K\|IQ1_M) and T(Q3_K\|IQ2_XXS) at R = 768: hi rows == k_kqm and lo rows == k_d2m, 0 / 36,864. Down with zero-lo == k_kqm (K = 768) and zero-hi == k_d2m (K = 1536), 0 / 40,960. Mixed down within fp64 tolerance, 0 out. M = 1..8 == M = 1 bitwise. Down M = 1 runs at 148.7 / 148.6 GB/s |
| 4 | **PASS** | `RouteMask{slot_of, ring, head, cap}` on `k_router_p` (permuted-gate path only, aborts otherwise): the biased score selects among resident rows (non-resident → −inf, ties to the lower row), the unbiased sqrtsoftplus score of the chosen rows weights, and the output is `slot_of[row]`. The telemetry ring holds the unmasked top-6 rows per token; `k_ring_advance` moves the head by M after the call (a graph-safe device counter). Gate (`tests/gate_d2_router.cu`): identity mask == unmasked, bitwise; 288/384 resident with identity and permuted slots == the host reference over the kernel's own scores; ring == host top-6 with wrap; M rows == M = 1 rows. S7 `route_budget` refuses a masked router (not composed yet). Result: R1 0 of 9 widths differ (M = 1..8, 64). R2 0 of 468 (w, idx) differ from the host reference with identity and with permuted slots, and 0 non-resident picks. R3 0 mismatching ring states over 5 calls with a wrap; on the random gate, 1.46 of the 6 unmasked picks per token fall outside the 288. R4 0 differ (`docs/d2/item4_gate_d2_router.log`) |
| 5 | **PASS** (unit + full model; perf not yet A/B-measured) | Loader: per-layer pools from `thor.json["pools"]` or `V41_D2_SIDECAR=DIR`, a 384-row gate + `ffn.gate.slot_of`, the build's own `d2.table.*`, K-quant pools repacked for k_kqm, and the telemetry ring via `V41_ROUTE_TELE=CAP` (dumped at exit). Pools run inside the existing decode / verify graphs (no new host sync). Test on A192: arm 0k (V41_KQT=0, the k_kqm md5 control) vs arm 1 (3 pools per layer + the 384-row masked teacher gate); this must be md5-identical, no-spec and spec K = 1..4. Arm 2 puts D2_IQ2_XXS / IQ2_XS / IQ1_M experts and one tier rung in layers 5 and 20 and is gated on spec == AR for K = 1..4, `--repeat` determinism and decode == prefill. Before relying on the sidecar, A192's 192 gate rows and biases were checked byte-equal to the teacher rows at the keepset (layers 0, 5, 39, and every layer in the sidecar writer). **Result** (`docs/d2/item5_wiring_summary.txt`):
arm 1 is md5-IDENTICAL to arm 0k, no-spec and every K, with spec == AR for K = 1..4.
Arm 2 (D2 + rung slots live in layers 5 and 20, serving the build's table, which differs from the header) passes:
spec == AR for K = 1..4 (verify widths 2..5); 3 `--repeat` runs identical; decode == prefill at 17 positions,
0 gross and 0 near-tie. The text is coherent.
Telemetry with 192 of 384 resident: 30.1% of the unmasked top-6 picks fall outside the resident set
(44,000 token-layers), which is the A192 prune's miss rate.

Speed: one run per arm, not an A/B. No-spec runs 19.25 tok/s on arm 0k, 17.95 on arm 1 and 18.16 on arm 2; spec
K = 3 runs 24.0 / 21.2 / 20.0. The pooled arms look ~5-10% slower: that is +2 pools' launches per pass and the
384-row router. This needs a repeated A/B before S5.

Also seen: tok/verify differs between arm 0k and arm 1 at K = 2, 3 (1.88 / 2.00, 2.25 / 2.31) while every emitted
token is identical. The drafter's proposals are not bit-stable across these runs; cause not yet isolated |

Total to a D2-serving v1 (items 1-5): **7.5-9.5 days**; with prefill (6): 10.5-14.5; follow-ups (7) optional.

Cold-tier promotion ring (§4.2 of the plan, 4-6 days) is independent of D2 except that its slots hold IQ2_XXS
D2 tensors (same converter output) and the pool for slots must be the IQ2_XXS pool.
