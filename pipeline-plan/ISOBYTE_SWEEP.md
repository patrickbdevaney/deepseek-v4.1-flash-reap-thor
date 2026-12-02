# Iso-byte sweep: how to spread bits over 384 experts on one Thor

Status: design, 2026-11-18. Design work and CPU tooling only. Nothing in this document comes from a GPU run made for the sweep.
Tooling: `ops/isobyte/` (budget.py, solver.py, qerr_probe.py, sensitivity.py, gates.isobyte.json). Tests: `ops/tests/test_isobyte.py`.

**Markers.** `[M]` = measured or proven, from a header, a log or an artifact, with the source named. `[X]` = extrapolated: a proxy, a model, or an estimate.
Every solver prediction is `[X]` until the P1 probes calibrate it (section 4).

## 0. The question and the answer so far

Pruning an expert gives it 0 bits. At a fixed byte budget the question is how to spread bits over the 40 × 384 routed experts. Each expert takes one level:

- PRUNED (0 bits);
- 1.5–2.1 bit (IQ1/IQ2, KT2);
- 2.6–3.4 bit (Q2_K, Q3_K, IQ3);
- MXFP4 (4.25 bit), the lossless master truth.

Every level is quantized once, from the MXFP4 source. Nothing is quantized upward from FP4.

The budget is held fixed at the shipped A192's experts + router rows, 96,161,034,240 B `[M]`. That is the one allocation proven to serve on this Thor at 1M context with the drafter and vision loaded. Five conclusions follow.

1. **The byte line closes only from 192 to about 320 kept experts.** "384 experts at 1.4 bpw" does not exist. The budget allows 1.413 bpw, and the smallest real format, IQ1_S, is 1.5625 `[M]` (section 1).
2. **On the existing evidence the prune term dominates A192's loss.** Pruning to 192 costs kl32 0.441; requantizing to 2.83 bpw adds only 0.078 (confirm split, `s10/final/results.json`) `[M]`.
   - The dom work shows the 192 boundary is steep. Swapping just 8 of A192's experts per layer costs +0.08 general kl32, and 16 swaps cost +0.25 (`docs/domain/paper/notes/measured.md` D2a) `[M]`.
   - So keeping more experts at fewer bits should win. That is a prediction `[X]`.
3. **The proxy, fit on the 14 measured s04 arms, puts the iso-byte optimum at 256-288 kept experts around 1.9-2.1 bpw, not at 192** `[X]`.
   - Its predicted weighted kl32 is 0.25–0.28, against 0.48 for A192, and multilingual roughly halves.
   - The optimum's location is NOT robust: over gamma x0.5–x2 and two error laws it moves from 192 to 320 (section 3.4). The GPU sweep therefore carries 192/224/256/288, and P1 pins gamma first.
4. **The runtime, not the allocator, is the binding constraint on the CUDA server.** Below Q2_K (2.625 bpw) it has only KT2, which streams at 21–26% of bandwidth on the generic kernel `[M]`.
   - The quality-best CUDA allocation therefore costs about 3× the expert decode time, roughly 26 → 15 tok/s AR `[X]`.
   - A fast sub-2.6-bit expert kernel (KT2 fast path, or an IQ2-class decoder on the k_kqm design) is the gating engineering item (section 6).
5. **The bar, Qwen3.8-Flash-Next NVFP4, is a 125B-total / 6B-active model.** It decodes at 34.8–46.7 tok/s on Thor (community vLLM image) `[M, third party]`.
   - We will not match it on AR speed: 16.4B active against 6B.
   - The comparison that can be won is quality per resident byte, on paired task suites in one harness (section 5).

## 1. Byte model (from real headers: `budget.py measure` → `ops/isobyte/out/budget.json`)

**Header checks.** `budget.py` asserts each of these; all pass `[M]`:
- every one of the 15,360 teacher experts is 18,800,640 B of MXFP4;
- the index `total_size` equals the sum of the tensors in the headers;
- every A192 `qweight` equals n_keep × rows × row_bytes(alloc type);
- every L3 GGUF `ffn_*_exps` tensor equals n_e × rows × row_bytes(type);
- A192 routed experts total 96,082,329,600 B.

### 1.1 Bytes per expert, per level (one expert = 3 × 2304 × 5120 = 35,389,440 weights)

| level | bytes / expert | bpw | CUDA server | GGUF fork | measured M=1 CUDA GB/s (gate\|up / down) |
|---|---:|---:|---|---|---|
| PRUNED | 0 | 0 | yes | yes | n/a |
| IQ1_S | 6,912,000 | 1.5625 | no | yes | none |
| IQ1_M | 7,741,440 | 1.75 | no | yes | none |
| IQ2_XXS | 9,123,840 | 2.0625 | no | yes | none |
| KT2 (+fp16/128) | 9,400,320 | 2.125 | yes | no | 60.5 / 48.4 (generic) |
| IQ2_XS | 10,229,760 | 2.3125 | no | yes | none |
| IQ2_S | 11,335,680 | 2.5625 | no | yes | none |
| Q2_K | 11,612,160 | 2.625 | yes | yes | **220.7 / 211.1** (k_kqm) |
| Q2_K gate\|up + Q3_K down | 12,810,240 | 2.896 | yes | yes | — |
| IQ3_XXS | 13,547,520 | 3.0625 | no | yes | none |
| KT3 | 13,824,000 | 3.125 | yes | no | 88.0 / 70.4 (generic) |
| Q3_K / IQ3_S | 15,206,400 | 3.4375 | Q3_K yes | yes | **220.7 / 203.1** (k_kqm) |
| MXFP4 (source) | 18,800,640 | 4.25 | yes | yes | 176.1 / 152.5 (hw cvt) |

- Bytes are exact block arithmetic, checked against headers `[M]`.
- Bandwidth sources: `ops/logs/q2/gate_kq_fast.log` and `results/logs/s08_gemv_bench.log` `[M]`.
- Forbidden for experts: Q4_K and above, because they quantize upward from FP4 (`budget.forbidden`).

### 1.2 Fixed (non-expert) terms

| term | CUDA server (thor-v1 A192 + overlay) | GGUF fork (s09 L3 types) | source |
|---|---:|---:|---|
| dense path: attention/MLA + indexer + compressor, shared expert, embed, head, HC, Engram small tensors, norms | 9.02 GiB FP8/BF16, **6.71 GiB with the NVFP4 overlay** (overlay 3.67 GB replaces 6.53 GB of FP8; plus 0.37 GB NVFP4 head copy for the two-stage head) | 7.63 GiB (Q8_0 attn, Q6_K shared/embed/head, F32 HC) | headers `[M]` |
| router rows | 10,248 B per kept expert (0.073 GiB at 192, 0.147 at 384) | same | headers `[M]` |
| DSpark drafter (`mtp.*`, 128 experts, unpruned) | 7.39 GiB | 7.43 GiB (sidecar) | headers `[M]` |
| vision tower + aligner | 0.90 GiB | 0.91 GiB (mmproj) | headers `[M]` |
| KV + engine state at seqmax 1,048,576 | 1.66 GiB | F16 KV about 5 GiB | `[M]` engine log `s08_ctx1m_A192.log`; GGUF `[X]` |
| runtime reserve (CUDA ctx, prefill chunk + Engram prefetch store, OS) | 8.0 GiB | 8.0 GiB | `[X]`; A192 + drafter + vision + state = 108.5 GiB has served under MemAvailable 117 GiB, about 8.5 GiB headroom `[M]` |
| Engram tables | 0 resident: 188.83 GiB NVMe row store, never compressed, quantized or pruned | 0 resident | headers `[M]` |

The envelope is 117 GiB, the idle MemAvailable on this Thor (115–118 measured) `[M]`.

### 1.3 Design points: uniform allocations, exact (`budget.py points`)

The budget is A192's experts + router rows, 96,161,034,240 B. "Uniform" means every kept expert of a layer shares a level, and two adjacent levels are mixed across *layers*, which is servable today on both runtimes.

| kept / layer | max bpw | CUDA server (servable levels) | GGUF fork | expert GiB | resident CUDA / GGUF (GiB) |
|---:|---:|---|---|---:|---|
| 384 | 1.413 | **does not fit** | **does not fit** (IQ1_S = 1.5625) | — | — |
| 320 | 1.696 | does not fit | 28 L IQ1_M + 12 L IQ1_S = 1.694 bpw | 89.32 | — / 115.06 |
| 288 | 1.885 | does not fit | 17 L IQ2_XXS + 23 L IQ1_M = 1.883 | 89.36 | — / 115.09 |
| 256 | 2.121 | does not fit (KT2 at 2.125 misses by 0.1 GB) | 9 L IQ2_XS + 31 L IQ2_XXS = 2.119 | 89.38 | — / 115.10 |
| 224 | 2.424 | 23 L Q2_K + 17 L KT2 = 2.413 | 17 L IQ2_S + 23 L IQ2_XS = 2.419 | 89.06 / 89.29 | 113.80 / 114.99 |
| 192 | 2.828 | 30 L Q2_K/Q3_K + 10 L Q2_K = 2.828 (= A192's bytes exactly) | same | 89.48 | 114.22 / 115.18 |

- Every row is `[M]` arithmetic.
- The "resident" column includes the drafter, vision and an 8 GiB reserve, and stays under the 117 GiB envelope in every row.
- `--budget envelope` gives the stretch case of 92.34 GiB of experts on CUDA. There 256 kept fits at 4 L Q2_K + 36 L KT2 (2.175 bpw) with a 0.49 GiB margin.
- Dropping the drafter frees 7.39 GiB. That buys about 0.1 bpw at 256 experts, at the cost of spec decode (33 → 26 tok/s).

## 2. What each step reuses (no fresh saliency or mask pipeline)

| step | reused artifact (`$V41_WORK`) | used for |
|---|---|---|
| byte model | teacher shard headers (Seagate `v41_staging/backbone` + NVMe shards 44–46); `thor/A192/*.safetensors` + `thor.json`; `thor/overlay_nvfp4/L*.safetensors`; `s09/L3/*.gguf`, `s09/dspark2`, `s09/mmproj` | section 1 |
| expert statistics | `s03/bank/L*.npz`: per-bucket `sum/sq/gat/cnt`, `x2_in/x2_mid` (imatrix), `fmax`, `n_tok`, HOPE `F_sum`; 4.43M calibration tokens, 9 buckets | prune cost, usage, imatrix |
| teacher | `s03/teacher/top32_*.npy`, `s03/routing/L*_{idx,w}.npy` (4,975,198 tokens) | every replay arm's KL target and re-routing |
| 0-bit side (priors) | `s04/keepset.json` (A192 `hope_sum_pf0`) as the anchor: every count ≥ 192 is a superset of it; `s04/masks/*.keep.json` (14 measured arms) + `s04/arbitration.json` (their screen kl32 per bucket) | anchor + proxy fit |
| guards | `s04/candidates.json` `guards.super_expert_candidates` (77, from banked `fmax`); `s04/position_protect.json` (1,618 entries) | never prune; super-experts pinned at MXFP4 |
| domain priors | `dom/d2/replay_anc/filter.json` + `measured.md` D2a (anchored swaps: domain −0.03 to −0.23 kl32; general +0.01 / +0.08 / +0.25 / +0.45 at k = 4/8/16/32); E2 (`docs/domain/E2_RESULTS.md`: `anc_k4/k8` and `anc_k4_tokq4` beat A192p on 9 of 11 domain pools) | the 192 boundary is steep, so extra slots should go to the next-ranked experts; domain masks become the anchor for domain variants (`--anchor <keep json>`) |
| quant error | `s07/alloc.json` `errors` (imatrix-weighted Q2_K/Q3_K/Q4_K RTN error, all 40 layers × w13/w2); new CPU probe `qerr_probe.py` for the other formats (section 4.1) | eps(level) |
| quant exchange rate | `s10/final/results.json`: thorA vs mxfp4_A per bucket (confirm) | gamma |
| paired references | `s10/final/replay/{thorA,mxfp4_A,random0,b128}/metrics` (per-token, confirm split) | every G2 comparison pairs against these; A192 is never re-run |
| level bank seed | Seagate `v41_staging/thor/POOL384` (all 384 experts in A192's per-layer K-quant types, 197 GB) | Q2_K gate\|up for 31 layers, Q3_K for 9, without requantizing |
| serving | `cuda/` server (per-layer formats, per-layer expert count discovered at load), llama.cpp fork + `--tensor-type-file` | sections 6 and 7 |

**Unavoidable new measurements, and why:**
- **Direct teacher-KL probes (GPU, P1).** Proxies have failed us twice before. Retained saliency mass mispredicted the D2 general cost: −0.03 predicted, +0.3–0.4 measured. Reconstruction improved under the heal while top-1 got worse. The quant/prune exchange rate gamma rests on one measured pair. The probes are the only way to price "one more expert at 2 bits" against "two more bits on an existing expert".
- **Kernel microbenchmarks for the low-bit formats (GPU, P0).** No CUDA-server kernel exists below Q2_K except the slow generic KT2. The llama.cpp IQ kernels have no Thor bandwidth number.
- **The L2/L3 inversion diagnosis (GPU, P0).** The 2.85-bpw L2 GGUF scored kl32 1.01, worse than the 2.46-bpw L3's 0.51 on the same rows `[M]`. A format or kernel defect of that size swamps any allocation effect (section 6.3).
- **Not needed:** a new saliency pass, new masks, or a new super-expert statistic. `fmax` is banked, and the 77 candidates are in `s04/candidates.json`.

## 3. Design points and what the solver suggests on the real stats

### 3.1 The proxy (solver.py)

The per-bucket unit is the share of the bucket's routed-expert statistic within its layer, each layer weighted 1/40 (`sum/layer`). Let s(L,b,e) be that share for expert e of layer L.

- **Pruning e** costs s(L,b,e): its gated output is gone, before re-routing.
- **Storing e at level l** costs eps_L(l) · s(L,b,e). eps_L(l) is the expert's imatrix-weighted relative error: gate|up plus down, the per-layer s07 Q2_K/Q3_K error scaled by the probe's format ratio.
- **Predicted kl32_b** = kappa_b · (P_b + gamma · Q_b), where P_b and Q_b sum those costs over pruned and kept experts.

**Validation on the 14 measured s04 arms** (screen split, `out/validate.json`) `[M]` for the fit, `[X]` for its use:

| statistic / normalization | median within-bucket Spearman | overall-kl Spearman | weakest bucket |
|---|---:|---:|---|
| `sum` / layer (chosen) | **0.78** | 0.83 | multilingual 0.56 |
| `sum` / model | 0.75 | 0.86 | vision 0.57 |
| `sq` / model | 0.62 | 0.76 | science 0.44 |
| `gat`, `cnt` | 0.77 | 0.66–0.67 | vision 0.57 |

- `sq` fails because super-experts dominate the squared statistic. A good mask removes only about 4e-5 of the model-wide energy.
- Multilingual is the weak bucket under every statistic. That is the same bucket where every criterion lost to random at 192.

**gamma**, the quant/prune exchange rate, is fit on thorA − mxfp4_A per bucket:
- text buckets come out at 0.51–0.54 (general, multilingual, agentic, code);
- math, science and finance at 0.28–0.33;
- vision at 0.00, because quantization barely moved vision (+0.0002 kl32);
- the median, 0.42, is used.

**This is one measured pair.** A second pair, GGUF L3 (2.46 bpw IQ) against mxfp4_A, would have Δkl32 ≈ +0.07 at *more* quant error than thorA. That disagrees with the eps-linear model. It sits on different rows (22 vs 26) and in a different runtime, so it is not used for the fit. `--eps-power 0.5` (kl ∝ error amplitude) is the alternative the probes decide.

### 3.2 Guards and anchor (all reused)

- The 77 super-expert candidates are pinned at MXFP4 and never pruned.
- The 1,618 position-protect entries are never pruned.
- Every layer keeps ≥ 192 experts. That is the owner's floor.
- A192's keep-set is the anchor. Additional slots go to the next experts by proxy cost, so every candidate is a strict superset of a measured mask.
- Domain variants use an E2/dom mask as the anchor (`--anchor`).

### 3.3 Candidate allocations

Generated by `solver.py sweep` → `ops/isobyte/out/alloc_*.json`, all at the A192 byte line. Predictions are `[X]`. Expert decode ms is the routed experts' read time at the measured CUDA kernel bandwidths; for GGUF it is per-byte at 200 GB/s `[X]`.

| arm | runtime | kept/layer (min-max) | avg bpw kept | expert GiB | pred kl32 weighted | gener | multi | agent | code | visio | math | scien | finan | expert ms/tok |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ref:A192_shipped | cuda | 192-192 | 2.83 | 89.56 | 0.484 | 0.570 | 1.456 | 0.218 | 0.049 | 0.479 | 0.178 | 0.547 | 0.373 | 13.9 |
| ref:uniform_384 | cuda | infeasible | | | | | | | | | | | | |
| ref:uniform_320 | cuda | infeasible | | | | | | | | | | | | |
| ref:uniform_288 | cuda | infeasible | | | | | | | | | | | | |
| ref:uniform_256 | cuda | infeasible | | | | | | | | | | | | |
| ref:uniform_224 | cuda | 224-224 | 2.41 | 89.14 | 0.377 | 0.454 | 0.905 | 0.215 | 0.048 | 0.412 | 0.168 | 0.475 | 0.341 | 24.5 |
| ref:uniform_192 | cuda | 192-192 | 2.83 | 89.56 | 0.475 | 0.561 | 1.441 | 0.215 | 0.048 | 0.470 | 0.174 | 0.534 | 0.359 | 14.0 |
| cuda_layer | cuda | 192-320 | 2.14 | 89.30 | 0.232 | 0.279 | 0.586 | 0.168 | 0.034 | 0.240 | 0.117 | 0.270 | 0.166 | 40.3 |
| cuda_two_pool | cuda | 192-320 | 2.22 | 89.55 | 0.239 | 0.294 | 0.631 | 0.174 | 0.034 | 0.243 | 0.113 | 0.274 | 0.146 | 39.3 |
| cuda_free | cuda | 192-330 | 2.16 | 89.55 | 0.213 | 0.258 | 0.471 | 0.216 | 0.043 | 0.216 | 0.116 | 0.257 | 0.123 | 40.3 |
| cuda_speedw | cuda | 192-320 | 2.15 | 89.55 | 0.234 | 0.280 | 0.591 | 0.168 | 0.034 | 0.241 | 0.117 | 0.271 | 0.167 | 39.6 |
| cuda_speedfirst | cuda | 192-384 | 2.64 | 89.53 | 0.446 | 0.533 | 1.335 | 0.214 | 0.046 | 0.443 | 0.171 | 0.501 | 0.324 | 12.9 |
| ref:A192_shipped | gguf | 192-192 | 2.83 | 89.56 | 0.484 | 0.570 | 1.456 | 0.218 | 0.049 | 0.479 | 0.178 | 0.547 | 0.373 | 15.0 |
| ref:uniform_384 | gguf | infeasible | | | | | | | | | | | | |
| ref:uniform_320 | gguf | 320-320 | 1.69 | 89.44 | 0.392 | 0.432 | 0.780 | 0.206 | 0.056 | 0.404 | 0.182 | 0.550 | 0.528 | 9.0 |
| ref:uniform_288 | gguf | 288-288 | 1.88 | 89.47 | 0.360 | 0.401 | 0.726 | 0.213 | 0.053 | 0.377 | 0.168 | 0.492 | 0.447 | 10.0 |
| ref:uniform_256 | gguf | 256-256 | 2.12 | 89.48 | 0.346 | 0.398 | 0.742 | 0.213 | 0.049 | 0.373 | 0.162 | 0.457 | 0.372 | 11.2 |
| ref:uniform_224 | gguf | 224-224 | 2.42 | 89.37 | 0.380 | 0.457 | 0.910 | 0.216 | 0.048 | 0.415 | 0.169 | 0.479 | 0.345 | 12.8 |
| ref:uniform_192 | gguf | 192-192 | 2.83 | 89.56 | 0.475 | 0.561 | 1.441 | 0.215 | 0.048 | 0.470 | 0.174 | 0.534 | 0.359 | 15.0 |
| gguf_layer_192 | gguf | 192-192 | 2.83 | 89.55 | 0.437 | 0.525 | 1.377 | 0.206 | 0.043 | 0.434 | 0.162 | 0.472 | 0.280 | 15.0 |
| gguf_layer_224 | gguf | 224-224 | 2.42 | 89.55 | 0.330 | 0.414 | 0.826 | 0.208 | 0.043 | 0.369 | 0.156 | 0.396 | 0.231 | 12.8 |
| gguf_layer_256 | gguf | 256-256 | 2.12 | 89.49 | 0.276 | 0.335 | 0.622 | 0.200 | 0.041 | 0.308 | 0.143 | 0.342 | 0.218 | 11.2 |
| gguf_two_pool_224 | gguf | 224-224 | 2.42 | 89.55 | 0.322 | 0.405 | 0.818 | 0.208 | 0.042 | 0.356 | 0.147 | 0.386 | 0.211 | 13.7 |
| gguf_speedw | gguf | 224-224 | 2.42 | 89.55 | 0.330 | 0.414 | 0.826 | 0.208 | 0.043 | 0.369 | 0.156 | 0.396 | 0.231 | 12.8 |
| gguf_speedfirst | gguf | infeasible | | | | | | | | | | | | |

`ref:` rows are reference points (A192 as shipped, re-scored by the proxy; uniform counts on the CUDA ladder). `gguf_speedfirst` is infeasible: on the GGUF ladder no faster allocation keeps every bucket at or below A192's prediction.

How to read the table:
- **Uniform 256–288 on the GGUF ladder is the predicted frontier** for a servable-today allocation.
- **The per-layer solver** (variable count per layer, CUDA ladder) predicts the largest gain. It reaches it mostly by putting KT2 on 192–320 experts per layer, and with today's KT2 kernel that triples the expert decode time.
- **The speed-first variant** minimizes expert decode ms/token subject to every guarded bucket predicted no worse than A192. It is the "same quality, faster" point. It keeps more experts only where the Q2_K/Q3_K fast path allows.
- **`free`** (any level per expert) is the upper bound on per-expert allocation.
  - Its gain over `layer` is small: about 0.02 predicted weighted kl32.
  - **So per-expert mixed formats inside a layer are not worth kernel work before the count/level question is settled.**
- **Expert counts that vary per layer** are a CUDA-only lever: the server discovers E per layer. GGUF needs one count, so the GGUF arms are uniform-count.

### 3.4 How robust the optimum is (`sensitivity.py` → `out/sensitivity.json`)

Uniform-count, per-layer-level allocation on the GGUF ladder, re-solved at each (gamma, eps-power); predicted weighted kl32 `[X]`:

| gamma | eps-power | 192E | 224E | 256E | 288E | 320E | best |
|---|---|---:|---:|---:|---:|---:|---|
| 0.21 (x0.5) | 0.5 | 0.453 | 0.352 | 0.291 | 0.253 | 0.238 | **320E** |
| 0.21 (x0.5) | 1.0 | 0.421 | 0.298 | 0.223 | 0.176 | 0.161 | **320E** |
| 0.42 (x1.0) | 0.5 | 0.501 | 0.439 | 0.412 | 0.406 | 0.427 | **288E** |
| 0.42 (x1.0) | 1.0 | 0.437 | 0.330 | 0.276 | 0.253 | 0.272 | **288E** |
| 0.84 (x2.0) | 0.5 | 0.598 | 0.613 | 0.654 | 0.712 | 0.804 | **192E** |
| 0.84 (x2.0) | 1.0 | 0.470 | 0.396 | 0.382 | 0.407 | 0.496 | **256E** |

**The optimum count is not identified by the proxy.** Across a plausible 4x range of gamma and the two error laws it moves from 192 to 320 experts. At the fitted point (gamma 0.42, eps-linear) it is 288E (0.253), with 256E (0.276) close. Only when quantization error is twice as costly as fit AND kl grows with error amplitude does A192's 192E stay best.

Consequences:
- The GPU sweep must carry the uniform grid 192/224/256/288 (and 320 if P1 measures gamma at or below the fit). No single solver allocation can be picked on CPU.
- P1's two quant-axis probes (A192 at Q2_K and at IQ2_XXS) pin gamma and eps-power directly; they are the highest-value probes in the plan.
- Every count is better than 192 in 5 of 6 cells: the direction (keep more, quantize harder) is robust; the magnitude is not.

## 4. Per-expert sensitivity: what it takes, and the probes that validate the proxy

### 4.1 Format error on real weights (CPU, done for a sample) `[M]`

`qerr_probe.py`:
1. reads sampled experts' MXFP4 bytes from the teacher;
2. dequantizes them exactly;
3. quantizes w1|w3 and w2 rows with ggml's own quantizers (`libggml-base.so`, the CPU library only) using each expert's own banked imatrix, plus our KT2/KT3 trellis;
4. reports the imatrix-weighted relative error.

The sample is 5 layers (0, 3, 20, 30, 39) × 4 experts, half top-saliency and half random, 64 rows per projection. Pooled medians, relative to Q2_K:

| format | bpw | w1\|w3 eps | x Q2_K | w2 eps | x Q2_K |
|---|---:|---:|---:|---:|---:|
| IQ1_S | 1.562 | 0.2298 | 3.35 | 0.1920 | 3.49 |
| IQ1_M | 1.75 | 0.1938 | 2.83 | 0.1466 | 2.67 |
| IQ2_XXS | 2.062 | 0.1137 | 1.66 | 0.0974 | 1.77 |
| IQ2_XS | 2.312 | 0.0872 | 1.27 | 0.0632 | 1.15 |
| KT2 | 2.125 | 0.0721 | 1.05 | 0.0722 | 1.31 |
| Q2_K | 2.625 | 0.0686 | 1.00 | 0.0550 | 1.00 |
| IQ2_S | 2.562 | 0.0644 | 0.94 | 0.0510 | 0.93 |
| IQ3_XXS | 3.062 | 0.0319 | 0.47 | 0.0224 | 0.41 |
| Q3_K | 3.438 | 0.0205 | 0.30 | 0.0184 | 0.33 |
| IQ3_S | 3.438 | 0.0202 | 0.29 | 0.0153 | 0.28 |
| KT3 | 3.125 | 0.0192 | 0.28 | 0.0192 | 0.35 |
| MXFP4 | 4.25 | 0.0000 | 0.00 | 0.0000 | 0.00 |

20 experts x 64 rows per projection, RTN-class quantizers with each expert's imatrix (`out/qerr.json`) `[M]` for these experts; extrapolated to all 15,360 via the s07 per-layer Q2_K/Q3_K errors `[X]`.

Takeaways:
- Trellis buys about 0.5 bpw: KT2 at 2.125 matches Q2_K at 2.625 on gate|up (1.05x) but not on down (1.31x); KT3 at 3.125 matches Q3_K at 3.4375. IQ2_S (2.5625) is the only format beating Q2_K per bit on RTN, and it is the type implicated in the L2 inversion (section 6.3).
- The IQ1 formats carry 3× Q2_K's error.
- These ratios × the s07 per-layer Q2_K/Q3_K errors give eps_L(l) for every level.
- The probe ranks formats under RTN. The shipped build's GPTQ lowers every format's error by a roughly common factor, measured only for K-quants.

### 4.2 Why that is not enough

Reconstruction-style numbers have the right sign for masks and the wrong one for corrections. The heal improved NLL while top-1 got worse (z −3.73). Retained-mass predictions missed the D2 general cost by 10×. The solver only needs a *ranking* of (expert, level) costs, but that ranking must be checked against the teacher.

### 4.3 P1 probe arms (layer-streamed replay, `ops/lib/replay.py`, teacher-forced, no checkpoint written)

Each probe is an in-memory arm on 6 fixed screen rows (about 49k tokens), paired against the control. The probe set covers the three axes the solver trades:

1. **Prune axis.** A192 + the next 32 experts per layer at MXFP4 (224E), and + 64 (256E). This measures the value of a slot at full precision.
2. **Quant axis.** A192 with all kept experts at Q2_K, at IQ2_XXS, and at IQ1_M (fake-quant from the level bank).
3. **Cross terms.**
   - 256E with the extra 64 at IQ2_XXS and the A192 core at Q2_K.
   - 256E all at IQ2_XS/IQ2_XXS (the uniform-256 point).
   - 288E uniform (IQ2_XXS/IQ1_M).
4. **Layer-locality probes.** In 4 layer bands (0–9, 10–19, 20–29, 30–39), the band's kept experts dropped Q2_K → IQ2_XXS. This calibrates per-layer kappa.
5. **Super-expert check.** The 77 pinned experts at Q2_K instead of MXFP4. This tests whether the pin is worth its 0.55 GB.
6. **Domain variant.** The best E2 anchored mask (gamedev `anc_k8`) + 32 at IQ2. This tests whether extra slots relieve the general-text cost of a domain mask, the D2a +0.08.

That is about 14 arms + control. Cost: about 0.4 GPU-h per arm on 6 rows, from the s10 rate of 10.3 h for 6 arms × 26 rows, so about 6 GPU-h `[X]`.

An optional replay change cuts this further. A `fork_at=L` arm starts from the control's stream at layer L, so single-band probes skip the identical prefix. It is CPU-codable now; about 40% saving `[X]`.

**Gate G1 (pre-registered, `ops/isobyte/gates.isobyte.json`).** The solver allocations are trusted only if Spearman(predicted, measured d_kl32) ≥ 0.7 pooled and ≥ 0.5 per bucket, and the measured gamma lies within 2× of the fit. Otherwise:
1. re-fit gamma and eps-power from the probes and re-solve;
2. if that still fails, measure the uniform grid directly. No non-uniform arm ships on the proxy alone.

## 5. Guards per bucket, and the evaluation protocol

**Buckets.** Every gate is per bucket over the 8 guarded buckets: general, multilingual, agentic/toolcall, code, vision, math, science and finance (longctx is reported only). The dom buckets (gamedev, mlsys, quantum, rtl, …) are reported for domain variants.

- **Solver caps.** Each guarded bucket's predicted kl32 must be ≤ A192's own prediction (`--caps a192`). Multilingual can be capped tighter at the random-arm level of 0.89 (`--caps a192_ml`).
- **Measured guard (G2).** For every bucket, d_kl32 CI hi ≤ +0.02 and top-1 drop ≤ 0.5 pp against thorA. Multilingual must *improve* on thorA, since it is the bucket the 192 prune is known to lose.

**Protocol.** All gates were registered before any result; the sha256 of `gates.isobyte.json` is recorded with the commit. Every amendment is a chained entry with a reason, as in `s10/prereg_lock.json`.

1. **Teacher agreement (G2).** Measured on the confirm split (26 rows, 185,565 tokens), paired per token against the cached thorA/mxfp4_A replay metrics. Metrics: kl32, top-1 (McNemar), confident-flip rate, p99 KL, with a row-cluster bootstrap.
   - The current split has 3–5 clusters per bucket. Per-bucket claims at the 0.02 level need the confirm split extended, by about 26 more rows (+1.7 GPU-h per arm `[X]`). This is an owner decision (section 10).
2. **Serving (G3), on the CUDA server.**
   - Decode tok/s, AR and spec3, on the H6 held-out prompts, paired, same binary and same seqmax: at least 0.90× thorA.
   - 8k prefill: at least 0.80× thorA.
   - Peak resident memory measured at seqmax 1M with drafter + vision: ≤ 117 GiB.
   - Consistency gate (decode == prefill) passes.
   - Teacher-forced KL of the served build within 0.02 of its replay arm.
3. **Tasks and loops (G4).** Paired suites of ≥ 300 items, or ≥ 3 samples per item:
   - suites: MMLU-Pro, IFBench, GPQA-D, HumanEval+/LiveCodeBench, BFCL multi-turn (toolcall), MGSM or Belebele-reasoned (multilingual), FinanceReasoning;
   - generation config, effort and max_tokens pinned, ceiling-piloted (eval-budget-choice protocol); served identity asserted in every result;
   - loop and cap-hit rate per arm, paired, must be ≤ thorA's;
   - non-inferiority against thorA: CI lo ≥ −2 pp on every suite.
4. **The bar.** Qwen3.8-Flash-Next NVFP4 runs once through the same harness and prompts, in its own runtime.
   - Checkpoint: `RadixArk/Qwen3.8-Flash-Next-NVFP4` @ 7b71922, 125.91 GiB on disk. The 47.7 GiB n-gram (PLE) table stays file-backed via mmap; loaded weights are 76.75–79.42 GiB.
   - Runtime: the community vLLM sm_110 image `nemoclaw-thor/qwen38-flash-next-vllm:sm110-fast-v3` (pastoriomarco/NemoClaw-Thor), MTP=3, KV pinned with `--kv-cache-memory-bytes`, BF16 KV. Do not use the fraction-based budget: it fails on a fresh boot.
   - The official `nvidia/Qwen3.8-Flash-Next-NVFP4` is 132,680,249,378 B = 123.57 GiB (PLE 47.75). `FP4-Local` (95.17 GiB) needs b12x kernels that target only sm_120/121.
   - Never co-run with our server (Thor OOM rule).
   - **Owner note.** This is the one sanctioned vLLM use on Thor. A fair bar runs in its intended runtime.
   - Download it to the Seagate first, then stage it to NVMe only for the run: 126 GiB does not fit the NVMe now (section 8).
   - A "beats" claim needs paired p < 0.05 after Benjamini–Hochberg; otherwise the report gives the numbers without the claim.

## 6. Runtime feasibility

### 6.1 CUDA server (`cuda/`; audit 2026-11-18)

| capability | status |
|---|---|
| per-layer × pass formats (gate\|up and down separate) | **works today**; A192 already mixes Q2_K, Q3_K and Q2_K/Q3_K (`v41_model.cu:131-138`) `[M]` |
| expert count per layer | discovered at load from the stacked tensor (`v41_model.cu:140,205`), router rows sliced to match. Variable per-layer counts need no kernel work; they need a build with per-layer stacks and an exactness gate (not yet exercised) `[X]` |
| formats | MXFP4, Q2_K, Q3_K, Q4_K, KT2, KT3 load. Fast paths (k_kqm fp8 tensor-core decode, tcgen05 prefill) exist only for Q2_K/Q3_K. Q4_K, KT and MXFP4 run on the generic `k_experts` at 21–77% of streaming `[M]` |
| sub-2.6-bit fast kernel | **missing**. KT2 generic is 60/48 GB/s, so the quality-best allocations cost about 3× the expert decode time |
| per-expert formats inside a layer | pointer tables already per expert. Missing: a format tag. Cheapest design: two stacked sub-pools per layer (hi/lo) with experts renumbered at build time so that ids [0, H) are hi, two `dispatch_pass` launches per pass with an expert-id range filter, and the per-layer `kq_mma`/`kq_soa`/prefill flags moved to per pool. Moderate work: about 2–3 days `[X]`. Section 3.3 shows it buys about 0.02 kl32 predicted, so it is **deferred** |

**Kernel work, in order:**
- **K1. KT2 (or IQ2_XXS-class) fast decode path** on the k_kqm design, targeting ≥ 180 GB/s.
  - Trellis decode is ALU-heavy. The 3INST codebook decode must stay in registers: no `__constant__` per-lane table, which serializes (`v41-cuda-zenith-mandate`, P8c trap).
  - If KT2 cannot reach about 70% of streaming, port an IQ2_XXS/IQ2_XS-style grid decoder with an in-register LUT.
  - Estimate: 3–5 days of CUDA work + gates `[X]`. This is the gating item for the CUDA arm of the frontier.
- **K2. KT2/IQ2 tcgen05 prefill path**, mirroring k_kqt. 2–3 days `[X]`.
- **K3. Two-pool layers**: only if P2 shows `two_pool`/`free` beating `layer` beyond the CI.

### 6.2 llama.cpp fork (GGUF)

- Per-tensor types per layer and projection already ship via `--tensor-type-file` (s09 L2/L3) `[M]`.
- All experts of a layer share one `_exps` tensor, so a per-expert mix needs the experts split into two `_exps` triples, plus a second `mul_mat_id` per projection (`notes/per_expert_mixed_precision.md` KQ5).
- A uniform count is required (one `n_expert` scalar). The GGUF arms are therefore uniform-count with per-layer types: servable today, no code.
- The IQ1/IQ2 formats used have CUDA kernels in ggml. They have no Thor bandwidth number, and `test-backend-ops` must pass for every type used (P0).

### 6.3 The L2/L3 inversion (must be explained first)

L2 (IQ2_S gate|up, IQ3_XXS/IQ3_S down, 2.85 bpw) measured kl32 1.0097. L3 (IQ2_XS/IQ2_XXS/IQ3_XXS, 2.46 bpw) measured 0.5076, on the same confirm rows, both with full offload `[M]` (`s09/gates.json`).

The formats L2 alone uses are IQ2_S and IQ3_S. That points at a kernel or packing defect for those types on sm_110 (cf. the IQ1_S/IQ2_S/IQ3_S Blackwell packed-load bug, PLAN). It could also be an imatrix mismatch.

P0 runs `test-backend-ops -o MUL_MAT_ID` for IQ2_S/IQ3_S on CUDA and a single-tensor dequant comparison against the CPU path. **Any GGUF arm using IQ2_S/IQ3_S is blocked until this is explained.**

## 7. Repair (heal) slot

The repair slot runs after the allocation is chosen (G2), on the chosen allocation only.

**What it targets: decisions on teacher traces that terminate, not reconstruction.**
- **Traces.** Teacher-generated chat traces that end with EOS inside the pinned budget, over the guarded buckets (multilingual and general first).
  - None exist today. `dom/selftraces` and `d2/trace_*` were generated by A192, not the teacher.
  - Source: the DeepSeek API (owner offered to fund it). Pass an equality check of a few hundred prompts against the layer-streamed teacher (PLAN Source C rule). Then teacher-force those traces through the layer-streamed teacher (`replay` control arm) on Thor to get top-32 logits.
  - About 1 h per 2M tokens `[X]`. For 5M tokens: about 2.5 GPU-h + API cost.
- **Trainable parameters.** Experts stay frozen at their quantized codes. Train only:
  - the router rows and biases on the kept support;
  - the per-superblock fp16 scales of the K-quant/KT blocks (scale-only QAT, exact to re-pack);
  - optionally, small LoRA on the dense path.
- **Loss.** KL to the teacher's top-32 on trace tokens, weighted toward high-entropy decision positions. The loop mechanism lives there (`reports/Prune vs quantize at matched bytes.md`).
- **Budget.** About 10–20 GPU-h `[X]`.
- **Gate G5.** d_kl32 CI hi < 0 AND top-1 McNemar z > 0 AND loop rate not worse. The s10 lesson applies: NLL gains alone are not adoption evidence.

## 8. Disk plan

**Now** `[M]`: the NVMe has 18 GiB free (936 G, 99%). The Seagate (NTFS/USB, `/media/patrickd/Seagate Portable Drive`) has 523 GiB free.

**Where things live:**
- **Teacher master truth:** shards 1–43 on the Seagate (`v41_staging/backbone`, symlinked from `~/models/DeepSeek-V4.1-Flash-1017`); shards 44–46 on NVMe; Engram shards 47/48 on the Seagate (`v41_1017_engram`).
- **Serving-path files on NVMe:**
  - `thor/A192` (107 GiB incl. drafter + vision);
  - `engram_rows` (189 GiB) — **never moves**;
  - `s03/{routing,teacher,bank}` (7.3 GiB) — read by every replay.
- **Already on the Seagate:** the GGUF ladder (`s09/L2`, `s09/L3`), `POOL384` (197 GB), `s03/taps`, `s03/engram`.

**Needed by the sweep:**
- replay streams of about 8.1 GiB per arm per batch (s10 rate);
- a two-layer staging area for the level bank, about 2 × 14 GiB;
- about 20 GiB margin.

With 18 GiB free, only 1 arm per batch fits, so space must be freed. All moves stay inside this project. Each one is copy → sha256-verify → symlink (or delete the NVMe copy). Proposed, not executed:

| candidate (NVMe, inside `$V41_WORK`) | size | read by later stages? | proposal |
|---|---:|---|---|
| `dom/d2/replay`, `replay_anc`, `replay_easyep` (finished replay streams; the `filter.json`/metrics stay) | 58 GB | no (results are in `filter.json` and `measured.md`) | move streams to Seagate `v41_1017_parked/dom_d2_replay*` |
| `dom/s03_{t2,p1,t3,easyep,pool}` routing/teacher/taps/engram (keep `bank/` on NVMe) | about 38 GB | only by a future domain re-mask | move to Seagate |
| `s11/heads` | 15 GB | no (drafter fine-tune closed negative, D3+D5) | move |
| `d2/{taps,trace}_{train,eval}` | 11.4 GB | no | move |
| `s09/dspark` (superseded by `s09/dspark2`) | 7.5 GB | no | move |
| `golden`, `pool_gate3` | 10.9 GB | no | move |

That is up to about 140 GB, giving 158 GiB free and 4–6 arms per replay batch.

**Never moved:** `engram_rows`, `thor/A192`, `s03/{routing,teacher,bank}`, `cuda/`, `llamacpp/`.

**The level bank** (every expert at every level an arm needs, quantized once from MXFP4) lives on the Seagate, cold. The union over the candidate arms is about 300–400 GB `[X]`. A prefetcher copies layer L+1's slice onto NVMe scratch while replay computes layer L, so the hot loop reads only NVMe. This complies with the 7–85 MB/s Seagate read-after-write limit: about 14 GiB per layer at 40 MB/s is about 6 min, hidden under about 15 min of replay compute per layer `[X]`.

**The Qwen bar** (126 GiB) lands on the Seagate and is staged to NVMe only after the moves above, or straight from the Seagate if the read rate allows. The PLE stays mmapped from wherever it is, so the Seagate is acceptable for it only if measured decode is unaffected.

## 9. Ordered GPU plan (starts after the current 2.5-day booking)

The level bank is CPU work and can be built **during** the booking at nice 19 with ≤ 4 GiB RSS, but only with owner approval, because the rule is "nothing heavy beside the server". It uses ggml's CPU quantizers. KT levels need the GPU Viterbi.

| # | step | GPU-h | decides |
|---|---|---:|---|
| C0 | (CPU, now or during the booking) the disk moves of section 8; level bank for IQ2_XXS/IQ2_XS/IQ1_M/Q2_K/Q3_K on the arms' union (about 8–20 CPU-h at 4 threads `[X]`); `replay.py` level-bank arm type + `fork_at` (code) | 0 | — |
| P0 | `test-backend-ops` + MUL_MAT_ID bandwidth for IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_S on sm_110; L2 inversion diagnosis; KT2 generic re-bench on the current tree | 2 | which GGUF formats are usable; whether L2's types are broken |
| P1 | about 14 probe arms + control on 6 screen rows (section 4.3) | 6 | G1: proxy trusted? gamma and eps-power re-fit |
| P1b | re-solve on CPU with the calibrated proxy; freeze candidates; hash the plan | 0 | the arm list |
| P2 | frontier replay on confirm: U224, U256, U288 (GGUF ladder), best `layer` (CUDA ladder), speed-first, `free` (upper bound) → 6 arms × 1.7 h, paired against cached thorA | 10–12 | G2: the frontier and the pick |
| P2b | optional: extend confirm by +26 rows for the pick + thorA (both re-run) | 4 | per-bucket resolution |
| K1 | KT2/IQ2 fast decode kernel (engineering, needs the GPU for gates and benches) | about 8 of GPU, 3–5 days of wall clock | whether the CUDA arm can serve the pick at speed |
| P3 | build the pick: GGUF (llama-quantize from the MXFP4 master, CPU, about 6–10 h) and/or thor-v1 (s07 GPTQ, about 17 h for 192E → about 22 h at 256E `[X]`); serving gates G3 (decode, prefill, 1M resident, consistency) for the pick + thorA | 4 + build | G3 |
| P4 | task suites G4: 7 suites × 300 items × 3 arms (pick, thorA, Qwen bar) at about 40 s per item | about 70 | G4: non-inferiority and the bar |
| P5 | repair slot: teacher-trace forcing (2.5) + train (10–20) + re-gate on G2/G5 (2) | 15–25 | adopt the heal or not |

**Total GPU time, P0–P5** `[X]`:
- about 120–130 GPU-h without K1;
- about 5.5–6 days of GPU wall clock after the booking ends, with K1 in parallel on CPU-side development;
- P4 is the long pole.

## 10. Open decisions for the owner

1. **Per-layer variable expert counts.** These are CUDA-server-only, since GGUF needs one count. Ship a CUDA-only non-uniform build if it wins, or keep one count so both runtimes share a body?
2. **K1 (fast sub-2.6-bit kernel).** Approve 3–5 days? Without it, the CUDA arm can only trade at Q2_K/Q3_K, which is the speed-first point. The quality frontier then ships as GGUF only.
3. **The drafter at 7.39 GiB.** Keep it (spec3, 33 tok/s) or spend it on experts? Dropping it buys about 0.1 bpw at 256E, or about +20 experts per layer at 2 bits.
4. **CPU level-bank build during the 2.5-day booking**, at nice 19 and ≤ 4 GiB RSS, beside the eval queue and GLM saliency job. Yes or no?
5. **Approve the section 8 moves**, about 140 GB to the Seagate, all copy → sha256 → symlink, inside this project only.
6. **Extend the confirm split by +26 rows** (+1.7 GPU-h per arm) so per-bucket claims resolve at 0.02 kl32?
7. **The Qwen bar.** One sanctioned vLLM run on Thor (community image), 126 GiB download to the Seagate. Approve?
8. **Teacher traces for the repair slot.** The DeepSeek API budget (owner offered), for about 5M tokens of terminating traces over the guarded buckets.

## 11. GLM-5.3-Flash later (same tools)

- `budget.py` reads the shapes and the source format from the checkpoint's `config.json`. That covers the layers after `first_k_dense_replace`, `n_routed_experts`, `moe_intermediate_size` and the `quantization_config`.
- `EXPERT_RE` accepts HF names (`model.layers.N.mlp.experts.E.{gate,up,down}_proj`).
- The level ceiling is the source precision. With GLM's FP8 source, the ladder legitimately continues to Q4_K, Q5_K and Q6_K (Q8_0 is refused), so experts can go above 4 bits there (`test_fp8_source_allows_levels_above_4_bits`).
- What must be supplied per model:
  - its served build (or `runtime="source"` fixed terms);
  - its s03-style bank with per-bucket `sum/sq/gat/cnt`;
  - its measured arms for the kappa fit;
  - one measured quant pair for gamma;
  - its server's format list and kernel bandwidths (`FORMATS[...][3]`, `KERNEL_GBPS`; the GLM server serves NVFP4 experts, tag `glm_cuda`).
