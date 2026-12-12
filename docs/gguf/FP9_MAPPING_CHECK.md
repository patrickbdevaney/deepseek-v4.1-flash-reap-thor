# FP-9 mapping check: does U312 + GPTQ NVFP4 convert to GGUF exactly with fork-pub?

2026-12-06. CPU-only, header reads plus the scale tensors of 6 small overlay tensors. Nothing was converted.
Fork: `llamacpp/fork-pub` branch `pub-v41`, head `cf4d51ba2` (2026-10-30). Build: `~/models/v41-work/thor/KU312`
(thor-v1, `keepset_sha256 3c866f2d…`). Overlay: `~/models/v41-work/thor/overlay_nvfp4_gptq` (read only, not modified).
Tags: **[M]** = measured here, **[C]** = read from code or docs, **[E]** = estimate.

## Verdict

**No, not with the fork as it stands.** No converter in the fork reads a thor-v1 build, and three format gaps block a
bit-exact GGUF:

1. **NVFP4 dense overlay.** The block bytes map 1:1 to `GGML_TYPE_NVFP4`, but the per-tensor F32 global scale has no
   home in the deepseek41 graph. Folding it into the E4M3 block scales is **not exact**: 0% of the sampled scales
   survive, with a mean block-scale error of about 6% (table below).
2. **D2 IQ2 pools** (40 slots). These use ggml IQ2 byte layout, but their magnitudes are the build's levels, not ggml's.
   No ggml type decodes them correctly.
3. **Mixed pools per layer.** Each layer mixes 2–4 qtypes across its 312 slots. A GGUF `ffn_*_exps` tensor holds one
   ggml type, so the minority slots would have to be requantised.

The FP-9 premise ("routed experts are thor-v1 Q2_K/Q3_K") is out of date for U312. The routed experts are 99.0% D2_IQ1_M.

An exact GGUF needs a fork patch (options at the end). The overlay gap alone is a small patch. Gaps 2 and 3 are the
large work.

## 1. NVFP4 overlay vs GGML_TYPE_NVFP4

**Overlay format** [M] (headers of all 40 `L*.safetensors`; doc `ops/lib/thor_format.md:181-191`):

| tensor | dtype | shape (example: L00 `attn.wq_a`) |
|---|---|---|
| `<m>.weight` | U8, E2M1 nibbles, low nibble = even element | `[1280, 2560]` (in = 5120) |
| `<m>.weight_scale` | F8_E4M3, one per 16 elements | `[1280, 320]` |
| `<m>.weight_scale_2` | F32 `[1]`, per-tensor global | `[1]` |

The dequantised value is `E2M1 × weight_scale × weight_scale_2`.

- Modules (328 tensors): wkv, wo_a, wo_b, wq_a, wq_b, shared_experts.w1/w2/w3 × 40 layers, plus `attn.indexer.wq_b`
  × 8. The overlay is 3,668,904,096 B [M].
- KU312 also has 2 F8 `engram.wkv` tensors and the MTP F8 tensors. Neither is in the overlay.
- Every input dimension is a multiple of 64, which the 64-element ggml superblock needs [M].
- The format is ModelOpt's (same names, packing and scale dtype).

**GGML_TYPE_NVFP4 in the fork** [C]:

- Layout: `ggml/include/ggml.h:430` (type 40); `ggml/src/ggml-common.h:221-227`. `QK_NVFP4 = 64`, with 4 sub-blocks
  of 16. Each sub-block has a `uint8_t d[4]` UE4M3 scale, and the block holds `qs[32]` E2M1. That is 36 B per 64
  elements, the same 0.5625 B/weight as the overlay.
- Scale decode: `ggml-impl.h:512-527` `ggml_ue4m3_to_fp32` is unsigned E4M3 × 0.5. The × 0.5 is there because
  `kvalues_mxfp4` is 2 × E2M1. Code 0x7F decodes to 0.
- Dequantisation: `ggml-quants.c:589-610` computes `v·d` only. **The block type has no global scale.**
- The upstream converter path `conversion/base.py:810-842` (`_nvfp4_pack` / `_repack_nvfp4`):
  - copies the E4M3 scale bits with the sign stripped (`& 0x7F`);
  - re-interleaves the nibbles (j | j+8) losslessly;
  - writes `weight_scale_2` as a **separate `<name>.scale` F32 tensor**, which the graph is meant to apply with
    `ggml_mul` (`build_lora_mm(w, cur, w_s)`, `src/llama-graph.cpp:1514-1521`).
- **The deepseek41 graph never loads or applies `.scale`.** It calls `build_lora_mm(layer.wq_a, cur)`,
  `build_lora_mm(layer.wq_b, …)`, `wkv` and `wo_b` with no `w_s` (`src/models/deepseek41.cpp:757,761,769,619`).
  The shared expert goes through `build_ffn(…, nullptr scales …)` (`deepseek41.cpp:1065-1069`). The weights would be
  wrong by a factor of 1/s2 (about 10^4).

**Sampled real scales** [M] (6 tensors: L00/L20/L39 × wkv/wq_a, 1.72 M scale bytes, plus all 328 `weight_scale_2`
values):

- The scale codes are all positive (sign bits = 0), with no 0x7F/NaN codes and no zeros. Their range is codes 75–126
  (5.5–448). So the block-scale bits map to UE4M3 **bit for bit**.
- The 328 `weight_scale_2` values lie in [3.78e-5, 1.86e-3]. **None is a power of two.** They are RTN amax/(6·448),
  copied from `overlay_nvfp4` (`overlay.json`).

Folding s2 into the block scales (`e4m3(scale × s2)`, nearest):

| tensor | s2 | scales exactly representable | mean / max rel. error of block scale | below E4M3 min subnormal |
|---|---|---|---|---|
| L00 wkv | 9.30e-5 | 0.000% | 6.10% / 31.3% | 4 |
| L00 wq_a | 3.78e-5 | 0.000% | 7.20% / 29.2% | 1 |
| L20 wkv | 1.16e-4 | 0.000% | 6.48% / 29.2% | 0 |
| L20 wq_a | 4.65e-5 | 0.000% | 6.02% / 31.3% | 0 |
| L39 wkv | 1.86e-4 | 0.000% | 5.49% / **90.9%** | 157 |
| L39 wq_a | 5.81e-5 | 0.000% | 7.12% / 29.2% | 0 |

- No sample overflows 448. The folded scales land at 1e-3–8e-2, deep in the E4M3 range, which is coarse there and
  includes subnormals.
- Folding would also undo the GPTQ rounding, because the codes were chosen against the unfolded scales.
- **Folding is rejected.** [M]

**Options for the dense part:**

- **(a) Exact, recommended.** Repack bit for bit to NVFP4 and write `<name>.scale` (F32 [1]) as `_repack_nvfp4`
  already does. Then patch deepseek41 in two places [E: 1–3 h CPU, plus a GPU or CPU smoke test]:
  - load optional `.scale` tensors (`TENSOR_NOT_REQUIRED`, as `llama-model.cpp:1575` does for wq_s) for
    wq_a/wq_b/wkv/wo_a/wo_b/indexer wq_b and the 3 shexp projections;
  - pass them as `w_s`, or as the `*_s` arguments of `build_ffn`.

  The result is `s2·Σ(E2M1·d·x)` instead of `Σ(E2M1·d·s2·x)`. That is mathematically identical, with only fp32
  rounding-order differences, the same as any second engine.
- **wo_a needs a check.** It is a grouped projection in V4.1, so the patch must apply the scalar after the grouped
  matmul. A scalar commutes, so this is harmless.
- **(b) Q8_0 or BF16 for the dense part.** This is not exact either: a 32-block holds two independent E4M3
  sub-scales, and |q| reaches 180 > 127. BF16 is exact only if s2 is still applied at runtime: E2M1·E4M3 has at most
  6 significant bits, but × s2 needs fp32. So (b) also needs the `.scale` patch and costs about 3.4 GiB more.
  Q8_0 of the original F8 dense is the PR's `--q8-dense` path. It is lossy (`convert_v41_reap.py:271`) and it drops
  GPTQ.
- **The scales must be strictly positive.** The sign strip relies on it. It holds on every sample, but the
  converter should assert it on all 328 tensors.

## 2. Expert pools

**qtypes present** [M] (`thor.json` pools/alloc, 40 layers × 312 slots = 12,480 slots):

| qtype | slots | bytes | stored as |
|---|---|---|---|
| D2_IQ1_M | 12,359 | 89.106 GiB | `layers.L.ffn.experts.pN.wX.d2` U8 `[n, 2,580,480]` (D2 tile order, 56 B / 256) |
| MXFP4_SRC | 77 | 1.348 GiB | `…pN.wX.weight` U8 `[n, out, in/2]` + `.scale` F8_E8M0 `[n, out, in/32]` |
| D2_IQ2_XXS | 27 | 0.229 GiB | `.d2` U8, 66 B / 256 |
| D2_IQ2_XS | 13 | 0.124 GiB | `.d2` U8, 74 B / 256 |
| Q3_K | 4 | 0.057 GiB | `…pN.wX.qweight` U8 `[n, out, 2200]` (ggml Q3_K block, `thor_format.md:71`) |
| Q2_K, IQ2 plain, IQ1_M plain | 0 | – | – |

The total is 97,564,262,400 B, which equals `thor.json expert_bytes` [M].

- Per layer, slot 0.. holds the minority pools, and the rest is D2_IQ1_M. Examples: L0 = IQ2_XS 1 + IQ1_M 311;
  L15 = MXFP4 4 + IQ1_M 308; L39 = MXFP4 21 + IQ1_M 291 (corrected 2026-12-06: thor.json pool [0,21),
  alloc, and the header shapes `[21, …]` / `[291, …]` agree; the earlier "63 + 249" counted 3 projection tensors × 21
  slots, and the 77 MXFP4 total above already assumes 21).
- The router stores 384 rows plus `gate.slot_of` I32[384]. In L0, L15 and L39, `slot_of` is a permutation onto
  0..311 [M]. A converter can therefore gather `gate.weight`/`bias`/`bias_vl` rows into slot order exactly (a row
  select).

**Mapping to ggml, per qtype:**

| qtype | GGML type | exact? | how |
|---|---|---|---|
| D2_IQ1_M | IQ1_M | **yes** [C] | `cuda/tools/d2/d2_ref.py:433` `d2_unpack` then `:281` `to_ggml_blocks`. This is the converter's own round-trip gate (`d2_convert.py` docstring: "IQ1_M is ggml IQ1_M bit for bit"). |
| MXFP4_SRC | MXFP4 | **yes** [C] | E2M1 + E8M0/32 map 1:1. Only the nibble order is re-interleaved, as in the fork's `conversion/deepseek.py:724-746` `repack_mxfp4_blocks`. |
| Q3_K | Q3_K | **yes** [C] | Already ggml Q3_K bytes (110 B / 256, 2200 B per 5120-row). |
| D2_IQ2_XXS | none | **no** | ggml IQ2 byte layout, but the magnitudes are {8, 24, 44}, not ggml's {8, 25, 43} (`thor.json d2.levels`, `thor_format.md:118`). |
| D2_IQ2_XS | none | **no** | Levels {10, 32, 60} vs {8, 25, 43}, up to 40% off. |

None of the D2 IQ2 pools fits exactly in Q8_0: |q| reaches 341 > 127. Only F32 holds them.

**The structural blocker:** llama.cpp stores each layer's routed experts as one tensor per projection
(`ffn_gate/up/down_exps`) with **one ggml type**. Every one of the 40 layers mixes types. An exact GGUF therefore
needs per-pool expert tensors in the graph, either:

- two or more `mul_mat_id` calls, each with ids remapped to the pool and weights masked; or
- a pool-split `build_moe_ffn`.

The pool-split adds expert compute unless ids are compacted.

**Converter:** the fork's converter does **not** read KU312. `llamacpp/convert_v41_reap.py` (docstring lines 1-48,
args 266-276) takes the HF-layout **MXFP4 master** plus `reap_keepset.json`. It has no reader for thor-v1
`thor.json`, pools, `slot_of`, `.d2`, `qweight`, or the overlay. Neither has `conversion/base.py` or `deepseek.py`
(grep for thor-v1/D2/pools: none).

The master path is not U312 either: the experts would be re-quantised from MXFP4 by `llama-quantize`, and the dense
part would come from F8, not GPTQ.

## 3. Command, temp file, size, RAM

**No command exists today** that produces an exact U312 GGUF. The nearest existing command (master path, not U312) is:

```
python llamacpp/convert_v41_reap.py MASTER_DIR --outfile SRC.gguf --expect-keep-sha SHA --no-mtp [--engram-src BASE]
```

What is needed [E]: a thor-v1 → GGUF writer that uses gguf-py directly and streams one expert slice at a time. It
does these steps:

1. reads `thor.json`;
2. gathers router rows by `slot_of`;
3. converts D2_IQ1_M → IQ1_M blocks;
4. repacks MXFP4/Q3_K;
5. repacks the NVFP4 overlay and writes the `.scale` tensors;
6. dequantises `engram.wkv` F8 → BF16;
7. sends vision to mmproj;
8. copies the KV/template from the fork's V4.1 path.

It also needs the fork patches for the `.scale` tensors, per-pool experts and D2 IQ2 levels (options below).

**`--use-temp-file`:** `convert_hf_to_gguf.py:73` supports it, but it cannot be used with `--split-max-size` (`:223`).
In `gguf-py/gguf/gguf_writer.py:390-402,486-488` every tensor is materialised into a SpooledTemporaryFile (256 MiB,
then it spills to `$TMPDIR`), which is copied to the output at the end. **Disk use is therefore about 2 × output, or
~210 GB.** `/` has 143 GB free [M], so it does not fit. It would need `TMPDIR` on the Seagate, which reads at 5–16
MB/s (memory note), or a streaming writer instead.

**Expected output size** (exact path, `--no-mtp`, Engram tables in row files) [M bytes / E for what is kept]:

| part | GiB |
|---|---|
| routed experts (bytes unchanged by the repack) | 90.864 |
| NVFP4 dense (overlay bytes, no padding) | ~3.41 |
| embed + head BF16 | 2.466 |
| engram.wkv F8 → BF16 | 0.586 |
| router (312 of 384 rows) + layer BF16/F32 (norms, HC, sinks, compressors) | ~0.30 |
| **text GGUF total** | **~97.6 GiB (~104.8 GB)** |
| mmproj (vision, separate file) | ~0.90 |
| MTP, if kept | +7.39 (F8), more as BF16 |

**Peak RAM** [E]: under a streaming writer, per-expert D2 → IQ1_M slices are 2.58 MB, and the largest merged tensor is
311 × 2.58 MB = 0.80 GB per projection per layer. That puts the peak at about 1.5–3 GB, which fits MemoryMax 6G.

The stock `GGUFWriter` lazy path without a temp file holds the merged tensor plus numpy intermediates, about 2–3 GB
[E]. That should also fit, but measure it on a 1-layer dry run first.

## Options

| option | exact? | work [E] | cost |
|---|---|---|---|
| P1: `.scale` patch for the NVFP4 dense part | yes, for the dense part | 1–3 h CPU + a smoke test | none |
| P2: per-pool expert tensors in deepseek41 `build_moe_ffn` (2–4 pools per layer, id remap + masked weights) | yes, for MXFP4/Q3_K/IQ1_M | 4–8 h + CUDA validation | an extra `mul_mat_id` per pool per layer at decode |
| P3: D2 IQ2 levels in ggml (new types, or a per-tensor level table) | yes, for 40 slots | 4–8 h, touches CPU + CUDA kernels | none |
| L1: no graph patches; requantise all 121 non-IQ1_M slots to IQ1_M and fold s2 lossily | **no** | hours | degrades exactly the hot or protected experts that U312 kept at higher precision (77 MXFP4 slots, 40 IQ2, 4 Q3_K), plus about 6% dense scale error |
| L2: P1 + requantise the 40 D2 IQ2 slots to ggml IQ2_XXS/XS from their dequantised values + P2 for the remaining pools | exact except 40 slots (0.32% of slots, 0.35 GiB) | drops P3 | – |

**Recommendation:** P1 + P2 + L2 gives a GGUF that is exact except for the 40 D2 IQ2 slots, which would have their
quantisation error quantified. Add P3 only if a fully exact GGUF is required.

All of this is fork work, not a "convert tonight" step. FP_PATH's fallback line ("NVFP4 scale mapping … fork patch
+4–8 h") underestimates it, because the expert-pool gaps (2 and 3) were not in the plan.

## All-slot IQ2 requant error (L2 option), measured 2026-12-07 tick 171

`ops/gguf/requant_all.sh` (unit v41-gguf-requant, CPU scope 6G, 02:4x–03:41, rc=0): `thor2gguf requant1 --all-experts
--master --nsig 5 --arms py+imat` over every layer. 40 D2 IQ2 slots (L0–L38; L39 has none) × gate/up/down = 120 parts;
81 parts go to ggml IQ2_XXS, 39 to IQ2_XS. Per-layer json: `$W/gguf/requant_all/L*.json`. [M]

| metric (py+imat arm) | rel | imat-weighted |
|---|---|---|
| requant vs D2 (dequantised), max / mean | 0.0994 / 0.0450 | 0.0563 / 0.0379 |
| vs master: requant minus D2 (absolute), max / mean / min | +0.0114 / +0.0029 / +0.0009 | +0.0094 / +0.0029 / +0.0010 |
| vs master: relative increase over D2's own error, max / mean | 3.5% / 0.9% | 12.7% / 1.6% |

Worst relative increases are all `ffn_down` IQ2_XS slot 0 (L0, L19, L3, L17), where D2's imat-weighted error against
the master is already small (0.07–0.10), so a +0.008–0.009 absolute step is a 10–13% relative step. Every part's
requant adds error against the master (min delta > 0): the L2 option is **not exact**, as stated above, and the cost
is about +0.003 absolute (mean) on 40 of 15,360 slots. Informational; no gate was registered on it.

## Pooled vs unpooled experts on the patched fork (pooltest, 2026-12-07 ticks 175-176)

Rule (registered tick 175, before data): R1 S==U bit-identical on CPU and CUDA; R2 P vs U top-1 identical at every
position and max|dlogit| <= 1e-3 x max|logit_U| on CPU and CUDA. 2-layer slices, 192 tokens, layer 1 = real Engram
layer with two real pools.

- **First CUDA run crashed** (illegal memory access, Xid 31). Root cause: patch B clamps out-of-pool slots to local
  expert 0, so one token can route several slots to the same pool expert; CUDA `mm_ids_helper` assumed one row per
  (token, expert). Fixed in fork commit c4a50729d (one compact row per slot; identical when there are no duplicates).
  **Metal/Vulkan `mul_mat_id` must be checked for the same assumption before the GGUF targets Mac/AMD.**
- **Verdict: FAIL.** R1 passes on CPU and CUDA. R2 passes on CPU (bit-identical). R2 on CUDA fails: top-1 191/192 and
  max|d| 0.868 against a tolerance of 0.0214.
- **Diagnostic** (not a gate): layer-0 MoE output P vs U on CUDA agrees to rel 1.1e-7 (fp32 re-association). One of
  192 layer-1 routing sets flips, and that flip accounts for the logit gap. U alone already differs CPU vs CUDA by rel
  0.064 at layer 0. No defect was located. An element-wise logit tolerance is unsuitable for routed models, so
  full-model correctness is decided by gguf_validate.
- **Other backends (code read, tick 176):** Metal `kernel_mul_mm_id_map0` (kernels/mul_mm.metal) is **silently wrong
  with duplicates**. It computes `sel += (ids==e)*(i20+1)`, so two matching slots give a summed, wrong slot index, and
  `hids` holds ne21 rows per expert. It needs a per-match fix (plus ne21*ne20 capacity in ggml-metal-ops) or the GGUF
  must not claim Metal support for pooled layers until that is verified on a Mac. Vulkan `load_row_ids` ballots per
  slot (likely duplicate-safe), but its expert-count shader is unread, so it is **unverified**.

## 2026-12-07 tick 177: patch A verified; Metal fix; Vulkan read

- **Patch A (NVFP4 `.scale`) PASS** (registered rule, SPRINT_LOG tick 177). Arms N (NVFP4 + `.scale`) vs F (independent
  F32 dequant of the ModelOpt overlay, no `.scale`) on a 2-layer slice, layer-0 tensors before any routing:
  rel 0.0039-0.0110, cos >= 0.99994, norm ratio within 2.1e-4 of 1, on CPU and CUDA. The converter's NVFP4 repack
  decodes (gguf-py) bit-identically to the ModelOpt overlay for all 8 layer-0 tensors. wq_a / wkv scales are
  followed by an RMSNorm and are only observable through eps; they share the build_lora_mm path that passed.
- **Metal**: fork commit ce3082590 makes kernel_mul_mm_id_map0 emit one row per matching slot (same contract as the
  CUDA fix c4a50729d). Untested: no Metal device. Release notes must mark Metal as untested.
- **Vulkan**: per-slot throughout by code read (count_experts per element; load_row_ids and the hoisted row-id list
  one row per element). Untested.
