# Lever 1: GPTQ-rounded NVFP4 dense overlay (U312)

Registered 2026-12-02 19:09 by the headless supervisor (tick 97), **before any lever-1 data exists**.
Plan source: docs/QUALITY_LEVERS.md, lever 1.

## What changes

Only the rounding of the dense NVFP4 overlay. Today `$W/thor/overlay_nvfp4` is round-to-nearest from the FP8
source (`ops/s07_quant.py overlay`, `ggml_quants.nvfp4_quantize`). The lever writes a second overlay,
`$W/thor/overlay_nvfp4_gptq`, in the **identical format** (same tensors, same NVFP4 layout: E2M1 codes,
E4M3 scale per 16, FP32 global), so bytes and the engine read path are unchanged. The routed experts (KU312)
and the RTN overlay are not touched.

- Block scales and the global scale are kept exactly as RTN chooses them from the source weight (scale choice is
  not part of this lever); only the E2M1 code of each element changes, by GPTQ error feedback
  (Frantar et al.) against the per-linear input Hessian H = sum x x^T, natural column order, damp 0.01,
  blocks of 128 columns.
- Linears: every F8_E4M3 dense `*.weight` the RTN overlay covers (attention wq_a, wq_b, wkv, wo_a, wo_b, indexer
  wq_b, shared-expert w1/w2/w3, as enumerated by the RTN rule). Any linear whose input is not seen by an ordinary
  `Linear.forward` (wo_a is read by an einsum) is captured by an explicit hook or, if that is not possible, keeps
  its RTN codes; the script logs which linears were GPTQ'd and which fell back.
- Hessians: layer-sequential capture on the U312 replay stream (lib/replay: KU312 experts dequantized, overlay
  fake-quant, layers < L already carrying their GPTQ overlay), over **held-in calibration rows only**. The script
  asserts that no calibration row is in any S10 L1 held-out panel row set (s10_l1.py `rowset`) or the L1b panel.
  Target ~256k tokens (estimate; the standard GPTQ budget is 128 x 2048).
- Self-check per linear (logged, not a gate): layer-output proxy error tr((W-Q) H (W-Q)^T) for GPTQ vs RTN.
  GPTQ must not be worse on the proxy for any linear, else that linear keeps RTN (a correctness fallback,
  decided on calibration data only).

## Gate (registered before data)

Arms, on the engine `~/v41-s5/cuda/build/v41_decode` (sha256 recorded in the result), teacher-forced, on **every
S10 L1 held-out text row** (the same 6 panels and row sets as docs/S10_L1.md, 69 rows):

- **control** = U312 + RTN overlay, re-run fresh on the same binary in the same job sequence (not reused from S10 L1);
- **lever** = U312 + GPTQ overlay (`DSV4_NVFP4_OVERLAY=$W/thor/overlay_nvfp4_gptq`).

1. **Quality (primary):** d = kl32(lever) - kl32(control), pooled over all tokens, 95% row-cluster bootstrap CI
   (`ops/lib/stats.paired_diff`, 2000 draws). PASS iff the CI upper bound < 0.
2. **Speed:** 8k AR decode with the lever overlay >= 24.0 tok/s (the registered floor), same bench as the S10 speed
   row. Expected unchanged (same bytes); measured anyway.
3. **Sanity:** the control's overall kl32 must be within 0.01 of S10 L1's U312 0.490 (else the harness changed and
   the A/B is void and investigated, not interpreted).

Both 1 and 2 must pass to keep the lever. Per-bucket d is reported, informational only. A null or negative result
is logged as is; RTN stays.

If kept: ships as a new revision of the public U312 repo (overlay files + updated card with the measured d and
speed), under the pre-publication audit, as STATE.md step 9 says.

## Costs (estimates, marked)

- Capture + GPTQ: one gpuq job per layer, 40 layers; time unknown until the first layer runs [E: 3-10 min/layer].
- A/B: 2 arms x 69 rows, ~5.5 h per arm (S10 L1 U312 took 11:43 -> 17:16 on 11-28, measured), ~11 h total [E].

## Amendment 2026-12-02 19:17 (tick 97, before any lever-1 data; the gate is unchanged)

Two parts of the *method* change. Neither touches the gate, the arms or the rows it is decided on.

1. **Hessian source: teacher stream, not the U312 stream.** KU312's experts are D2 pools that `replay.thor_experts`
   cannot load. The S2-lite fake-quant path could load them, but it re-quantizes every layer's experts per unit, which
   is too costly. So H comes from the teacher replay (keep None, FP8 dense, all 384 MXFP4 experts from the source
   shards), and is captured in one pass per layer. This is non-sequential GPTQ: inputs come from the full-precision
   model. It is the common variant. A sequential, U312-stream variant stays open as a follow-up (lever 1b) if this one
   is null.
2. **Calibration size: 6 rows x 8192 = 49,152 tokens, not ~256k.**
   - NVMe has 64.7 GiB free against the 60 GiB floor, and a replay stream costs 41 KB per token.
   - L0 embeds inline, so there is no `_embed` copy, and the run needs 2.9 GiB.
   - The rows are one held-in row per text bucket: general, agentic, code, multilingual, math, science (seed 0; rows
     22, 133, 152, 258, 320, 423 of $W/corpus).
   - They are asserted token-disjoint from all 331 rows that S10 L1/L1b can score.
   - 49k tokens is at least 6x the widest input (wo_b, 8192). Damp stays 0.01.

Two checks done before any GPU work:

- CPU selftest: GPTQ with H = I reproduces the RTN codes bit-exactly. On correlated inputs, the GPTQ/RTN proxy error
  is 0.539.
- RTN recomputed from the source equals the shipped overlay byte-for-byte for every linear of L1, L5 and L20.
