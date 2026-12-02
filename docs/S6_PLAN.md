# S6 recovery on the U312 spine: plan and gates

Registered 2026-11-27, before any S6 data.

## What S6 changes

The runbook defines S6 as recovery through **fold-only scales plus router-bias match**. No weight is re-quantised, and the
build files are not rewritten.

1. **Output gains.**
   - Each resident slot gets a gain `g[L][s]` on its routed contribution.
   - It is applied by the engine as a multiplier on that slot's routing weight, which is exactly equivalent to scaling
     the expert's down projection.
   - MXFP4 super-experts keep `g = 1`. Their scales are powers of two, so the fold would not be exact; their
     quantisation error is also ~0.
2. **Router-bias match.**
   - A per-row delta `db[L][r]` is added to the noaux_tc *selection* bias only. Weights still come from the unbiased
     score, as in the engine's `k_router_p`.
   - It moves each resident expert's selection frequency toward the teacher's routed mass for that expert, plus the
     share of pruned experts' mass that the teacher-similarity map assigns to it.

Both are delivered as an engine sidecar (`V41_S6_SIDECAR=DIR`, s5-build branch), never folded into the spine. That keeps
every arm cheap to A/B on the production path (with the NVFP4 overlay), and reversible.

## Calibration data

- **Source:** S1 bank rows from `full_c`, `full_d` and `full_e`. These are disjoint from the 25 S2/H2H rows.
- **Signals:**
  - per-expert teacher routing frequencies (S1 banks);
  - U312 resident selection frequencies from the engine's routing telemetry ring (`V41_ROUTE_TELE`);
  - per-slot gains from the first moments of teacher vs U312 MoE outputs (torch replay, layer-sequential, as S2-lite).

## Prior that shapes the gate

On GLM-5.3, per-expert heal gains (median 0.766) improved a reconstruction proxy and changed end-to-end top-1 by
**zero** (SE 0.00075 on 241k tokens). Proxies did not predict the outcome. So S6 is judged only end to end, on held-out
rows, by the engine. Layer-local improvement is never sufficient.

## Arms

Each arm is evaluated with the engine scorer on the 23 H2H text rows, so it pairs directly with the production U312
scores already on disk.

| arm | content |
|---|---|
| S6b | router-bias match only (cheapest; no replay needed) |
| S6g | output gains only |
| S6bg | both |

## Gate (per arm, against production U312)

1. **P1:** overall paired d = kl32(arm) − kl32(U312) has 95% row-cluster CI upper < 0.
2. **P2:** no bucket with ≥ 4 rows has CI lower > 0.
3. **P3:** speed unchanged within noise.
   - 8k AR ≥ 24 tok/s (production 24.91; a sidecar adds one multiply per routed pair).
   - spec md5 == AR.
   - deterministic.
4. **Pick:** the passing arm with the most negative overall d. If none passes, S6 is closed with no change, and that
   is a valid result.

## Per-layer acceptance

The runbook says "accepted per layer on held-out kl32/top-1 only". This is done as layer **groups** (5 bands of 8
layers), applied cumulatively in order: a band's corrections are kept only if the arm's held-out d with that band
improves on the arm without it. That costs ≤ 5 extra engine evaluations of 9 dsml50k rows each (≈ 1 h each), instead
of 40 per-layer evaluations.

## Cost

- **S6b:** telemetry run (~1 h), plus fit (CPU), plus 23-row evaluation (~2.5 h).
- **S6g:** layer-sequential torch replay on calibration rows (~8–12 h, the S2-lite path), then evaluation.
- **Order:** S6b first. S6g only if S6b's result or time allows.

## Result (2026-11-27 10:15)

- **S6b: FAIL on P1.**
  - Overall d = -0.0004 [-0.0041, +0.0034] on 23 rows (159,636 tokens).
  - No well-sampled bucket is worse, and none is better.
  - Speed passed: 8k AR 25.13, spec 30.84, spec md5 == AR, deterministic.
  - The fit itself worked: routing distance to the target fell 0.057 → 0.043. Routing-frequency distortion simply isn't
    where U312 loses accuracy.
- **S6g: not run. S6 is CLOSED with no change.** Reasons, recorded before any S6g data:
  - The matched GLM-5.3 prior (per-expert output gains moved a proxy, and end-to-end top-1 by 0).
  - The S6b null result says the per-expert MoE pathway is not mis-calibrated in aggregate.
  - U312's measured loss is quantisation noise at IQ1_M, which a per-expert scalar cannot correct.
  - It would cost 8–12 h of single GPU time that the S10 write-up and the S8/D2 prefill items need.
