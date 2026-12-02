# S5 solver and S2-lite: pre-registered gates

Written 2026-11-24, before any S5 solver run and before any S2-lite measurement. The values live in
`ops/s5/gates.s5.json` (sha256 in the commit that adds this file). Changes after results exist need a dated
amendment line at the bottom, with the reason.

## U320 does not fit the ledger

The K288 ledger row 15 caps routed experts at 97,564,262,400 B. The lowest format is IQ1_M (7,741,440 B per expert; no
IQ1_S).

| arm | bytes | vs cap |
|---|---:|---:|
| U320, every expert IQ1_M | 99,090,432,000 | +1,526,169,600 |
| U320, 77 super-experts MXFP4, rest IQ1_M | 99,941,990,400 | +2,377,728,000 |
| largest uniform K, all IQ1_M | 315.07 per layer | |
| largest mean K, 77 super-experts MXFP4 + IQ1_M | 312.3 per layer | |

So "U320 at matched bytes" (runbook item 5) is not a possible arm. The top arm is **U312**. U320 is kept only as an
optional over-cap reference (it would need the cold-tier row 14 bytes, 2,919,628,800 B) and cannot be picked.

The ledger's own hand mix is 0 B under the cap. The report's "U256 at 2.143 bpw" mix is 486,604,800 B under it.

## Solver

Two constraints: total expert bytes <= the cap, and predicted kl per bucket <= the A192 build's prediction. Gates SG1-SG6 are
in the json. The proxy is `ops/isobyte`'s (sum/layer energy share, kappa per bucket, gamma 0.42). It is a seed. The K decision
belongs to S2-lite. Assumptions that are not measured:
- The S1 bucket kappas are mapped from the old buckets: toolcall <- agentic, multilingual <- multilingual, and longsession,
  knowledge and general <- general.
- The per-format error ratios come from `ops/isobyte/out/qerr.json` (ggml quantizers), not the D2 quantizer. On one tensor the
  D2 quantizer is about 11% better for IQ2, so the ratios are conservative for IQ2 relative to IQ1_M.

## S2-lite

Pick rule: the lowest overall kl32 among arms that meet every per-bucket cap. Tie -> the larger K.

Rows are the S1 held-out rows plus the s10 confirm rows. The held-out S1 rows contain **no long-session row**, so "session
order" is the row order only. It does not test cross-row state (there is no LRU in S2-lite). Multilingual has 3 S1 rows
and the old panel's rows; single-bucket verdicts on < 4 rows are reported, not decisive.

## Amendments

- 2026-11-24 ~12:19 (timestamp corrected from a wrong 12:25; after the first writer-gate run FAILED, before any solver or S2-lite run; no threshold in gates.s5.json changes).
  The writer `check` carried an unregistered sanity bound, imatrix-weighted weight error <= 0.16 for Q2_K. It failed on
  L5 teacher 148 (0.1726). Cause: Q2_K slots reuse POOL384's GPTQ bytes, whose diagonal weight error is 1.8-2.4x ggml RTN's
  (measured on 4 experts of L5: 0.095-0.173 vs 0.045-0.072; a different expert scores ~2.1). New rule for slots whose
  three projections all come from POOL384: the stored bytes must equal POOL384's bytes exactly, and eps < 0.5. Bounds on all
  other levels are unchanged. This was chosen after seeing the failure. OPEN: whether GPTQ bytes or RTN bytes are
  better for the model at Q2_K is not decided by this; diagonal eps favours RTN, GPTQ optimises the full Hessian.
- 2026-11-24 12:20-12:23, SG6. The first selftest run FAILED on the registered seed 0 (7 of 20 instances reported infeasible where
  brute force found a solution). Fix, after seeing the failure: an integer local search (`polish`) was added to the solver.
  No threshold changed. Seed 0 then passes. Fresh seeds 1-5 (100 instances): 2 false-infeasible, 0 wrong or invalid results.
  Worst excess over brute force on the tiny instances is 1.7-15.7% of the objective (the "within the duality gap" test is
  implied by dual <= brute force, so it is weak at this size). The real instance has gap <= 1e-4 (sweep), and its caps do not bind.
