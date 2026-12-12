# Lever 2 plan: sensitive-expert upgrades, byte-neutral (DRAFT, not a gate)

*Written 2026-12-03 16:55 by headless supervisor tick 118. Not a registered gate. The gate is registered in
SPRINT_LOG before any A/B data, once the ranking pass below has run.*

## Budget (measured, rule registered 12-03 15:48 before the data)

- Measurement: `ops/levers/l2_mem200k.sh` (unit v41-l2-mem), current engine md5 ef6c59cd975d, U312 + GPTQ overlay,
  200k prompt, seqmax 524288 (state 3.63 GiB), 1 s MemAvailable samples.
  - AR: min MemAvailable 10.70 GiB; prefill 357.4-358.2 tok/s; decode 23.37 tok/s (3 runs, greedy identical).
  - Spec K=3 (drafter 7.39 GiB resident): **min MemAvailable 4.35 GiB** (4,562,180 kB); prefill 359.2 tok/s;
    decode 28.15 tok/s (27.84-28.47).
- Rule: B_max = min MemAvailable(spec) − 4 GiB = **0.35 GiB ≤ 0.5 GiB → lever 2 must be byte-neutral.**
- Not counted, by the rule: a headless boot (+1.5-2 GiB, owner estimate) or a smaller deploy seqmax. Using either to
  fund lever 2 is an owner decision (docs/OWNER_ATTENTION.md 12-03 16:55), not something to adopt after the data.

## What byte-neutral means for U312

The engine serves IQ1_M, IQ2_XXS, IQ2_XS, Q3_K and MXFP4 expert pools (no IQ1_S). IQ1_M is the floor, so an upgrade can
only be paid for by (i) demoting an existing upgrade or (ii) dropping a kept expert. Today's spend above the IQ1_M floor:
40 IQ2 slots + 4 Q3_K slots (the 77 MXFP4 super-experts are protected, bit-exact; not touched).

| Arm | Funding | Coverage risk | Size |
|---|---|---|---|
| **2a (first)** | Re-rank the 44 upgraded slots plus every IQ1_M slot with the new sensitivity score; move upgrades to the top of the new ranking, same byte total | none (same keep set) | at most 44 slots move; small expected effect |
| 2b | Drop the N least-needed kept experts (each 7.74 MB at IQ1_M funds ~3 IQ2_XS upgrades, est. +2.5 MB each) | **real**: dropping conflicts with the owner's "no lost subject" priority | ~3N upgrades |

2b may only drop experts that queue item a (knowledge-coverage check: per-subdomain teacher routing mass) shows carry
no subdomain. **So item a runs before arm 2b** (owner 13:45 allows slotting an earlier queue item into a gap; here it is
also the data 2b needs). 2a does not depend on it.

## Ranking (the data pass, before the gate)

Score per kept expert e in layer L: `S[L,e] = qerr_imatrix[L,e] × mass[L,e]` (+ per-topic term below).
- `qerr_imatrix`: imatrix-weighted relative reconstruction error of e's served pool vs its MXFP4 source (CPU, from the
  KU312 layer files + the source shards; `ops/isobyte/qerr_probe.py` machinery), measured per format so the gain of
  each candidate upgrade is known, not just the current error.
- `mass`: routing mass from the S1/s03 bank (held-out rows excluded).
- Per-topic term: the S10 L1 per-bucket losses (U312 vs base) weight the buckets whose experts are upgraded first.
Output: ranked list + the 2a allocation (same bytes, asserted to the byte against 97,564,262,400 B).

## Draft gate (to be finalised and registered before the A/B)

Same as lever 1: control = U312 + GPTQ overlay; A/B on all 69 S10 L1 held-out rows; PASS iff kl32 d upper CI < 0;
no bucket worse beyond its CI; 8k AR ≥ 24.0 tok/s; resident bytes not above the control's (asserted).

## Arm 2a: allocation rule and gate (REGISTERED 2026-12-03 16:55 (commit a321902 16:55:23; first ranking output 16:56:16), tick 118, before any ranking or A/B data)

**Allocation rule (fixed before the ranking finishes).** From `ops/levers/l2_rank.py report`:
- Budget = the extra bytes the current 44 upgrades spend above IQ1_M (computed from thor.json `alloc`); the new
  allocation's total expert bytes must be ≤ 97,564,262,400 B (asserted to the byte at build).
- Greedy by gain per MB over (expert, format ∈ {IQ2_XXS, IQ2_XS, Q3_K}), at most one format per expert, every other
  kept non-MXFP4 expert at IQ1_M. Keep set unchanged; the 77 MXFP4 super-experts unchanged.
- The prefilter self-check (`prefilter_ok`) must be true; if false, rerun with a larger --top-frac before building.
- **Null shortcut:** if the new upgrade set overlaps the current one in ≥ 90% of slots (same expert, any upgraded
  format), arm 2a is logged as null and not built (nothing to test).

**Gate.** Engine `~/v41-s5/cuda/build/v41_decode` (sha256 recorded), teacher-forced, every S10 L1 held-out row
(69 rows, the same panels as lever 1):
- control = U312 + GPTQ overlay (the released config), re-run fresh in the same job sequence;
- lever = U312-2a layer files (new directory, KU312 untouched) + GPTQ overlay.
1. **Quality (primary):** d = kl32(lever) − kl32(control), pooled over all tokens, 95% row-cluster bootstrap CI
   (`ops/lib/stats.paired_diff`, 2000 draws). PASS iff the CI upper bound < 0.
2. **No subject lost (owner priority):** no S10 L1 bucket with its per-bucket d CI lower bound > 0 (i.e. no bucket
   significantly worse). Any such bucket fails the lever even if 1 passes.
3. **Speed:** 8k AR decode ≥ 24.0 tok/s.
4. **Bytes:** resident expert bytes ≤ the control's (asserted, not estimated).
5. **Sanity:** control kl32 within 0.01 of lever 1's measured 0.4730 (else void, investigated).
All of 1-4 must pass to keep. Null or negative results are logged as is; the current allocation stays.

## Arm 2b: DRAFT redesign after the coverage result (tick 150, 2026-12-06; NOT registered, no ranking data yet)

What the coverage result (docs/COVERAGE_RESULT.md) changes:
- **Flag (a) CSS is a routing-mass problem.** 38% of its teacher top-6 weight lands on dropped experts, and code as a
  family routes ~3x more mass to them than prose. Dropping more experts to fund upgrades, the original 2b, moves the
  wrong way for flag (a).
- **Flag (b) zul_Latn is a fidelity problem with low dropped mass** (m 0.050). Upgrades to the kept experts it routes
  to are the candidate fix, not un-pruning.
- **2a's FAIL** (equal-byte re-allocation moved damage between buckets) warns that a pure upgrade reshuffle is near
  zero-sum. The 2b funding must come from experts that genuinely carry nothing.

Proposed arm **2b = byte-neutral expert swap + targeted upgrades**. Keep-set size stays 312, total expert bytes stay
≤ 97,564,262,400 B, and the 77 MXFP4 super-experts are untouched.
1. **Drop candidates:** kept non-MXFP4 experts whose teacher routing mass is below a fixed share (to be fixed at
   registration, e.g. < 0.25 × the layer's median kept-expert mass) in EVERY one of the 135 coverage subdomains
   (cov_a-d routing/L*_idx,_w) AND in the S1/s03 bank (held-out rows excluded).
2. **Add candidates:** dropped experts ranked by teacher routing mass on the code family (github_code + hdl
   subdomains, CSS/HTML first), each added at IQ1_M, quantized from the MXFP4 source (Seagate, read-only) with
   s5_build's per-expert path.
3. **Upgrades:** any bytes left after swaps (drops beyond adds) go to IQ2_XS upgrades on the kept experts with the
   highest zul_Latn routing mass, by l2_rank's gain/MB.
4. Swaps are capped per layer (e.g. ≤ 8, to be fixed at registration), so no layer's routing changes wholesale.

Gate draft: the 2a gate verbatim (69 L1 rows, d upper CI < 0, no bucket CI-lower > 0, 8k AR ≥ 24.0, bytes), PLUS
coverage: re-score the coverage panel on the 2b build and require code:CSS m to fall and zul_Latn k not to rise (CI),
with no new subdomain flagged under the registered 12-04 rule.

Engineering it needs:
- a keep-set-changing patch builder (the l2 patch path only changes levels; a swap changes keepset.json, slot_of, the
  pools and the engine's router mask);
- the per-subdomain per-expert mass table (CPU, from the kept routing);
- a check that the engine reads the build's own keepset for re-routing.

Next: fix the thresholds and register the allocation rule + gate in SPRINT_LOG BEFORE the mass table is computed (as 2a did), then build the mass table (CPU) and the swap builder.

## Arm 2b: REGISTERED allocation rule + gate (tick 151, 2026-12-06 05:58, before the mass table exists)

Inputs, fixed now: U312 plan ($W/s5/plan_U312.json), keepset sha256 3c866f2d..., coverage teacher routing
($W/s1/corpus_cov_{a..d}/routing/L*_idx,_w, all 135 panel subdomains, token sets as in the 12-04 12:18 rule), s03 bank
($W/s03/bank/L*.npz `sq` summed over its 9 buckets, held-out rows excluded by the bank; the bank l2_rank used for 2a. Corrected 06:00 tick 151 before any data: first written as $W/s1/bank by mistake). Share of expert e in subdomain s at layer L:
`share_{s,L}(e) = Σ_tokens top-6 weight on e / Σ_tokens all top-6 weight` (layer L, token set of s).

1. **Drop set D_L** (per layer): kept, non-MXFP4 experts e with `share_{s,L}(e) < 0.25 × median_{kept e'} share_{s,L}(e')`
   for **every** one of the 135 subdomains, AND bank mass `sq_L(e) < 0.25 × median_{kept} sq_L`.
2. **Add set A_L** (per layer): dropped experts ranked by code-family share = unweighted mean of `share_{s,L}` over the
   32 code subdomains (30 github_code + 2 hdl). Eligible only if that mean ≥ the median kept-expert code-family share
   at L. Each add is quantized to IQ1_M from the MXFP4 source (Seagate, read-only) with s5_build's per-expert path.
3. **Swaps:** `n_L = min(|D_L|, |A_L eligible|, 8)`. Drop the n_L members of D_L with the lowest max-over-subdomains
   share; add the top n_L of A_L. Keep-set size stays exactly 312 per layer; the 77 MXFP4 super-experts are untouched.
4. **Leftover bytes** = Σ over swaps of bytes(dropped expert's current level) − bytes(IQ1_M add). Spent on IQ1_M→IQ2_XS
   upgrades of kept non-MXFP4 experts ranked by `share_{zul_Latn,L}(e) × (eps_IQ1_M − eps_IQ2_XS)` per extra MB (eps by
   ops/isobyte/qerr_probe as in l2_rank), greedily while bytes remain. Total expert bytes ≤ 97,564,262,400 B.
5. **Degenerate outcomes, decided now:** if Σ n_L = 0, arm 2b is NOT built (logged as "no swap candidates", lever 2
   closes on 2a FAIL). If leftover bytes buy 0 upgrades, 2b is swap-only and gate criterion C2 below is skipped (C3
   still applies to zul_Latn).

**Gate (all must hold, measured on the built 2b vs the U312g control, both with the GPTQ overlay):**
- G1: the 2a gate verbatim (69 L1 rows; overall paired d kl32 CI-upper < 0; no bucket with CI-lower > 0; 8k AR ≥ 24.0
  tok/s; bytes within budget).
- C1: code:CSS paired d of k (token-mean kl32, doc bootstrap 10,000, seed 0) CI-upper < 0.
- C2: lang:zul_Latn paired d of k CI-upper < 0 (only when upgrades were bought, see 5).
- C3: no subdomain newly flagged under the 12-04 12:18 rule (fences recomputed on the 2b arm's own results), and no
  family-pooled d k (essential_web, fw2, github_code+hdl) with CI-lower > 0.
Fail any → 2b FAIL, nothing ships, logged as is.

### Arm 2b selection result (tick 151, 2026-12-06 06:01; ops/levers/l2b_mass.py, $W/lever2/b/selection.json)
3 swaps: L13 148→188, L14 358→297, L18 72→46 (all IQ1_M drops). Leftover 0 B → swap-only, C2 skipped (rule step 5).
