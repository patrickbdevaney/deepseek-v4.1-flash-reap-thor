# V4.1 Thor sprint: autonomous runbook (2026-11-24; owner: "don't hand back, sprint it")

The coordinator (Claude) runs this end to end with no owner checkpoints. Every fork has a pre-decided rule.
The owner is told results, not asked for decisions. Dates in SPRINT_SCHEDULE.md are upper bounds; each step
starts the moment its inputs exist.

## Standing defaults (decided now, not later)
- **Headless boot:** not done. It needs sudo and breaks remote desktop. If the K288 ledger does not fit, drop K by 4 per layer instead.
- **S1 depth:** after `full_b`, run the *bank-stability test*: kept-set saliency ranks and per-bucket coverage from the bank with a only vs a+b.
  - If top-288 membership changes < 2% per layer and >= 90% of kept experts have >= 5,120 effective tokens: c..e move to idle lane slots and nothing waits on them.
  - Otherwise c..e run before S2.
- **Seagate:** read-only source for REAP216 upload. Never written during GPU jobs.
- **HF:** GLM arms upload continues (owner-authorized). V4.1 builds are uploaded private only, until L2 results exist. The public card follows the honest-card rule.
- **Failures:** retry once after a root-cause fix. A second failure takes the stated fallback, and the run continues.

## Lane order (one model job at a time; next job queued before the current one ends)
1. S1 `full_a`, `full_b` → HOLD (automatic).
2. F-A K208: select → quant/assemble → G3 (AR/spec 8k+200k, md5, spec==AR) → L1 vs A192. *Pass* = default spine; *fail* = A192 stays, F-A data still anchors S2.
3. Bank-stability test (CPU, during 2) → maybe `rm HOLD` for c..e now, else later.
4. D2 full-model wiring test (spec==AR md5, decode tok/s) as soon as the D2 agent queues it.
5. S2-lite: fake-quant arms U256 / U288 / U320 at matched bytes, plus the F-A measured anchor. K = lowest kl32 meeting per-bucket caps. Tie → larger K.
6. S5: K-D2 build → G3 (CUDA vs fake-quant ±0.03 kl32; AR ≥ 24 @ 8k, ≥ 15 @ 200k; md5; spec==AR).
   - D2 G2 < 130 GB/s → K256 on Q2_K/IQ2_XXS (F-B).
7. S6 recovery (fold-only scales + router-bias match), accepted per layer on held-out kl32/top-1 only. S7 dense NVFP4/FP8 islands.
8. G0b 0.25 GB/s rerun, and any leftover S1 passes, in gaps.
9. S10 L1/L1b/L2: final vs F-A vs A192 (+ IQ1_M bar if disk allows) → write-up + private HF upload.
10. S8 cold tier (0.5 GB/s cap) and D2 prefill once v1 ships.

## Code track (agents, parallel, never hold the lane > 15 min)
- F-A agent: builder + gates + L1 driver.
- D2 agent: integration items 1-5 → wiring test queued.
- Next, spawned when F-A lands: S2-lite harness + S5 solver (per-bucket caps, two-constraint byte solver). Then S6/S7 scripts.

## Heartbeat
The coordinator wakes on every agent or job completion, or at least hourly. Each wakeup:
1. Read receipts.tsv, STATUS and the agents' reports.
2. Queue the next lane job.
3. Fix whatever failed.
4. Append one line to `docs/SPRINT_LOG.md`.

## Disk rule (added 11-24 03:00)
NVMe 174 GiB free after REAP192 deleted (HF sha256-verified). FA208 (~100 GiB) fits after full_a/b retire.
Before S1 c..e or the K-D2 build: park thor/A192 to the Seagate *between GPU jobs* (copy → sha256 verify → remove NVMe copy; restore script mirrors restore_engram_rows.sh). Only after F-A L1 has used it.
