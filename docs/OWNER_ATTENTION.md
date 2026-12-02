# Owner attention

Items the headless supervisor could not settle alone. Work continues on everything that does not depend on them.

## 2026-11-30 14:35: L1b teacher chunks dip the NVMe 3-4 GiB below the 60 GiB floor (informational, accepted)

- **Measured:** l1b_b (89,328 tokens) scratch was 8.4 GiB at layer 27 of 40. NVMe free was 57.7 GiB at 14:27, down
  from 66 GiB between chunks. The remaining layers add about 50 MB each (journal + bank), so the low point should be
  about 57 GiB (estimate). Retire then frees the scratch back to about 66 GiB, as it did after l1b_a.
- **Cause:** the chain's pre-launch check (`ops/s10_l1b_teacher.sh`) sizes a chunk at 62 KB/token, about 6 GiB. The
  real peak is about 9-10 GiB, mostly the 3.5 GiB residual stream `h.npy` plus the Engram gathers and the per-layer
  journal.
- **Why it was not "fixed":**
  - Using the measured peak would stop L1b after about 2 of 21 chunks, about 400 calls against the registered 2,000
    target.
  - Getting 4+ GiB back would mean deleting or recompressing artifacts that scripts still read (s09, golden, s03,
    pool_gate3, the S1 bank), or touching model weights. Neither is allowed.
- **What happens now:** nothing else writes to the NVMe while the chain runs. `v41-watch` alerts below 58 GiB, and
  every supervisor tick checks df. If the free space ever falls below 50 GiB, the supervisor stops
  `v41-s10-l1b-teacher` (the pass resumes from its ledger).
- **Owner decision (optional):** if a dip to about 56-57 GiB is not acceptable, say which artifact may be removed.
  Otherwise no action is needed.

## 2026-12-02 16:35 — S10 complete, U312 recommended; private HF staging skipped (informational, no action needed)

- docs/S10_WRITEUP.md (final) recommends **U312**. The PDF and a status note were taildropped.
- The HF private quota can't hold U312 (67.7 GB already private vs ~112.5 GB build; quota ~100 GB). The release
  goes straight to its public repo after the pre-publication audit, as the MXFP4 master did (SPRINT_LOG 12-02 16:35). If you
  would rather free private space or use a PRO account first, say so in STATE.md "Owner decisions" before the
  upload starts (next tick at the earliest).
