# U312 finish line: fast path (owner 12-06 evening)

Owner request: the fastest, most efficient path from now to the GGUF + llama.cpp fork release, using what Claude and
the Thor can actually do. Claude usage is not a constraint (owner). The live schedule is `ops/progress/plan.py`
(page: http://192.168.1.146:8790/). This document explains each change from the previous plan and what it rests on.
Each number is tagged **measured** (and its source) or **estimate**.

**Projection:** final release **Wed 12-09 to Fri 12-11** (previous plan: Sat 12-12 to Mon 12-14, and before the
engine timebox, Mon 12-14 to Mon 12-21). If multi-stream decode (FP-1) fails its gate, add about 16–26 h.

## Update 12-06 (owner): evals last, attested

- **Order.** Every product ships first: the final build on HF, the engine on GitHub, the GGUF and the llama.cpp fork.
  Then their hashes are frozen and published. Then the PROTOCOL_V2 eval runs on exactly those bytes, with the
  evidence chain in `docs/eval/ATTESTATION.md`.
- **Projection.** Products about **Tue 12-08 to Wed 12-09**; attested evals published about **Wed 12-09 to Sat 12-12**.
- **GGUF disk blocker.** The GGUF is about 102 GB. NVMe has 139 GiB free against the 60 GiB floor, and the Seagate is
  99% full. So the conversion needs about 25 GiB of consumer-checked cleanup of project scratch first: the losing
  lever 2 arm after the 2b verdict, plus other stale scratch. The conversion therefore starts after the 2b report,
  not "tonight".

## The binding constraint

Only the GPU lane is serial: one job at a time, nothing beside the engine (unified-memory OOM rule). Every CPU segment
(registration, harness, GGUF conversion, releases, reports) overlaps it. So the release date is set by
**total GPU hours + hand-off gaps**. The fast path does two things:

1. Cut the GPU hours of each step with exact or distribution-exact techniques. No quality-relevant shortcut is taken:
   no gate rows are dropped, and no registered rule changes after its data exists.
2. Remove idle GPU time: pre-queue each next job, pre-draft each CPU step before its input lands, and fill
   the one remaining gap with engine work.

## GPU lane, in order

| # | Segment | Old h | Fast h | Technique |
|---|---|---|---|---|
| 0 | l2b_run (running) | live | live | **measured** 499 s/row; ends ~22:00–22:25 tonight |
| 1 | l3_fid_skip | 0.5–1.5 | 0.5–1.5 | already queued behind l2b (zero hand-off) |
| 2 | engine_core | 6–12 | **3–6** | owner timebox; API, streaming and the C1 prefix cache already ship (engine README). Left: G2 raw-token continuation, the 1M-context re-gate on the s5 engine, and the 460k speed rerun |
| 3 | engine_batch | — | **4–10** | **FP-1** multi-stream decode (new) |
| 4 | l3_onpolicy | 6–14 | **2–4** | **FP-4** batched free-run |
| 5 | l3_teacher | 6–16 | **2–5** | **FP-5** one layer-major teacher pass |
| 6 | l3_train | 12–24 | **6–12** | **FP-6** big steps, early stop |
| 7 | l3_gate | 16–24 | **12–18** | **FP-7** candidate arm only |
| 8 | eval_run | 58–62 | **32–46** | **FP-8** batched T-suites + prefix cache |
| 9 | gguf_validate | 8–16 | **3–6** | **FP-9** convert early; validate is a short kl + serving check |

GPU-lane time left: about 80–125 h (schedule model, including the running l2b job and hand-offs), down from 194–342 h in the first plan.

## The techniques

**FP-1: multi-stream decode (the largest single lever).** The engine serves one request at a time (README "Limits":
"a bandwidth-bound decode at batch 1 has nothing to gain from batching"). That holds for one user. It does not
hold for an eval or a data-generation run, which are throughput jobs.
- **Measured basis:** the speculative path already verifies 4 rows (K=3) in one pass. It averages 2.913 accepted
  tokens a round for 1.345× over AR (README), so a 4-row step costs about 2.2× a 1-row step (inferred).
- **Estimate:** 4 independent sequences per step therefore give about 1.8× aggregate throughput over AR (about 45
  tok/s), and 8 sequences somewhat more. Routed-expert bytes do not amortise across sequences the way dense bytes do,
  so the gain is sub-linear.
- **Build:** per-sequence KV/compressor/Engram state slots, M = n_streams decode through the existing M > 1 kernels,
  and a server/batch client that keeps the slots full (continuous batching).
- **Gate (register before building):** aggregate ≥ 1.4× AR at 4 streams on the bench prompts; each stream's greedy
  ids identical to a batch-1 run (exact kernels hold up to 8 rows: memory "spec verify-width exactness"); sampled
  rows draw from the same distribution.
- **If it fails:** stop at the time box and run the eval single-stream as registered.

**FP-3: pre-draft the lever 3 registration.** Write the gate text, the trainer and the data builder now, with CPU
selftests, while l2b and fid-skip occupy the GPU. Only the check-3 timing numbers go in after fid-skip, so the step
takes 0.5–2 h instead of 4–12. The gate is still registered in SPRINT_LOG before any lever 3 data exists.

**FP-4: batched on-policy generation.** About 0.3–0.4M tokens of U312 code completions, at the L2 gate's 4,096 cap
(the loops live in the tails it must see). Batched at about 45–60 tok/s aggregate (estimate), instead of 25.

**FP-5: one teacher pass.** Teacher scoring is layer-major and weight-read-bound: about 1.5 h per 40-layer pass
(**measured**, fid 12-06), against compute of minutes for 0.4M tokens (estimate). Scoring the whole stream in one pass,
instead of about six 64k-token chunks at ~1.8 h each, removes about five weight passes. Chunk size is bounded by
activation memory: time one layer at the full size first, and fall back to the largest chunk under 100 GiB peak.

**FP-6: training.**
- Option A trains RMSNorm gains only: zero bytes, zero speed cost, nothing new in the engine. Train on the cached
  teacher top-32, so no teacher at train time.
- Use 64k-token steps to amortise the per-layer reads. The ~25 min per 16k-token step estimate is read-dominated.
- Budget: 0.3M tokens. Stop when the held-in KL stops improving (registered rule), well inside the registered 24 h cap.

**FP-7: gate the candidate only.**
- Control (U312g) rows are already cached, so the candidate arm runs alone: L1 69 rows (9.5 h **measured** for U2b),
  the five code-gen L2 suites plus guards, and 8k speed.
- The L2 subset stays at batch 1, so it replays the S10 header exactly (memory: replay the baseline argv).
- Eval and GGUF start from the gate verdict, not from the HF upload.

**FP-8: the protocol run.**
- 4.61M output tokens (registered).
- Thinking (T) suites use the batch client at about 45–60 tok/s aggregate (estimate), instead of the registered
  27 tok/s blended. That is decode ~23–30 h instead of 47.7 h, plus ~4 h prefill with the prefix cache (AA-LCR document
  sets prefilled once; registered), plus judge work overlapped on the 3090.
- The greedy KernelBench continuation suite stays at batch 1 (exact split-and-continue, G2).
- Batching does not change what is sampled: each row is distribution-exact. It is a throughput change, recorded as a
  pre-data note in SPRINT_LOG. Item counts, caps, effort and scoring are unchanged.
- The unchanged item budget (§1 rule n_s = min(n_planned, ⌊B_s / μ̂_s⌋)) is now reached sooner; any time left funds
  Tier 2 exactly as registered.

**FP-9: GGUF from now.**
- fork-pub already has the V4.1 converter, the Engram row files and `GGML_TYPE_NVFP4`.
- U312's routed experts are thor-v1 Q2_K/Q3_K, decoded bit-exact against ggml (engine README), so they repack without
  requantisation. The GPTQ NVFP4 overlay maps to GGML NVFP4; check that its block/global scales map exactly.
- Convert U312+GPTQ tonight on the CPU lane (MemoryMax 6G, `--use-temp-file`).
- Lever 3 option A changes only small F32 norm tensors, so the final GGUF is a minutes-long tensor swap.
- Validation: kl vs the CUDA engine on 12 L1 rows, plus a llama-server speed and serving check. llama.cpp measured
  ~150 tok/s prefill and ~12 tok/s decode (README).

**FP-0: hand-offs.** Every next GPU job is queued behind the running unit, as v41-l3-fid-skip is now, so a hand-off
takes minutes, not up to an hour (TICK_H 0.5 → 0.15 h).

## CPU lane, now through the eval

| Now (while l2b, fid-skip and engine run) | Next | Late |
|---|---|---|
| l3 gate text + trainer + data builder (FP-3); GGUF convert (FP-9); PROTOCOL_V2 harness + batch client; local judge on the 3090; release card / README drafts | l2b verdict + release; engine public push; GGUF norm swap | eval scoring streamed during the run; RESULTS.md; GGUF upload + fork push |

## What could still slip

- **FP-1 fails its gate.** The eval goes back to 58–62 h, on-policy to 6–14 h. The final date moves to about 12-10
  to 12-12.
- **Lever 3 fails its gate.** The release proceeds with U312+GPTQ. The gate verdict still arrives on time, so the
  date does not move.
- **Teacher one-pass memory.** If it does not fit, fall back to large chunks (+1–3 h).
- **NVFP4 scale mapping.** If GGML NVFP4 cannot hold the overlay's scales exactly, the dense part ships as Q8_0 (a
  documented size and fidelity delta) or needs a fork patch (+4–8 h CPU, off the critical path until the eval ends).
