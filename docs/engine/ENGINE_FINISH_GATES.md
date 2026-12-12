# Engine finish gates: engine_core and engine_batch

> **DRAFT. NOT REGISTERED.** Written 2026-12-06 before any engine_core or engine_batch data exists. A gate only binds
> once the supervisor registers it in `docs/SPRINT_LOG.md`, verbatim or amended, before its run starts. Until then,
> nothing in this file is a commitment.

Common to both segments:

- Build: U312 = `$W/thor/KU312` + the GPTQ NVFP4 overlay `$W/thor/overlay_nvfp4_gptq` (`DSV4_NVFP4_OVERLAY`).
- Engine: `~/v41-s5/cuda`. engine_core reuses the unchanged `build/v41_decode` (md5 `ef6c59cd975d`, the binary
  behind the 12-05 460k run) for steps 1–2. Only `build/v41_server` is rebuilt, with the G2 patch.
- One GPU job at a time through `ops/zenith/gpuq.sh` (`GPUQ_MIN_GIB=108`).
- Every server launch asserts its identity three ways: `/proc/PID/exe` is the built binary; the command line carries
  the expected `--ckpt` and a unique `--model`; the environment carries the GPTQ overlay. `/health` must return
  that model name before and after the client runs. The server is stopped by PID.

## engine_core (driver `ops/engine/engine_core.sh`, queued behind v41-l3-fid-skip)

### E-G2: raw-token continuation (PROTOCOL_V2 §3.1, pilot gate G2)

- **Change.** `POST /v1/completions` accepts `"prompt": [ids]`, used verbatim: no BOS is added and nothing goes
  through text. A string prompt behaves as before. Patch: `ops/engine/g2.patch`, on `~/v41-s5` branch
  `engine-g2-raw-ids`, not committed.
- **Items.**
  - Held-in rows of `$W/corpus` (`heldout == false`): text buckets code, agentic, math, general, science and
    multilingual, interleaved; numpy seed 20261206.
  - Prompt: the first 1,024 tokens of the row, which start with BOS.
  - Decoding: greedy, raw continuation with no chat template.
  - An item is eligible if its unsplit run (`max_tokens` 3,072) gives more than 2,048 tokens and has no EOS in the
    first 2,048. Candidates are taken in draw order until 10 are eligible, up to 24 tried.
- **Server.** `--seqmax 65536` (PROTOCOL_V2 launch A), `--spec 3`, all other engine defaults (S8 suffix drafting
  on). Two arms:
  - **c1** (session cache on, the eval's serving config):
    1. Unsplit runs for all items.
    2. Split runs (`max_tokens` 2,048) for all items.
    3. Continuations for all items: prompt ids + split ids, `max_tokens` 1,024.

    Each phase finishes before the next starts, so every continuation runs after other sessions have.
  - **cold** (`V41_C1=0`, a new server): continuation only, from the c1 reference prompt + full[:2048]. The split
    point is re-prefilled, with no snapshot to restore.
- **PASS** if, in each arm, 10/10 items are token-identical to the unsplit run, EOS included:
  - split ids == full[:2048] (c1 arm only);
  - continuation ids == full[2048:].

  Anything else is a FAIL. The failure is reported as the first differing position per item.
- **On FAIL** (PROTOCOL_V2 as registered): no continuation is used. Every T-suite runs at `C_op = C_max` and the
  budget re-plans.
- **Output:** `$W/engine_core/g2_{c1,cold,verdict}.json`, with per-item ids, prefill timings, served identity,
  engine sha256 and branch.
- **Known risk, which is why this gate exists.** On the cold arm the 2,048 split tokens are re-prefilled through the
  M > 1 prefill kernels. They were generated through the M = 1 decode kernels. Bit-identity holds only where the
  kernels match: memory "spec verify-width exactness" (up to 8 rows), and `--consistency`, which reports near-tie
  flips. So a near-tie flip on the cold arm is plausible. Under this draft it is a FAIL, not a waiver.

### E-1M: 1M-context re-gate (replays the s08 `ctx1m` gate, PASSED 2026-10-25 on A192 with the older engine)

- **Original** (`cuda/CHAIN_STEPS.sh ctx1m`, run through `ops/chain2.sh` as a 14,400 s soft step):
  - Command: `v41_decode --ckpt A192 --keepset s04/keepset.json --engram $W/engram_rows --seqmax 1048576 --chunk 128
    --ids-file $W/s08/ids64k.txt --n 64 --json s08/ctx1m_A192.json`.
  - Pass meant: exit 0 within 4 h ("1,048,576-token state allocation fits, decode after a 64K prefill"), then a
    page-cache reclaim with MemAvailable ≥ 100 GiB.
  - Measured then: state 1.66 GiB, prefill 35.9 tok/s, decode 6.59 tok/s.
- **Re-gate.** The same argv and the same `ids64k.txt`, with ckpt/keepset = KU312 and the GPTQ overlay, AR
  (`V41_SFX=0`, no `--spec`, as the original). It runs through `ops/fa/fa_arm.sh`, whose guard SIGTERMs the run below
  2 GiB MemAvailable; `--repeat 1` equals the original's single run.
- **PASS** requires all of:
  - exit 0 within `FA_TIMEOUT=4h`;
  - JSON `seqmax == 1048576`, 65,536 prompt ids and 64 generated ids;
  - MemAvailable ≥ 100 GiB after the drop-caches reclaim.
- **Reported, not gated:** state GiB, prefill and decode tok/s, minimum MemAvailable.
- **Note.** The s5 engine's state at seqmax 524,288 is 3.63 GiB (12-05 log), against 1.66 GiB at 1M on the old
  engine. The 1M state on s5 is therefore expected at about 7 GiB (estimate). The 12-05 460k AR run bottomed at
  12.0 GiB MemAvailable, so the headroom is real but smaller than in October.

### E-460k: 460k speed rerun (informational, no pass/fail)

- **Argv:** `ops/speed460k.sh` replayed exactly. `fa_arm.sh … KU312 keepset 524288 ops/logs/s0/ids/ids_460000.txt
  256 1`, first AR (`V41_SFX=0`), then `--spec 3`, both with the GPTQ overlay and `FA_TIMEOUT=6h`. Tags are
  `KU312g_c460k_{ar,spec}_ec`.
- **Compared against** the measured 12-05 run (`ops/logs/speed460k.log`, binary md5 `ef6c59cd975d`):

  | Arm | Decode | Prefill |
  |---|---:|---:|
  | AR | 21.57 tok/s | 317.9 tok/s |
  | spec K=3 | 24.68 tok/s | 317.2 tok/s |

- **Reported:** delta vs 12-05, and min MemAvailable (12-05: 12.04 GiB AR, 4.31 GiB spec).
- **Same binary.** The engine binary is unchanged since 12-05, so this re-measures an identical configuration. It
  is a run-to-run repeatability point, not a new engine number. `EC_SKIP_460K=1` skips it and saves about 0.9 GPU-h.

## engine_batch (FP-1 multi-stream decode)

**REGISTERED 2026-12-06 21:47 (tick 166), before any engine_batch build or data.** Bench prompts, fixed now (the
README's "six bench prompts" set could not be located as a file, so this list replaces it; dated decision): six
chat-template prompts, greedy unless stated, overlay GPTQ, seqmax 524288 in every arm:
1. `press` = "Write a short paragraph about the history of the printing press." (the README AR reference prompt,
   ops/bench/ab_decode.sh);
2-6. ids `chat00`, `code06`, `math12`, `agentic18`, `long0` (long0 = ops/bench/heldout/long_zenith.txt + its
   question) from ops/bench/heldout_prompts.jsonl (sha256 e881908c...6dd1, long_zenith.txt sha256 2a5ffb58...13c3).
B-1 runs the four short prompts `press, chat00, code06, math12` as the 4 concurrent streams. B-2 runs all six: four
start together, `agentic18` and `long0` are admitted as soon as a slot frees (the mid-run admission test), and every
stream is compared with its own batch-1 run. B-3 seeds = 1..8 (each seed applied to every prompt; T 1.0, top_p 0.95,
256 tokens). The draft below is the gate text, verbatim as committed with this note.

- **B-1 throughput.** Aggregate decode tok/s at 4 concurrent streams ≥ **1.4×** the batch-1 AR tok/s, on the same
  bench prompts, build, overlay and seqmax.
  - Measure each over the same generated-token window: 256 tokens per stream, greedy, `V41_SFX=0`, no spec in either
    arm.
  - The batch-1 AR baseline is measured in the same session as the batch run, not taken from cache.
- **B-2 greedy exactness.** Every stream's greedy ids at batch 4 (and at every other batch width shipped) are
  identical to the same prompt run at batch 1, for all bench prompts.
  - This includes streams joining or leaving mid-run (continuous batching): at least one test where a stream is
    admitted while others are mid-decode.
  - Batch rows must stay within the M ≤ 8 exact-kernel range (memory "spec verify-width exactness"). Wider batches
    are not shipped unless they pass this check.
- **B-3 seeded sampled exactness (ATTESTATION E6).** For seeded sampled requests (PROTOCOL_V2 T-mode: T 1.0,
  top_p 0.95, per-item seed), the generated ids at batch N are identical to batch 1 for the same seed.
  - The per-row RNG stream must depend only on (seed, position), never on batch slot or co-tenants.
  - Checked on ≥ 8 seeds × the bench prompts, at batch 4 with mixed co-tenants.
- **B-4 distribution-exact sampling.** Each row samples from the same distribution as the batch-1 sampler: the
  two-stage head's bf16 rescore window, top_p nucleus and Gumbel-max are unchanged per row. The bound is TV ≤ 2×10⁻⁹
  against the full bf16 head, the README's measured bound for batch 1, on ≥ 100 rows. B-3 implies B-4 given the
  batch-1 sampler; both are recorded.
- **FAIL or time box (4–10 h):** revert to single stream and set `ops/progress/state/engine_batch.json` with a note.
  The eval runs single-stream as registered (FAST_PATH "If it fails").
