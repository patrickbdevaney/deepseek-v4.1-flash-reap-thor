# GGUF parity package (owner, 2026-12-10)

Goal: the U312 GGUF on the llama.cpp fork offers what the CUDA server offers, or the card says plainly what it doesn't.
It is a `v11_release` dependency (`ops/progress/plan.py` segment `gguf_parity`).

## Inventory (2026-12-10, read from disk)

| Piece | State |
|---|---|
| GGUF | `$W/gguf/full` (Seagate symlink), 97.6 GiB; fork branch `v41-moe-cuda-fix` @ 9d19db67f |
| Vision | mmproj exists: `$W/s09/mmproj/mmproj-DeepSeek-V4.1-Flash-1017-bf16.gguf`, 0.91 GiB. Spot-checked on A192 only |
| Drafter | exists on the Seagate: `v41_cold/s09/dspark2/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`, 7.43 GiB. Measured on A192 only. Its target_layers must read [37,38,39]: check before use |
| Memory | U312 serving at 16K: `serve_mem.tsv` plateaus near 16.4 GiB MemAvailable, so drafter + mmproj (8.3 GiB) should fit (estimate) |
| Long context | fork README (A192): one 32K prompt takes ~14.6 min to prefill, 8K about 1 min. Growth is steeper than linear, so 128K is hours and 1M may be impractical; measure before deciding |
| `thor/start.sh` | hard-codes the A192 shard names; needs U312 |

## Gates P1 and P2 (REGISTERED 2026-12-10, before any U312 data)

Both use greedy decoding, `-c 16384 -np 1`, the fork build above, and run inside gpuq. If v1.1 ships a different build,
they rerun on that build.

- **P1 vision.** 12 generated images (4 short printed strings, 4 counts of same-coloured shapes, 4 "which bar is
  tallest"), one question each, plus `tools/mtmd/test-1.jpeg`. PASS = at least 10/12 exact after case/punctuation
  normalisation, AND the newspaper answer contains "MEN WALK ON MOON", AND no server error.
  FAIL = the card doesn't claim image input.
- **P2 drafter.** 12 fixed text prompts, up to 256 tokens, plain vs `--spec-type draft-dspark`, 3 drafts, p-min 0.5. PASS =
  median per-prompt decode speed ratio at least 1.10, AND minimum MemAvailable at least 3 GiB, AND the existing
  `serve_check.py` cases pass with the drafter on. FAIL = the drafter isn't recommended on the card.
  Reported, not gated: acceptance rate, byte-identical outputs (known not to hold on A192: near-ties flip).

## Not registered yet

- **P3 long context:** time a 32K prefill on U312 first, then decide the 128K/1M scope from the measurement. There is no
  teacher cache at 128K, so a KL gate there needs a new reference.
- **P5 llama-server tuning:** start.sh defaults for U312, card text.

## Order

1. CPU: P1/P2 scripts + selftest. 2. GPU, after the GPTQ-IQ1M screen decides the build. 3. P3 timing in the same GPU job.

## Implementation notes (2026-12-10, before data; the gates above are unchanged)

- Scripts: `ops/gguf/parity.py` (selftest PASS on a stub server, no model run yet) and `ops/gguf/parity.sh` (GPU queue,
  after the GPTQ-IQ1M run). Log `ops/logs/gguf_parity.log`; results `$W/gguf/parity/`.
- P2's drafter arm also has the mmproj loaded, so its memory test is the harder, real configuration.
- P2 also needs the server to report drafted tokens > 0, so that a drafter that silently didn't load can't be scored.
- The server is killed below 2 GiB MemAvailable (OOM protection). That fails P2.
- P3 here is one 32,768-token prefill at `-c 40960`, 2 h limit, reported only.
- If the G1M screen passes, the job skips: the GGUF must be rebuilt first.
- The drafter's target_layers read [37, 38, 39], as required (read from the file header 2026-12-10).

## Gate P4: loop suite (REGISTERED 2026-12-10 tick 244, before any GGUF data on these items)

Question: does U312 loop more on llama.cpp than on the CUDA engine? Script `ops/gguf/parity_loops.py` (CPU selftest PASS),
run on the `plain` server of `parity.sh`; about 2 h (estimate: 64,587 engine tokens at ~9 tok/s).

- **Items:** the first 40 of `gamedev.humanevalpack_rust` and the first 20 of `rtl.verilogeval_v2`, in the suites' own
  order. Same request settings as the engine's stored `U312g.l2` rows: chat mode, greedy, 4,096 tokens.
- **Reference:** those stored rows. On these 60 the engine has 11 loops and 14 truncations.
- **Loop** = cut at 4,096 tokens and `l2_loops.repetitive()` fires (the S10 rule).
- **PASS** = at most 5 more loops than the engine AND at most 5 more truncations. FAIL = the card says llama.cpp loops
  more, with the numbers.
- **VOID** (no verdict) = more than 2 items missing or errored, or prompt token counts that differ from the engine's
  (allowed: one constant offset of at most 1 token on at least 90% of items), or any answer in thinking mode.
- **Limit:** 60 items catch only a large difference. A PASS doesn't show the rates are equal.
