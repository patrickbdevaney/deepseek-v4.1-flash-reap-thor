# S10 eval plan: L1b and L2

Registered 2026-11-27, before any L1b or L2 data. L1 is in `ops/s5/s10_l1.py`, running.

**Arms:**

- **U312:** the spine.
- **FA206 (F-A):** the contender.
  - It failed its own gate on 2026-11-25, because five English buckets were worse than A192.
  - It is still the better-calibrated build on multilingual text, and its decode speed is equal or better.
- **A192:** the reference.

## L2: free-running answers (pinned generation)

- **Item set.** Use exactly the `A192p.e2` item set. These are the 21 suites already scored for A192 with harness `e2`
  (`$V41_WORK/eval_results/A192p.e2/`), about 900 prompts, above the ladder's 600.
  - Every suite card pins `max_tokens`, `thinking_mode` and `reasoning_effort`, with T 0, top_p 1 and seed 0.
  - So U312 and FA206 pair item by item with the existing A192 results.
  - `run.py compare` refuses a GenConfig mismatch.
  - **Amendment 2026-11-29 01:15 (implementation fix, before any L2 comparison; SPRINT_LOG):** the premise above was
    wrong. A192p.e2 overrode the cards (`--n <N>`, `--gen-override {"thinking_mode":"chat","max_tokens":4096}`, 2048/1024
    for toolcall_parse/toolfmt) at seqmax 65536, and holds 2,572 prompts, not ~900. Both arms now replay each suite's
    A192p.e2 argv exactly at seqmax 65536. The rule itself is unchanged.
- **Serving.**
  - Use `v41_server`, built from the **s5-build** branch, because main's engine lacks the D2 pool loader.
  - U312 runs with the full NVFP4 overlay.
  - The served identity is asserted at the start, on every response and at the end (`--expect-model`).
- **Cost.** About 13 h per arm, from the harness estimates. Order: U312 then FA206, after L1 frees the GPU.
- **Report** (not a gate; the spine was decided by the S5 H2H):
  - per suite and pooled pass rate;
  - paired McNemar against A192;
  - truncation rate (items that hit `max_tokens`) per arm.
  - A loop or non-termination shows up as truncation, and the GLM REAP-50 lesson says to watch that first.
- **Decision rule for the write-up.**
  - If FA206 beats U312 on L1 overall **and** is not worse on pooled L2 (paired McNemar p ≥ 0.05 or better), the write-up
    names FA206 the recommended build. The reason: equal or better decode and better prefill (556 vs 324 tok/s at 8k).
  - Otherwise U312 stays.

## L1b: tool-call decision tokens

- **Target.** ≥ 2,000 held-out tool-call turns, scored at decision tokens (`flags.npy` bit, S1_DATA.md §109). Metrics
  are kl32 and top-1 per arm, with paired d and row-cluster CIs.
- **Source.** The S1 tool sources (licences already cleared in S1): nemo tool, agent and search, and swe_rebench.
  Only documents absent from every S1 panel are used. They are built with `ops/s1/build_corpus.py` as a new panel with
  every row held out.
- **Cost cap, registered now.**
  - dsml50k density is 24 calls per 52.6k tokens, so 2,000 calls would need ~4.4M tokens. At ~4 h per 300k tokens
    that is ~58 h of teacher forward, which is too much.
  - So rows are packed from the densest sources, with short tool episodes.
  - The teacher run is capped at 24 h of GPU time. If the measured candidate density cannot reach 2,000 calls inside
    the cap, the achieved count (minimum 1,000) is logged **before** the teacher runs. L1b then reports at that size.
- **Order.** After L2.

## GPU order

L1, about 32 h (to about Sat 11-28 evening), then L2 U312, L2 FA206, the L1b teacher and L1b scoring. Each runs as one
exclusive job through gpuq. The write-up follows L1 + L2. L1b is appended when it lands.
