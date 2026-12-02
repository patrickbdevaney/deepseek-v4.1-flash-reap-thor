# Quality levers for the U312 spine

Written 2026-11-27, during S10.

This is the list of ways to win back accuracy, or fix looping and brittleness, if the S10 evaluations (L1, L1b, L2)
show a shortfall. Each lever gets its own pre-registered gate before any data, as usual. The L2 per-suite pass and
truncation results, and the L1/L1b per-topic kl, decide which lever comes first.

## Constraints every lever must respect

- **Memory.**
  - U312's routed experts are built to the byte cap: ~94 GiB of weights with the overlay.
  - Spare bytes are about 3 GiB, the cap used in S7. The owner's headless boot would free another 1.5–2 GiB.
  - Anything bigger must be paid for by demoting something else.
- **Speed.** The floor is 24 tok/s AR at 8k; production is 24.9.
  - Decode is bandwidth-bound at about 6.3 GB read per token [E]. Every dense, always-read weight is read once per
    token.
  - So **+1 GB of always-read bytes costs about 3.5–4 tok/s**. Routed experts cost only in proportion to how often
    they are picked.

## Correction (2026-11-27): the S7 slowdown is bandwidth, not a slow kernel

- **The claim I made.** I wrote (SPRINT_LOG 02:28, the README, and the reports) that FP8 attention's −19% decode was
  "a slower kernel, not bandwidth", because +1.32 GiB of weights is only ~1.4% of the model.
- **Why it was wrong.**
  - The comparison that matters is bytes **read per token**, not bytes stored.
  - Attention is read in full every token, so +1.32 GiB of stored weights is about +1.4 GB per token, roughly +22% on
    ~6.3 GB.
  - That predicts ~20.4 tok/s, and we measured 20.2.
- **Consequence.** A faster FP8 kernel **cannot** make FP8 attention free. The bytes are the cost. The levers below
  are rewritten accordingly.

## The levers, in expected value-for-cost order

### 1. GPTQ-rounded NVFP4 overlay (same bytes, same speed)

- **The opportunity.** The dense overlay (attention + shared experts) is plain round-to-nearest from FP8
  (`ops/s07_quant.py` "NVFP4 (RTN)"). Error-feedback rounding fits the same 4-bit format to calibration activations.
  - It is what made the expert requant work (`ops/lib/gptq.py`).
  - On LLM weights it usually recovers a large part of RTN's loss.
- **Why it is first.** The overlay costs U312 ~0.10–0.13 kl32 (S5 G3 diagnostics: attention-only overlay +0.10–0.13,
  shared-only +0.07–0.10, on two rows). FP8 attention recovered 0.049.
  - GPTQ-NVFP4 aims at that recovery at **zero bytes and zero speed cost**.
- **Needs.**
  - Per-linear input Hessians (XᵀX) for wq_a, wq_b, wkv, wo_a, wo_b, the indexer wq_b and the shared experts.
  - They come from a layer-sequential capture on held-in calibration rows: the S2-lite torch replay path.
  - The overlay is a separate directory, so the master is untouched and the arm is A/B-able with
    `DSV4_NVFP4_OVERLAY`.
- **Gate.** Kept only if it improves end-to-end engine kl32 (CI excludes 0) and speed is unchanged.

### 2. Upgrade the most sensitive experts (pays bytes, little speed)

- **The plan.** Rank kept experts by the damage their quantization does. Move the top slice from IQ1_M
  (1.75 bpw) to IQ2_XS/Q2_K (2.3–2.6 bpw).
  - The ranking uses per-expert imatrix-weighted error × routing mass, plus per-topic L1 losses for the experts each
    weak topic routes to.
- **Budget.** ~2.5 MB per upgraded expert, so 3 GiB buys ~1,200 upgrades (~10% of the 12,480 kept experts).
  Optionally, trade by demoting the least-used experts.
- **Speed.** Small. Only routed picks read the extra bytes: ~+0.3 GB per token at worst if every pick were upgraded,
  far less in practice [E].
- **Targets the failure most likely to cause looping and brittleness:** a few high-traffic experts carrying too much
  noise.

### 3. Recovery fine-tune: distil the original model's outputs into a small adapter

- **The plan.** Train a LoRA-style adapter, or retrain only the dense or norm parameters, to match the **teacher's
  output distribution** (top-32 logprobs, which we already cache) on calibration text.
  - The training text includes free-running samples, so the model learns to recover from its own drift.
  - This is the standard fix for looping after heavy compression.
- **Different from what failed.**
  - S6 (router-bias match) changed only routing frequencies: zero effect.
  - Per-expert output gains changed proxies, not the argmax.
  - Distillation optimises the end-to-end output directly.
- **Cost.** GPU time on Thor (one job at a time, alongside nothing else), or a short rental. Adapter bytes are small
  (tens of MB, always read).
- **Risk.** It overfits the calibration distribution. It is gated on held-out rows and L2 only.

### 4. Selective FP8 on the most sensitive dense tensors (pays bandwidth, so small)

- **The trade.** Full FP8 attention bought −0.049 kl32 for −4.7 tok/s.
- **The ranking.** Rank individual attention tensors and layers by kl gain per byte, from the S7 band screen plus a
  per-tensor screen, and take only the best few within a speed budget of about −0.5 tok/s (~+0.15 GB per token).
- **Also a candidate:** an FP6 or NVFP4-with-finer-scales middle format, if the kl gain per byte beats FP8.

### 5. Generation and harness guards (cheap mitigation, not a fix)

- Repetition detection, length caps with retry, and sampling settings tuned per task type in the agent harness.
- The GLM REAP-50 lesson: these hide looping but do not remove it. Use them as a backstop only.

### 6. Batched or speculative amortisation (speed that could fund precision)

- **Speculation.** It reads dense weights once per verified block, not per token.
- **The trade.** If speculative acceptance or batched decode raises effective tok/s enough, some of that headroom can
  be spent on higher-precision dense weights (lever 4) while staying above the floor in real use. The AR floor itself
  stays as registered.

## Long context: FP4 vs FP8 KV at 1M

- **The model was trained with an FP4 KV cache.**
  - The compressed KV is FP4 with E4M3 scales per 16 (QAT), and our engine reproduces exactly that
    (`CKV_FP4_GRP = 16`).
  - At 1M tokens the whole attention state is **1.66 GiB, measured** (`results/logs/s08_ctx1m_A192.log`).
- **An FP8 KV would cost about 2.0 GiB.** That is easily affordable, but it would depart from what the model was
  trained on. It is not expected to improve accuracy.
- **So 1M context needs no KV change.** What it needs:
  - decode-speed and quality measurements at 460k–1M;
  - a persistent per-session prefix cache, because prefilling 1M tokens takes ~45 min at 360 tok/s.
