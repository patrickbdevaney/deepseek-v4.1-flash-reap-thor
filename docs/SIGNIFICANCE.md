# Why this work matters

**A 763B-parameter MoE served interactively on one 128 GB device, and a dense concurrency companion on a consumer
GPU.** Patrick Devaney, 2026-12-03.

Measured numbers come from the project's reports on a Jetson AGX Thor. Anything marked *(est.)* is an estimate and
anything marked *(plan)* is not built yet. The model choices will move with the months. The methods are the durable
part.

## 1. The proven case

**DeepSeek-V4.1-Flash-1017 U312** runs on one NVIDIA Jetson AGX Thor (128 GB unified memory):

| What | Measured |
|---|---|
| Model | ~763B-parameter MoE, 384 routed experts per layer, ~16.4B active per token, Engram n-gram memory, vision, built-in speculative layers |
| Experts kept | **312 of 384 per layer (81%)**, 90.9 GiB at 1.767 bits per weight. 77 super-experts kept bit-exact at source precision |
| Where things live | Experts and dense path in RAM (dense as a 3.42 GiB NVFP4 overlay); **203 GB of Engram tables on NVMe**, read per token at 1.2 ms p95 |
| Decode, one stream | **24.9 tok/s** (29.0 with speculation) at 8k context; **23.4 / 28.0 tok/s at 200k** |
| Prefill | 324 tok/s at 8k, 360 tok/s at 200k; a prefix cache reuses context across agent turns |
| Long context | The model's trained 4-bit compressed cache: 1M tokens of attention state = 1.66 GiB |
| Fidelity | Closer to the unpruned model than the earlier 192-expert build on every pre-registered measure (L1 kl32 0.490 vs 0.764; tool-call decision tokens 94.5% vs 92.0% top-1 agreement) |
| Published | Weights, per-item eval scores, and the full pipeline and server code, all public |

## 2. Why that is hard, and what it demonstrates

**A real envelope, not a stunt.**

- Many "giant model on a home computer" demos stream weights from SSD and decode at a few tokens per second, or
  slower.
- U312 is memory-resident and holds **23–29 tok/s from 8k to 200k context** with a real context cache and fast
  prefill. That is the regime an agent harness needs: a measured agentic-coding workload had a median context of
  ~192k tokens.

**Methods that transfer to the next model:**

1. **Place each part by its access pattern.**
   - Always-read dense weights go in the fastest format, because their bytes set decode speed.
   - Routed experts go in RAM at the lowest bits that hold quality.
   - Hash-addressed n-gram memory goes to NVMe, because it reads only a few rows per token.
   - *(plan)* Rarely used experts sit on NVMe with a RAM cache that never stalls decode.
2. **Light prune, low bits, at matched bytes.**
   - Quantization adds noise to every expert, while pruning silently deletes whole areas of knowledge.
   - Spending the same bytes on more experts at fewer bits measured better than fewer experts at more bits.
   - The design rule: a slightly fuzzier answer is acceptable; a missing subject is not.
3. **Protect what is special.** Super-experts with outsized activations stay at source precision.
4. **Kernels for the target chip.** Custom CUDA for sm_110a covers mixed-format expert pools, io_uring NVMe reads
   overlapped with compute, and speculation that is token-identical to plain decoding.
5. **Provenance.**
   - Every cut was pre-registered and measured.
   - Per-item scores are public.
   - Regressions are stated first: U312 loops more on long code generation, and a repair adapter is in progress.
   - A coverage check *(plan)* measures whether any subdomain was lost, using the unpruned model's own routing.

## 3. Who it helps

### Hobbyists and independent developers: GGUF + llama.cpp *(plan)*

- llama.cpp and GGUF are how most people run local models, so a portable U312 GGUF reaches the 128 GB unified-memory
  class: AMD Strix Halo machines, 128 GB Macs and DGX Spark.
- The expert formats are mostly native llama.cpp types, and our fork already carries the V4.1 support patches.
- Fitting weights plus the context cache into 128 GB needs per-platform tuning.
- It is built and measured on the Thor before release.
- This is where adoption comes from.

### Enterprises: one GPU instead of a node *(plan, bespoke)*

- The full model needs a multi-GPU server. A U312-class build is ~94 GiB resident, so on paper it fits **one** large
  data-center GPU (141–192 GB class) with room for many sessions' context *(est.)*.
- **Production serving means vLLM in a vLLM-supported format.**
  - That means low-bit MoE weights via compressed-tensors (W2/W3/W4A16 class), not our IQ1 pools.
  - The Engram tables move to host RAM or local NVMe.
- **It cannot be validated on the Thor.** vLLM's memory overhead and unified-memory double-copy issues rule it out, so
  it needs a rented or partner GPU.
- The format, the Engram placement and the environment are bespoke per deployment. That makes it portfolio or paid
  engagement work.
- The offer is a **verified fit**: a large MoE compressed to the customer's hardware, with a fidelity report against
  the unpruned base.

## 4. The companion: dense concurrency on RTX cards

The Thor spine is the opposite of a throughput machine, by design: one high-quality stream with long context. A
tandem fills the gap.

| | Thor spine (U312) | RTX 3090 worker (Qwen 3.8 27B-class, dense) |
|---|---|---|
| Role | Planning, hard reasoning, review, very long context | Many parallel, well-specified tasks: edits, tests, searches, refactors |
| Why this hardware | 128 GB holds a 763B MoE; bandwidth-bound single stream | 24 GB at 936 GB/s; a dense model shares every weight read across streams |
| Concurrency | **Single stream.** In an MoE each extra stream routes to its own experts, so batching shares only the dense reads. Speculation gains only 1.16× here | **Many streams up to saturation.** Batching is nearly free until compute or context memory runs out *(est.)* |
| Speed | 23–29 tok/s per stream (measured) | Tens of tok/s per stream; total throughput rising with batch size until saturation *(est., to be measured)* |
| Limits | Cold prefill of very long prompts (~9–10 min at 200k) | Context memory: ~7–8 GB after 4-bit weights bounds streams × context *(est.)* |

**How they work together:**

- The spine writes specs and judges results.
- The workers produce candidates in parallel, and automated tests filter them.
- The spine reviews only the survivors.
- Handoffs stay short: workers get scoped briefs, not whole transcripts, because re-prefilling long context is the
  costly step.
- A small router or decision model on an edge device can send easy work straight to the workers.

**What it shows:**

- A private, vendor-independent agent setup made of one 128 GB box and one consumer GPU.
- Frontier-scale judgment where it matters, and cheap parallel throughput everywhere else.
- Nothing leaves the building.

## 5. Honest scope

- U312 is the closest-to-base DeepSeek-V4.1-Flash build that fits one Thor. It does not match frontier closed models,
  and claims against the unpruned base and other open models wait for the standard eval protocol (~2–3 days).
- The coverage check, the cold tier, the GGUF and the enterprise vLLM path are planned. The tandem's RTX numbers are
  estimates until measured.
- Open models turn over every few months. The durable contributions are the placement-by-access-pattern recipe, the
  matched-bytes prune-vs-quant evidence, the measured serving envelope, and the provenance standard.

## Links

- Model: [huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor)
- Eval scores: [huggingface.co/datasets/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-eval-scores](https://huggingface.co/datasets/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-eval-scores)
- Code: [github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor)
