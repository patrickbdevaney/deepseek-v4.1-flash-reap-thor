# Porting DeepSeek-V4.1-Flash U312 off Jetson AGX Thor

Researched 2026-12-15. Hardware and runtime support move fast; check the linked sources.

**These recipes are researched, not tested.** Everything in this repository was built and measured on one Jetson AGX
Thor (sm_110a, 128 GB unified memory). None of the routes below has been run on any other machine. Each recipe says
what is measured on Thor, what upstream documents, what is arithmetic, and what nobody has tried. [VERIFY.md](VERIFY.md)
says how to prove a port is right.

## What this repository ships, and what of it is portable

| Piece | What it is | Portable? |
|---|---|---|
| **U312 weights, `thor-v1` layout** ([1214](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1214-U312-Thor) current, [1017](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor)) | 312 of 384 routed experts per layer, 1.767 bpw on average: mostly IQ1_M in our D2 layout, plus 77 MXFP4, a few IQ2_XXS/IQ2_XS/Q3_K slots. Dense path from a GPTQ NVFP4 overlay (3.42 GiB). Build 108.3 GiB on disk. | Format is architecture-neutral, but only `cuda/` reads it ([`ops/lib/thor_format.md`](../ops/lib/thor_format.md)). Includes the base model's **original FP8/BF16 dense tensors**, which matter for re-quantizing the dense path. |
| **U312 GGUF** ([1017](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF); 1214 GGUF announced, not on the Hub at the time of writing) | Same weights. 104.8 GB in 6 shards. Per-pool expert tensors, NVFP4 dense with an F32 per-tensor `.scale`, no Engram tensors | Needs our llama.cpp fork. **Upstream llama.cpp cannot load it.** |
| **llama.cpp fork**, branch [`deepseek-v4.1-reap-thor`](https://github.com/patrickbdevaney/llama.cpp/tree/deepseek-v4.1-reap-thor) | Upstream PR #28696 (closed unmerged) plus patches: per-pool experts, NVFP4 `.scale`, Engram O_DIRECT row store, `mul_mat_id` repeated-expert fix (CUDA `9d19db67f`, Metal `ce3082590` not run) | The most portable runtime we have. CPU and CUDA paths are the safe ones. |
| **CUDA engine** [`cuda/`](../cuda/) (`v41_server`) | Pure CUDA, `sm_110a` only. tcgen05/UMMA prefill, fp8 `mma.sync` decode, D2 expert GEMV, io_uring O_DIRECT Engram store, CUDA graphs | Ports mechanically to other NVIDIA Blackwell/Hopper parts with work. Not portable to AMD/Apple/Intel without a rewrite. |
| **Engram row files** (`engram_L1.v41rows`, `engram_L14.v41rows`, 2 x ~101 GB) | The base model's two n-gram tables, bit-exact, 264 B per row ([`llamacpp/ENGRAM_ROWFILE.md`](../llamacpp/ENGRAM_ROWFILE.md)) | Trivial to read anywhere. Built per checkpoint from base shards 47/48: **1214 and 1017 row files are not interchangeable.** |
| **Older builds** (1017 only): REAP192-Thor, REAP192-GGUF (85.6 GiB), REAP192-MXFP4 master (151.6 GiB) | 192 of 384 experts | Superseded by U312 on quality (kl32 1.026 vs 0.718 on the hard set [measured]). The MXFP4 master is the only one in a stock `DeepseekV41ForCausalLM` safetensors layout. |

## The honest alternative: upstream quants of the unpruned model

Upstream llama.cpp has supported the **unpruned** DeepSeek-V4.1 since release
[b11870](https://github.com/ggml-org/llama.cpp/releases/tag/b11870) (PR [#31086](https://github.com/ggml-org/llama.cpp/pull/31086)),
on CUDA and CPU, with Metal and Vulkan follow-ups merged. Engram stays memory-mapped from SSD. Community GGUFs exist for
both checkpoints ([Unsloth 1214](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF),
[ggml-org 1214](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF),
[ISTA-DASLab 1017 GSQ-RCO](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)). vLLM ≥ 0.31,
SGLang and TensorRT-LLM serve the FP8/NVFP4 checkpoints on datacentre GPUs. mlx-vlm serves it on Apple with Engram;
**mlx-lm silently drops Engram**.

U312 exists because nothing unpruned fits a 128 GB box with room to serve: the smallest unpruned GGUF (Unsloth
UD-IQ1_S) needs about 114 GiB resident plus ~103 GiB of Engram on SSD. So:

- **On a 128 GB box** (DGX Spark, Strix Halo, 128 GB Mac): U312 is the build that fits with headroom. Port our build.
- **On 192 GB or more** (Gorgon Halo 192 GB, 256/512 GB Mac Studio, an EPYC with 384 GB+, MI300X, 2x RTX PRO 6000,
  H200/B200): an upstream quant of the unpruned base model at 2 bpw or more fits and runs on stock software. **We have
  not measured U312 against those quants.** Pruning 384 to 312 experts is lossy (U312 GPTQ kl32 0.473 to the teacher
  on 69 held-out rows [measured]); whether a 2-bit unpruned quant is closer is an open question for this model. Try
  the upstream route first; port U312 only if you want its specific size, speed or our CUDA engine.

Every platform file gives both routes side by side.

## Platform matrix

Decode figures are single-stream. "Ours" = U312. The only measured numbers are Thor's.

| Platform | Our build fits? | Best route today | Agent effort | Decode band (basis) | File |
|---|---|---|---|---|---|
| Jetson AGX Thor (origin) | yes, ~108 GiB free needed | `cuda/` engine | none | **24.1–24.9 tok/s plain, 29–32 spec at 8K** [measured]; llama.cpp fork 9.0 [measured] | — |
| DGX Spark / GB10 128 GB | yes, tight | fork, `CUDA_ARCH=121`; then port `cuda/` | hours (fork); 1–2 weeks (engine) | fork 6–8; engine 17–21 [estimate] | [dgx-spark.md](platforms/dgx-spark.md) |
| RTX 5090 / RTX PRO 6000 | 2x PRO 6000 yes; 1x 96 GB no (~8 GiB short) | fork multi-GPU or `-ot` offload | hours | 5–12 (5090 + RAM) to 15–30 (2x PRO 6000) [estimate] | [nvidia-rtx-blackwell.md](platforms/nvidia-rtx-blackwell.md) |
| RTX 3090 / 4090 (1–4x) | only with CPU offload or 5–6 cards | fork with `-ot` expert offload | hours | 4–10 (2 cards) to 8–18 (4 cards) [estimate] | [nvidia-rtx-ampere-ada.md](platforms/nvidia-rtx-ampere-ada.md) |
| H100/H200, B200/B300 | yes on one H200/B200 | upstream vLLM/SGLang (unpruned, multi-GPU); ours via fork or `cuda/` retarget | days (sm_100a); 1–2 weeks (sm_90) | engine 60–150 one-stream on B200 [estimate] | [nvidia-datacenter.md](platforms/nvidia-datacenter.md) |
| Apple M-series Max/Ultra | 128 GB: marginal; 192 GB+: yes | 128 GB: ours, after fork fixes for Metal; 256 GB+: upstream llama.cpp / mlx-vlm unpruned | days (ours); hours (upstream) | 8–18 (128 GB Max), 15–30 (M5 Ultra) [estimate] | [apple-silicon.md](platforms/apple-silicon.md) |
| AMD Strix Halo 128 GB / Gorgon Halo 192 GB | 128: tight; 192: yes | fork CPU now; Vulkan after gating one fix; Gorgon: upstream UD-IQ1_M | days | 2–5 CPU, 4–9 Vulkan [estimate] | [amd-strix-halo.md](platforms/amd-strix-halo.md) |
| Radeon 7900 XTX / 9070 XT / R9700 | 4x R9700 yes; otherwise offload | fork HIP or Vulkan + `-ot` | days | 3–8 (1 card + RAM) to 6–14 (4 cards) [estimate] | [amd-radeon.md](platforms/amd-radeon.md) |
| MI300X / MI325X / MI355X | yes, one GPU | vLLM ROCm unpruned (multi-GPU); ours via fork HIP | days | 30–80 [estimate] | [amd-instinct.md](platforms/amd-instinct.md) |
| Intel Arc B580/B60/B70 | 4x B70 tight; otherwise offload | fork Vulkan, fixes likely needed | days–weeks | 2–6 (1 card + RAM) to 4–10 (4x B70) [estimate] | [intel-arc.md](platforms/intel-arc.md) |
| EPYC/Xeon/Threadripper + optional GPU | yes (RAM) | upstream unpruned with `-ot`; ours on CPU via fork | hours | 3–8 CPU only, 6–20 with one GPU [estimate] | [cpu-hybrid.md](platforms/cpu-hybrid.md) |

**Jetson Orin is omitted on purpose.** Orin tops out at 64 GB. U312 needs about 98 GiB resident, the smallest
pruned community build (ISTA-DASLab's 1017 coder cut, IQ2_XXS) is 67.2 GiB, and nothing smaller exists. Orin also has
no FP8 or FP4 hardware and stays on an older CUDA toolkit.

## How to use these recipes

1. Open the file for your hardware. Read **Verdict** and **Memory and speed arithmetic** first.
2. If a stock-runtime route (Route A) exists, run it before touching code. It is also your reference point.
3. For anything that changes code or weights, hand [AGENT_BRIEF.md](AGENT_BRIEF.md) to your coding agent together with
   the platform file. The brief fixes the ground rules and the acceptance tests.
4. Accept a port only on the evidence in [VERIFY.md](VERIFY.md). A port that "runs and gives plausible text" is not
   verified. This model has many ways to be quietly wrong (expert-routing near-ties, a wrong Engram file, a dropped
   per-tensor scale, a backend that mishandles repeated experts) and still produce fluent output.

## Which checkpoint: 1214 or 1017

Both use the same architecture, tokenizer vocabulary and U312 recipe.

- **1214 (current, released 2026-12-14/15).** `DeepSeek-V4.1-Flash-1214-U312-Thor` passed its gates on Thor: 8K
  plain decode 24.08 tok/s, 200K 22.42 tok/s, speculative 32.08 tok/s at 8K, prefill 311 tok/s [measured]. Its G-KL
  gate passed only under a dated owner amendment (kl32 0.7511, top-1 0.7278 on 15 tool-call-heavy rows; registered
  limits were 0.60 and 0.75). It has not yet been compared with 1017 on task suites. 1214 tokenizes special-token
  spellings only inside the encoder's own spans; the v1.1 CUDA server does so everywhere (a small, documented
  mismatch). The 1214 GGUF is announced but was not on the Hub when this was written.
- **1017 (fully evaluated).** U312-Thor and U312-GGUF, with task-suite results on the cards. The GGUF is the only U312
  GGUF available today, so most llama.cpp-based routes below start from it.
- **Engram row files are per checkpoint.** Build them from the matching base checkpoint's shards 47/48 (1214 at
  revision `1589ebaa…`, 1017 at `1bae0e10…`). The header stores the teacher revision at byte 148; check it, because
  the readers do not.

## Confidence legend

- **[measured]**: measured on Thor in this project; the source doc or model card is linked.
- **[documented]**: upstream docs, release notes, PRs or vendor specs say so; linked.
- **[estimate]**: arithmetic from specs, shown.
- **[untested]**: a plausible route nobody has run for this model. The verification contract decides.

## NVMe, in one paragraph (every platform)

Each token reads 48 Engram rows (24 per Engram layer, 264 B each) at hashed, effectively random offsets. On Thor that
is 1.13–1.30 ms p50 per token with 16 reader threads and O_DIRECT [measured, `llamacpp/ENGRAM_ROWFILE.md`]. What you
need is a **local NVMe drive with about 203 GB free for the two row files** (plus about the same again while building
them from the downloaded shards, unless you delete each shard after its file verifies), good 4 KiB random-read
latency at queue depth 16, and a filesystem that accepts O_DIRECT (ext4, xfs). USB and network storage are refused by
the start scripts. A competing sequential read stream hurts: Engram p95 went from 1.2 ms to 4.6 ms with a 1.5 GB/s
background read [measured, README §cold tier]. On machines with 256 GB+ of RAM the rows can simply live in the page
cache. Per-platform notes are in each file.

## Files

| File | |
|---|---|
| [AGENT_BRIEF.md](AGENT_BRIEF.md) | Paste-able brief for a coding agent: goal, ground rules, inputs, verification contract |
| [VERIFY.md](VERIFY.md) | The repository's own gates, thresholds and A/B tools, tiered, plus the traps |
| [platforms/](platforms/) | One file per hardware class |
