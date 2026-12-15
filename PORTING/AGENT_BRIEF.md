# Agent brief: port DeepSeek-V4.1-Flash U312 to new hardware

Paste this whole file into your coding agent (Claude Code, Codex, or similar), together with the platform file for
your hardware from [`platforms/`](platforms/). Researched 2026-12-15; nothing here has been run off Jetson AGX Thor.

---

## Goal

Run DeepSeek-V4.1-Flash U312 (312 of 384 routed experts, about 1.77 bpw, NVFP4 dense path, Engram tables read from
NVMe) on `<TARGET HARDWARE>` and **prove** that the output matches a reference within the tolerances in
[VERIFY.md](VERIFY.md). Speed comes second. A fast port that has not passed the verification tiers is not done.

Pick one route, in this order of preference, and say which one you chose and why:

1. **Route A, stock runtime.** If an upstream runtime already serves this model on the target (see the platform file),
   set it up and measure it. This is also the baseline for any later port.
2. **Route B, convert weights.** Produce a format the target's runtime already supports.
3. **Route C, port code.** Change the llama.cpp fork's backend code, or port the CUDA engine `cuda/`.

## Ground rules

1. **Never quantize from a quantized tensor when the original exists.** The base checkpoint
   (`deepseek-ai/DeepSeek-V4.1-Flash-1214` or `-1017`) has MXFP4 routed experts and FP8 (E4M3 + E8M0 32x32 block
   scales) dense weights. The `thor-v1` download (`…-U312-Thor`) contains those original FP8/BF16 dense tensors in
   `layer-NN.safetensors`. Re-quantize the dense path from them, not from the NVFP4 overlay. Two exceptions:
   - IQ1_M, MXFP4 and Q3_K expert slots convert to ggml blocks **bit-exactly**
     ([`ops/gguf/thor2gguf.py`](../ops/gguf/thor2gguf.py) does it). That is a re-layout, not a re-quantization.
   - Going from NVFP4 to a strictly finer grid (BF16, Q8_0) is acceptable if the target has no NVFP4 path; say so.
2. **Do not mix checkpoints.** 1214 weights need 1214 Engram row files, 1214's `encoding/encoding.py` and chat
   template. The row-file header stores the source revision at byte offset 148 (40 ASCII bytes). Neither reader
   checks it. Check it yourself.
3. **Engram is never pruned or quantized** in our builds. Rows must decode as
   `bf16(float(fp8_e4m3) * 2^(e8m0 - 127))`, round to nearest even ([`llamacpp/ENGRAM_ROWFILE.md`](../llamacpp/ENGRAM_ROWFILE.md)).
4. **Do not change arithmetic and speed at the same time.** Land a correct, slow path first, gate it, then optimize
   with an ids-identical A/B against your own correct path.
5. **Keep an untouched control.** Every A/B runs the unchanged binary in the same session, same `SEQMAX`/`-c`, same
   prompt ids. Changing the context arena size alone has re-routed greedy output on this model family.
6. **No reward hacks.** Do not call a library GEMM in place of the kernel under test, skip kernels, cache outputs,
   or time without syncs. Check the kernel you wrote is the one that ran (profiler or a deliberate break).
7. **One model process at a time on unified-memory machines** (Spark, Strix Halo, Mac). On Thor, two model-loading
   processes side by side have hard-rebooted the board. Do not run tests beside a running server.
8. **Report honestly.** Every number you report gets a label: measured on the target, or estimated. If a gate fails,
   report the failure; do not loosen a threshold after seeing the result without saying so, dated, with the reason.
9. Do not publish converted weights or a fork without stating which checkpoint, which keep-set fingerprint
   (1214 `96ec2d14…`, 1017 `3c866f2d…`) and which verification tiers passed.

## Inputs

| Input | Where | Notes |
|---|---|---|
| U312 `thor-v1` build | HF `patrickbdevaney/DeepSeek-V4.1-Flash-1214-U312-Thor` (or `-1017-`) | 108.3 GiB + 3.42 GiB per overlay. `thor.json` is the manifest. No `config.json` |
| U312 GGUF | HF `patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF` (1214 GGUF announced) | 6 shards, 104.8 GB; `mmproj-…-bf16.gguf` 0.97 GB; `dspark-…-Q8_0.gguf` 7.98 GB optional |
| llama.cpp fork | `github.com/patrickbdevaney/llama.cpp`, branch `deepseek-v4.1-reap-thor`, at `9d19db67f` or later | Earlier commits give wrong U312 output on CUDA |
| Base checkpoint shards 47 and 48 | HF `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `1589ebaad349c28fa53ee02584ff0b48c1728522` (1017: `1bae0e1088993b9b82de08f59de5be5a34e42170`) | Source of the Engram row files |
| Row-file builder | [`ops/s09_engram_rowfile.py`](../ops/s09_engram_rowfile.py) `build` then `verify --full` | Set `V41_SRC` to the checkpoint dir and `V41_REV` to its revision |
| Format specs | [`ops/lib/thor_format.md`](../ops/lib/thor_format.md), [`cuda/FORMAT_PROPOSAL.md`](../cuda/FORMAT_PROPOSAL.md), [`docs/D2_KERNEL.md`](../docs/D2_KERNEL.md), [`llamacpp/ENGRAM_ROWFILE.md`](../llamacpp/ENGRAM_ROWFILE.md) | |
| CPU format oracles | [`ops/lib/ggml_quants.py`](../ops/lib/ggml_quants.py), [`cuda/tools/d2/d2_ref.py`](../cuda/tools/d2/d2_ref.py) (+ `ggml_deq.c`), [`ops/lib/thor_format.py`](../ops/lib/thor_format.py) | Bit-exact decoders; run with `python3 -I` |
| thor-v1 to GGUF writer | [`ops/gguf/thor2gguf.py`](../ops/gguf/thor2gguf.py) | Exact for IQ1_M/MXFP4/Q3_K/NVFP4; IQ2 slots are re-quantized (D2 grid magnitudes differ from ggml's) |
| PyTorch reference | [`cuda/ref/`](../cuda/ref/) (DeepSeek's `model.py` with TileLang kernels swapped for torch), [`cuda/tests/golden/ref_dump.py`](../cuda/tests/golden/ref_dump.py) | Per-layer golden dumps |
| Gates | [`cuda/tests/gate_*.cu`](../cuda/tests/), `cuda/tests/gate_*.cpp` (CPU), fork `tests/test-backend-ops.cpp` (`test_mul_mat_id_pool`) | See VERIFY.md |
| A/B and scoring tools | [`ops/bench/ab_ids.py`](../ops/bench/ab_ids.py), [`score_arms.sh`](../ops/bench/score_arms.sh), [`score_cmp.py`](../ops/bench/score_cmp.py), [`ops/s10_eval.py`](../ops/s10_eval.py), [`llamacpp/tools/v41-teacher-kld.cpp`](../llamacpp/tools/v41-teacher-kld.cpp); upstream `llama-perplexity --kl-divergence-base` | The scripts hard-code Thor paths and the A192 build; adapt them. The cached teacher top-32 is not published, so T3 uses a reference backend (VERIFY.md) |
| Bandwidth probes | [`cuda/tools/bw_sweep.cu`](../cuda/tools/bw_sweep.cu) and siblings | Re-measure your roofline before claiming an efficiency |

## Facts you will otherwise get wrong

- **Upstream llama.cpp's `deepseek41`** (PR #31086, b11870+) and **our fork's `deepseek41`** (PR #28696 base) are
  different implementations under the same arch name. Our U312 GGUF has `blk.L.ffn_{gate,up,down}_exps.pool{p}.weight`
  tensors with `deepseek41.expert_pool_bounds.L` KVs, NVFP4 dense with `<name>.scale` F32[1], and no `engram_embd`.
  Upstream loads none of that.
- **Expert repeats.** The fork splits each layer's experts into pools of one ggml type each and runs one
  `mul_mat_id` per pool. A pool can then see the same local expert several times within a token. CUDA needed two fixes
  for that (`c4a50729d`, `9d19db67f`). Metal has a fix that has never run. **Vulkan, SYCL and HIP have none.** HIP
  compiles the CUDA sources, so it probably inherits the fix, but nobody has checked.
- **Metal in this fork refuses `GGML_TYPE_NVFP4`** for `mul_mat` and `get_rows`
  (`ggml/src/ggml-metal/ggml-metal-device.m:1505,1916`), so the dense path falls back to CPU. Upstream added Metal
  NVFP4 later (#32825, Nov 2026); the fork predates it.
- **The fork's Engram row store will not compile on macOS or Windows as written.** It uses `O_DIRECT` unguarded
  (`src/models/deepseek41-engram-rowstore.h:50`), plus `fcntl.h`/`unistd.h`/`pread`. On macOS guard with
  `#ifdef O_DIRECT` and use `fcntl(fd, F_NOCACHE, 1)` instead. (Read from source; not compiled.)
- **The CUDA engine targets `sm_110a` only.** `cuda/scripts/build_v41.sh` hard-codes
  `-gencode arch=compute_110a,code=sm_110a`. `v41_tc5.cu` and `v41_kqt.cu` use tcgen05/UMMA/TMEM and CUTLASS SM100
  collectives and do not compile for sm_120/121/90. `V41_TC5=0` and `V41_KQT=0` only switch them off at run time.
- **Shared-memory opt-ins can fail silently.** `k_nvt` asks for 200 KB (`v41_dense.cu:346`), dense tiles up to
  160 KB. On sm_120/121 the limit is about 99 KB. The attribute call result is not checked. Run with
  `V41_CHECK_LAUNCH=1` (peeks the launch error after each dense launch) while porting.
- **Router:** sqrt-softplus scores; the bias selects experts but does not weight them; weights are renormalized and
  multiplied by 1.5. Pruned experts have `slot_of = -1`. Getting the bias/weight split wrong agrees on few experts and
  still produces fluent text.
- **Hyper-connections (hc_mult 4, Sinkhorn)** must stay F32. Quantizing `*.hc_*` corrupts output.
- **Speculative verify width:** exactness against plain decoding holds only up to 8 verify rows. Keep
  `V41_SFX_K <= 7`.
- **End of turn:** `eos = eot = 1` (`<｜end▁of▁sentence｜>`). A GGUF with only one of them set makes the model talk
  to itself.

## Verification contract (summary; the full version is VERIFY.md)

You are done when all of these hold on the target, and you report each with its numbers:

| Tier | Test | Pass |
|---|---|---|
| T0 | CPU format and front-end gates (`gate_encoding_v41`, `gate_tokenizer`, `gate_engram_hash`, `gate_engram_store`, `gate_kq_host`, `d2_ref.py` self-test) | all pass |
| T1 | Kernel/backend unit gates: `test-backend-ops -o MUL_MAT_ID` incl. `test_mul_mat_id_pool`, `MUL_MAT`, `GET_ROWS` for nvfp4, iq1_m, mxfp4, iq2_xxs, iq2_xs, q3_k, bf16, f32 against CPU; or `gate_d2` (bit-exact decode, GEMV within max(2e-3·rms, 2 bf16 ulp), M=1..8 bitwise) for engine ports | 0 failures |
| T2 | Per-layer golden (`gate_v41_golden`): isolated mean row cos ≥ 0.998 per layer; chained final mean cos ≥ 0.95; teacher-forced argmax agreement ≥ 0.95 | pass, and the near-tie share no worse than the Thor run |
| T3 | Logit agreement over ≥ 50k tokens against a reference backend (Thor engine, or the fork's CPU backend on the same GGUF): KL and top-1 | port minus reference kl32 ≤ +0.03 with a row-cluster 95% CI (the precedent `gguf_validate` gate) |
| T4 | Determinism: same greedy ids on repeat; graph vs no-graph; spec vs plain (engine) | identical |
| T5 | Serving smoke: 20 fixed prompts incl. a tool call and parallel tool calls, no greedy loop, correct stop; images if enabled | all pass |
| T6 | Speed and memory, measured, with the bandwidth probe | reported, not gated, unless the user sets a floor |

Deliver: the diff, the build commands, a log of every tier with numbers, the target's measured bandwidth, and a short
list of what you could not verify.
