# Verifying a port of DeepSeek-V4.1-Flash U312

Researched 2026-12-15. Hardware and runtime support move fast; check the linked sources.

The repository already has most of what a port needs to prove itself: bit-exact CPU format oracles, kernel gates with
fixed tolerances, a per-layer golden gate against DeepSeek's own reference code, and A/B tools that compare greedy
token ids and teacher-forced logits. This file lists them in the order a port should pass them, with the thresholds
the project used on Thor.

Two reference points are available to someone who does not own a Thor:

- **The PyTorch reference** in [`cuda/ref/`](../cuda/ref/) (DeepSeek's MIT `model.py`, with the TileLang kernels
  replaced by plain torch in `kernel.py`). It is the ground truth for per-layer goldens. It runs one layer resident at a
  time. It was run on Thor's GPU; running it on CPU or ROCm/MPS torch is plausible but [untested].
- **The fork's CPU backend on the same GGUF.** In ggml the CPU backend is the reference every other backend is tested
  against (`test-backend-ops` compares against it). It supports every type U312 uses (NVFP4, IQ1_M, MXFP4, IQ2_XXS,
  IQ2_XS, Q3_K, BF16, F32), and it has none of the GPU `mul_mat_id` repeat bugs. Slow, but correct by construction.

The teacher's cached top-32 log-probs, which the project's KL numbers are scored against, are not published. Ports
therefore compare against a reference backend, not against the teacher.

## Tier 0: front end and formats (CPU only, any machine)

Build with `cuda/scripts/build_v41.sh cpu_gates` (needs `g++`, and `nvcc` only for the two `*_host.cu` files, which
are host code; on a non-NVIDIA machine compile them as C++ after stripping the `.cu` extension, [untested]).

| Gate | What it proves | Pass [measured on Thor] |
|---|---|---|
| `tests/gate_encoding_v41.cpp` | DSML chat encoder byte-exact with V4.1 `encoding/encoding.py` | 5 golden vectors + 400 fuzz cases |
| `tests/gate_tokenizer.cpp` | tokenizer matches HF `tokenizers` | 2,116 cases |
| `tests/gate_engram_hash.cpp` | Engram n-gram hash matches the reference | 18,096 ids |
| `tests/gate_engram_store.cpp` | row-store reader on tmpfs (no O_DIRECT); links `cudart` for `cudaHostRegister`, so off NVIDIA it needs a stub | pass |
| `tests/gate_kq_host.cu`, `gate_kt_host.cu` | K-quant / trellis decoders against ggml | 0 mismatches |
| `tests/gate_api.cpp`, `gate_stream.cpp` | OpenAI/Anthropic and SSE mapping | 31 + 11 cases |
| `tests/gate_spec_host.cpp` | speculative accept logic | pass |
| [`cuda/tools/d2/d2_ref.py`](../cuda/tools/d2/d2_ref.py) self-test (`python3 -I`) | D2 pack/unpack round trip; ggml-semantics dequant equals llama.cpp's `dequantize_row_{iq2_xxs,iq2_xs,iq1_m}` | 0 of 147,456 values different |
| [`ops/tests/`](../ops/tests/) `test_post.py`, `test_s07_format.py`, `test_kt.py`, `test_pool.py` | thor-v1 format, pools, quant decoders | pass |

For 1214: 1214's own `encoding/encoding.py` must be the oracle. The 1214 card's G-ENC gate (5/5 goldens, 2/2
parallel-tool-call round trips) is the precedent.

**Engram row files.** `python3 -I ops/s09_engram_rowfile.py verify --full` re-hashes the data region against the
header sha256. Then read bytes 148–187 of each header and confirm the teacher revision matches your weights
(1214 `1589ebaa…`, 1017 `1bae0e10…`). A 1017 file under 1214 weights loads without error and is silently wrong.

## Tier 1: kernels and backend ops

### llama.cpp routes

Run on the target backend, against CPU:

```bash
build/bin/test-backend-ops test -b <Vulkan0|ROCm0|SYCL0|MTL0|CUDA0> -o MUL_MAT_ID
build/bin/test-backend-ops test -b <backend> -o MUL_MAT
build/bin/test-backend-ops test -b <backend> -o GET_ROWS
build/bin/test-backend-ops test -b <backend>              # everything, before declaring done
```

The fork adds `test_mul_mat_id_pool` (`tests/test-backend-ops.cpp`): `mul_mat_id` where one expert repeats within a
token, which is what the per-pool graph produces (one-expert pools, `[1,3)` pools, `[4,64)` pools, with 6 experts
used). **This is the test that catches the bug that made the first U312 GGUF wrong on CUDA** (KL too high, a tool call
looping on `<`). On Thor after the fix: MUL_MAT_ID 1111/1111 CUDA == CPU [measured,
[GGUF card](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF)]. Types that matter: nvfp4,
iq1_m, mxfp4, iq2_xxs, iq2_xs, q3_k, bf16, f32 (plus whatever you re-quantize to).

A backend that reports an op as unsupported falls back to CPU silently at run time. Check the scheduler's graph splits
(`GGML_SCHED_DEBUG=2`) so you know what actually ran on the device.

### CUDA engine routes

| Gate | Proves | Pass rule (from the source) |
|---|---|---|
| [`tests/gate_d2.cu`](../cuda/tests/gate_d2.cu) `--golden DIR` | D2 smem table == Python byte for byte; `k_d2_dequant` == Python bit for bit on real V4.1 shapes; `k_d2m` GEMV vs fp64 within max(2e-3·rms, 2 bf16 ulp); M=1..8 outputs bitwise identical to M=1 | all four, 0 values out [measured: 0 of 11,796,480 per tensor] |
| `tests/gate_kq_fast.cu`, `gate_kqm_rt.cu` | Q2_K/Q3_K expert GEMV | same tolerance as `gate_d2` |
| `tests/gate_nvm.cu`, `gate_f8m.cu`, `bench_dense.cu` | NVFP4 and FP8 dense GEMV/GEMM | vs host reference |
| `tests/gate_is_mma.cu`, `gate_topk*.cu`, `gate_sa_split.cu`, `gate_sam_row.cu` | indexer scores, top-k, sparse attention | vs host reference |
| `tests/gate_v41_units.cu` (+ `v41_unit_ref.py`) | per-op units against the torch reference | pass |
| `tests/gate_gumbel.cu` | two-stage sampling head vs the full bf16 head | total variation no worse than Thor's: max 2.9e-8, mean 2.6e-9 over 8,091 rows [measured] |
| `tests/gate_vision.cu` | ViT + aligner | vs reference |
| `tests/gate_tc5.cu`, `gate_kqt.cu` | tcgen05 prefill GEMMs | **Thor/sm_100 only**; on other archs verify the fallback path (`V41_TC5=0`, `V41_KQT=0`) through T2–T4 instead |

Run every gate with `V41_CHECK_LAUNCH=1` while porting. Oversized dynamic shared memory requests fail at launch and
some of them are otherwise not checked.

## Tier 2: per-layer golden

1. Dump the reference: `python -I cuda/tests/golden/ref_dump.py --out <dir> --keepset <keepset.json> --thor <build>`
   (the U312 arm: router pruned to the keep-set, experts dequantized from the build). It writes per-layer bf16
   outputs for a short chat prompt, a ~1k-token document and, with `--long`, a ~20k-token document that exercises the
   two-level candidate-block path at layer 20.
2. Run `build/gate_v41_golden --ckpt <build> --ref <dir> --keepset <keepset.json> [--engram <rows dir>]`. With
   `--engram` the real row store and hashing are tested in place.

Thresholds ([`gate_v41_golden.cu`](../cuda/tests/gate_v41_golden.cu) header, 2026-10-24 revision):

| Check | Pass |
|---|---|
| per layer, isolated (layer fed the reference's previous output) | no non-finite row; mean row cosine ≥ 0.998 |
| end to end, chained | final-layer mean cosine ≥ 0.95 |
| teacher-forced next-token argmax agreement | ≥ 0.95 on every prompt with ≥ 100 saved rows |
| near-tie share of disagreements | ≥ 90% are near-ties (reference token ranks ≤ 3 and within 1.0 logit of the top) |

**Calibrate the near-tie rule against Thor, not against the number.** The shipped builds missed it on Thor (89.1% on
A192, 80.5% even on the unpruned source checkpoint) and shipped under dated owner amendments. For a port, the
meaningful test is: same golden dump, port vs Thor run, near-tie share no worse and confident disagreements (rank > 3
or > 1 logit) not more numerous. A real bug (wrong scale, swapped nibble, misplaced RoPE, wrong Engram row) drops
agreement far below 0.95 and shows up as confident disagreements.

For llama.cpp routes the per-layer golden is not wired up. Use T3 instead, and, if a layer is suspect,
`ops/gguf/logits_dump.cpp` / `kl_diag.py` in [`ops/gguf/`](../ops/gguf/) as starting points.

## Tier 3: logit agreement over many tokens

Pick at least 50k tokens of held-out text of mixed kinds (prose, code, a tool-call transcript, non-English text).
[`ops/bench/heldout_prompts.jsonl`](../ops/bench/heldout_prompts.jsonl) is a start.

**llama.cpp routes, reference = CPU backend of the same GGUF** (upstream tool, [documented](https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity)):

```bash
# reference: CPU only (-ngl 0, and no GPU backend loaded)
LLAMA_ENGRAM_ROWFILE_DIR=$ROWS llama-perplexity -m $GGUF -f heldout.txt -c 8192 -ngl 0 --kl-divergence-base ref.kld
# port
LLAMA_ENGRAM_ROWFILE_DIR=$ROWS llama-perplexity -m $GGUF -f heldout.txt -c 8192 -ngl 999 --kl-divergence-base ref.kld --kl-divergence
```

The base file holds full-vocabulary logits (129,280 per token), about 0.5 MB per token: budget ~25 GB per 50k tokens.

**Engine routes, reference = the Thor engine** (if you have one) or your own slow-but-correct path:
[`ops/bench/score_arms.sh`](../ops/bench/score_arms.sh) runs `v41_decode --score <forced ids> --score-out arm.f32`
per arm, and [`score_cmp.py`](../ops/bench/score_cmp.py) prints KL(ref || arm), top-1 agreement and forced-token NLL.

Pass rule, following the precedent `gguf_validate` gate (GGUF vs engine, 12 rows, 86,547 tokens): **port minus
reference KL ≤ +0.03** with a row-cluster bootstrap 95% CI (bootstrap over documents, not tokens), and top-1
agreement within 0.01. The measured precedent: GGUF 0.7648 vs engine 0.7824 KL to the teacher, d −0.0176
[−0.0337, −0.0050]; top-1 0.7339 vs 0.7327 [measured, GGUF card]. Against a same-weights reference, KL between
backends should be small, far below the 0.47–0.78 nats that separate U312 from the unpruned teacher [estimate]; a
port-vs-reference KL that is a sizeable fraction of that gap is a bug, not rounding.

**Re-quantized routes** (Route B to another format) change arithmetic on purpose. Report the paired KL and top-1 of
the new weights against the same reference, and state the change in bytes per token. There is no pass number: it is
a trade-off the user decides with the numbers.

## Tier 4: exactness and determinism

| Check | Tool | Pass |
|---|---|---|
| optimization that should not change arithmetic | [`ops/bench/ab_ids.py`](../ops/bench/ab_ids.py) `REF.json NEW.json` (from `v41_decode --json`) | `ids IDENTICAL` |
| run-to-run | `v41_decode --repeat N` | identical ids |
| graph vs no graph | `v41_server ... --no-graph` vs default | identical ids |
| decode vs prefill | `v41_decode --consistency` | pass |
| speculative vs plain (engine) | `SPEC=3` vs `SPEC=0`, greedy | md5-identical output; keep `V41_SFX_K ≤ 7` |
| prefill chunk size | 64 vs 1024-row chunks | identical ids |

llama.cpp's speculative decoding is **not** byte-identical to plain decoding (7 of 12 prompts identical on Thor
[measured]); that is expected there and not a port failure.

Pin `SEQMAX` / `-c` across compared arms. Changing the context arena alone has changed greedy output.

## Tier 5: serving smoke

- 20 fixed prompts: plain chat, code, a tool call, parallel tool calls (1214), two with literal special-token
  spellings in user text (1214). All parse, correct stop (`finish_reason=stop`), no `<｜User｜>` / `<｜Assistant｜>` in
  output, no greedy loop. Precedent: 1214 G-SMOKE, 20/20, 0 loops, up to 3 tool calls in one turn [measured].
- `python3 cuda/tests/anthropic_api_test.py --url http://127.0.0.1:8000` for the engine's Anthropic endpoint.
- Images, if the route has vision: the 12-question generated-image check and the fork's `tools/mtmd/test-1.jpeg`
  ("MEN WALK ON MOON") [measured on Thor, GGUF card].
- Confirm the served identity: `/props` `model_path` (llama-server) or `/health` (engine) names the file you think
  you are testing. An orphaned server from an earlier run has fooled an A/B in this project before.

## Tier 6: speed and memory (report, do not overclaim)

- Measure bandwidth first: `cuda/tools/bw_sweep.cu` (CUDA), or a STREAM-style copy on other platforms. Report
  efficiency as bytes per token × tok/s over measured bandwidth. U312 reads about 6.5 GB per token on the engine
  (dense NVFP4 3.67 GB, routed experts 1.88 GB, NVFP4 head 0.37 GB, FP8 remainder 0.32 GB, glue 0.2 GB)
  [measured, [`docs/levers/PROF_U312.md`](../docs/levers/PROF_U312.md)].
- Report plain decode at 8K, prefill at 8K, lowest free memory while serving, and Engram p50/p95 per token.
- On unified-memory machines report free memory at the largest context you claim. Thor's floor was 3 GiB free.

## Traps that have already cost this project time

1. **Repeated experts in `mul_mat_id`** (per-pool graphs). Fixed on CUDA only. Covered by `test_mul_mat_id_pool`.
2. **A stale fork commit.** U312 needs `9d19db67f` or later. Earlier builds load and produce wrong text.
3. **Silent backend fallback** for unsupported types (Metal NVFP4 in this fork): correct but slow, and it hides
   that the device path was never tested.
4. **Wrong-checkpoint Engram files**: loads, runs, wrong.
5. **Shared-memory opt-in failures** that are not checked (`V41_CHECK_LAUNCH=1`).
6. **`-arch=sm_121a` silently building plain `sm_121`.** Use `-gencode arch=compute_121a,code=sm_121a` and check with
   `cuobjdump --list-elf` ([FlashInfer #3628](https://github.com/flashinfer-ai/flashinfer/issues/3628)).
7. **Synchronous device-to-device copies under `--default-stream per-thread`** raced with kernels on another stream
   and flipped argmaxes on Thor. Keep copies on the stream that consumes them.
8. **Router near-ties** flip experts across backends. Compare expert sets with the logit margin, not raw ids.
9. **Verify width > 8 rows** leaves the M-exact kernels; speculative output stops matching plain decoding.
10. **Co-running processes on unified memory**: two model loaders hard-rebooted Thor. Same caution on Spark, Strix,
    Mac (where it shows up as swap storms instead).
