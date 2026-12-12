# Lever 3 plan: loop-recovery distillation (DRAFT, not a gate)

Written 2026-12-03 15:00 by the headless supervisor (tick 116), while lever 1's A/B finished. **This is a design
draft. No gate is registered here.** The gate goes into SPRINT_LOG and `docs/levers/LEVER3_*.md` before any training
or eval data exists, after the Gate-0 feasibility checks below have been measured.

## Why it is must-ship

- L2 (docs/S10_L2.md): U312 truncates 270 of 882 code-gen items, 155 of them in repetitive-tail loops. A192 has
  100 truncations and 40 loops on the same items. Outside code-gen, U312 truncates *less* than A192 (132 vs 187).
- Owner, 2026-12-03 13:45: the quality levers and the looping fix are must-ship. A harness repetition guard
  (lever 5) is a backstop and never counts as the fix.

## Hard constraint: the engine has no adapter path

`~/v41-s5/cuda/src` has no LoRA or adapter code (grep, 12-03). An adapter would add a new always-read kernel path, new
bytes, and a speed risk. The first design therefore trains only **parameters the engine already serves**, so the
output is a drop-in file set with zero extra bytes and zero speed cost:

| Option | Trainable | Bytes / speed | Engine change |
|---|---|---|---|
| **A (first)** | RMSNorm gains (attn/ffn/q/kv norms, all layers) + final norm | 0 / 0 | none (new norm tensors) |
| B | A + the NVFP4 overlay's E4M3 block scales (QAT on scales, codes frozen) | 0 / 0 | none (new overlay dir, same format as lever 1) |
| C | B + overlay codes via STE (full QAT of the dense overlay) | 0 / 0 | none |
| D | LoRA on wo_b / shared w2 | +tens of MB always read (est.) | new kernel path; last resort |

A–C keep the served format, so their A/B reuses lever 1's machinery (`DSV4_NVFP4_OVERLAY` and norm tensors in the
overlay dir).

## Training signal

- **Off-policy:** teacher top-32 logprobs on held-in calibration rows. We already have the machinery
  (`s5_g3.py`, teacher replay).
- **On-policy (the part that targets loops):** U312 free-running completions on held-in **code-gen prompts that are
  disjoint from every L2 suite** (sources are to be chosen with a licence check; rows must be token-disjoint from the
  L2 items and the L1/L1b rows, asserted as in lever 1). The teacher scores those completions (top-32), and the loss is
  KL(teacher ‖ U312) on U312's own trajectories, so the model learns the teacher's exit from a repetition.
- Mix: at least 50% on-policy code tokens *(design choice, not yet fixed)*.

## Gate-0 feasibility checks (measure before registering)

1. **A differentiable U312 forward in torch on Thor.** The S2-lite / replay path holds the master experts, not the
   KU312 IQ1_M/IQ2 pools (lever 1 amendment: `replay.thor_experts` cannot load the KU312 D2 pools). Options:
   dequantize the KU312 experts per layer on the fly (CPU → GPU, frozen), layer-streamed with activation checkpointing.
   Measure peak memory against the 117 GiB envelope **with no engine resident** (one GPU job at a time).
   *Prep finding (tick 120, 12-03, code read only, no measurement):* the dequant path already exists on CPU:
   `~/v41-s5/ops/s5/quant.py::dequant_part(buf, qt, rows, cols, levels)` decodes every served qtype (K-quants, D2
   IQ2_XXS/IQ2_XS/IQ1_M at the build's recorded `d2.levels`, MXFP4_SRC), and `s5_build.py check_build` already uses it
   to dequantize sampled KU312 slots against the master. So check 1 = a layer-streamed torch forward that dequantizes
   each layer's slot pools via `dequant_part` (frozen, bf16, freed after the layer) + the GPTQ overlay dense weights;
   only norms/scales carry grad (options A-B). Peak memory still to be measured in a GPU gap.
   *CPU dequant cost, measured tick 129 (12-04 14:3x, ops/levers/l3_dequant_probe.py, CPU scope 6G, nice 19, beside
   the lever 2 engine; $W/lever3/dequant_probe.json):* `dequant_part` takes 1.85-2.29 s per IQ1_M expert, 3.4-5.6 s
   per IQ2_XS expert and 0.75-0.84 s per MXFP4 expert (all 3 projections, 1 thread, layers 0/20/39). Extrapolated
   (estimate): ~640 s per layer, ~7.1 h single-thread per 40-layer pass (~36 min even on 12 cores). A bf16 cache of
   all experts is 312 x 40 x 67.5 MiB ~ 822 GiB (does not fit anywhere). **So check 1 needs GPU-side dequant per
   step:** move `d2_unpack` + `quant_torch.dequant_codes_t` (already torch, device=cuda) onto the GPU and keep only
   the packed pools (~91 GiB) as the frozen source, or restrict training to a layer subset. Next: write the torch
   D2 unpack and check it bit-exact against `dequant_part` on CPU, then measure in a GPU gap.
   *Torch D2 unpack, tick 130 (12-04 15:3x, CPU only, measured):* ops/levers/l3_d2_torch.py ports `d2_ref.d2_unpack`
   to torch int64 bit ops (`d2_unpack_t`) plus a float32 dequant (`dequant_t`, quant_torch semantics). `selftest`
   PASS on 36 D2 parts: KU312 L0/20/39 (IQ2_XS, IQ1_M; 21 parts) and the 2a build L38/39 (IQ2_XXS, IQ2_XS, IQ1_M;
   15 parts): every code array equals `d2_unpack` and every dequant equals `dequant_part` bit for bit
   ($W/lever3/d2_torch_selftest{,_2a}.json). Torch CPU wall (2 threads, beside the lever 2 engine): ~0.06-0.12 s per
   IQ1_M projection, ~0.15-0.6 s per IQ2 projection (vs ~2 s per IQ1_M expert in numpy). Not ported: Q2_K/Q3_K and
   MXFP4_SRC parts (few slots per layer; dequantize once on CPU and cache bf16). Next (GPU gap, no engine resident):
   time `d2_unpack_t`+`dequant_t` on cuda per layer and the layer-streamed forward peak memory.
   *Cuda timing, measured 12-04 21:34 (logged tick 149):* layertime on KU312 L0/20/39: ~5.0-5.5 s per layer for all
   D2 parts (unpack+dequant+bf16), peak extra cuda memory 144-281 MB, 12 sampled parts bit-exact. A 40-layer pass is
   ~210 s (estimate), so training must run layer-major and reuse each dequantized layer across a batch of rows.
   *Typed-pool loader, tick 149 (CPU selftest PASS):* ops/levers/l3_thor_d2.py `layer_experts(build, L, device)`
   -> {teacher id: w1/w3/w2}, covering D2, K-quant and MXFP4_SRC pools. Next: a replay arm that uses it, then peak
   memory of the layer-streamed forward in a GPU gap.
2. **Fidelity of the torch path to the engine.** It must reproduce engine kl32 on 2 rows within 0.01. Otherwise the
   gradients optimise a different model.
   *RESULT, checks 1+2 (v41-l3-fid, 12-06 04:51-06:24, gpuq rc=0 5,582 s, measured; $W/lever3/fidelity.json; gate
   registered SPRINT_LOG tick 150 before the run):* **check 1 PASS**: torch peak alloc 32.4 GiB, peak reserved 33.0 GiB
   (<= 100 GiB), min MemAvailable at unit end 80.5 GiB, 42 units (embed + 40 layers + head). (Tick 151's "35.4 GiB" was
   the same peak in decimal GB, mislabelled.) **check 2 PASS**: cov_d row 0 kl32 torch 0.4141 vs engine 0.4174
   (d -0.0033), row 1 0.3706 vs 0.3717 (d -0.0012), both |d| <= 0.01; per-token corr 0.983 / 0.976, mean |per-token
   d| 0.069 / 0.066. Per layer ~131-151 s wall, of which forward ~9 s and cuda D2 dequant ~5 s (measured separately);
   the rest (~120-135 s, not yet split, estimate) is per-layer subprocess start + source reads. Finding (tick 152,
   measured `find -type l`): 45 of 48 teacher shards (~279 GiB) are symlinks to the Seagate (5-16 MB/s reads by
   12-03), so the source read is probably the dominant term; check 3 must measure it and test an NVMe cache of only
   the tensors the replay actually reads from the teacher (estimate: non-expert weights, a few GiB).
3. **Step time × token budget.** It must fit in ≤ 24 h of GPU time for the first arm *(budget proposal)*.
   *Tick 152 (measured, headers only):* the replay source holds 6.72 GiB of routed experts and 0.16 GiB of other
   tensors per layer (6.70 GiB for all 40 layers), 46/48 shards on the Seagate. The fid run read all of it, which matches
   the ~120-135 s/layer overhead (inferred). Estimate after skipping the source experts for thor_pools arms and caching
   the non-expert tensors on NVMe: ~37 s per layer per 16k-token step, ~25 min per step, ~0.9M tokens in 24 h (estimate,
   to be timed on one layer).
4. **NVMe.** 61 GiB free against the 60 floor. Teacher-scoring on-policy completions needs a stream, so first free
   project scratch (consumer-checked) or size the chunks under the floor.
5. **Teacher availability.** Confirm the base/teacher path used by lever 1's replay is still on disk.

## Draft gate (to be finalised and registered after Gate 0)

- **Primary (loops):** on the five L2 code-gen suites with excess loops (humanevalpack rust, kernelbench,
  qiskit_he_hard, verilogeval, rtllm), at the same pinned S10 L2 argv (replay the U312 header: chat mode, greedy,
  4,096 cap, same seqmax). The lever cuts the repetitive-tail loop count, paired McNemar p < 0.05, and the pooled pass
  rate on those suites is not lower (Δ CI lower bound > −0.02 *(threshold to be fixed at registration)*).
- **No knowledge loss (owner priority):** held-out L1 kl32 over all 69 rows: Δ upper CI < +0.01, and no S10 L1 bucket
  worse by more than its CI. The non-code L2 guard suites are not worse (McNemar).
- **Speed:** 8k AR within noise of the control (same bytes, so expected unchanged).
- **Scope (owner 12-03 13:59: no week-long campaigns):** the five code-gen suites plus the guard suites only, not the
  full L2.

## Order relative to the other levers

Lever 1 report → lever 2 (needs resident-byte + 200k FP8 KV measurement first, owner 13:45) → lever 3. The Gate-0
checks for lever 3 are engineering work, not GPU work. They can be prepared while lever 2's jobs run, then run in a
GPU gap.

## Gate text (REGISTERED 2026-12-07 tick 168, SPRINT_LOG; parameters fixed there)

**REGISTERED 2026-12-07 00:3x (tick 168), before any lever 3 data.** The open parameters ({LR}, {N_EVAL_ROWS}, prompt count, off-policy mix, step timing) are fixed in the SPRINT_LOG registration entry; where this text and that entry differ, the entry governs. Drafted 2026-12-06 (FP-3, CPU only). This text becomes binding only when it is copied into
SPRINT_LOG with the check-3 timings filled in, before any lever 3 training or on-policy data exists. Placeholders in
`{BRACES}` come from v41-l3-fid-skip (`$W/lever3/fidelity_skip.json`, `l3-fid` log).

**Pre-registration blockers (must be closed first, none are timing numbers):**
- B1. `ops/levers/l3_train.py U312Layers._install / _grab` are stubs (`NotImplementedError`). The replay state path
  goes through `.cpu().numpy()` (`s03.grab_state`), which cuts the gradient; the adapter must install and grab
  kv/ik as live tensors and flatten `(h, pre_mix)` plus per-row states for the generic two-pass engine
  (`two_pass_backward`, which takes one tensor x and tensor states).
- B2. Grad pass runs with `kernels="torch"` (tilelang has no backward): one-layer forward agreement torch vs tilelang
  on cov_d rows 0-1, |mean kl32 diff| <= 0.01 after a full pass, as check 2.
- B3. Norm tensor names (`layers.<L>.<module path>.weight`, `norm.weight`) checked against the KU312 build index and
  the GGUF tensor map.

**Arm.** One candidate: U312g + trained RMSNorm gains (option A: every `*RMSNorm` weight in every layer + the final
norm; all other weights frozen; experts from the KU312 thor_pools, dense from `$W/thor/overlay_nvfp4_gptq`). The
control is U312g; its L1 and L2 rows are already cached and are NOT re-run.

**Data.** On-policy U312g completions of held-in code-gen prompts (`ops/levers/l3_onpolicy.py`; sources limited to
licence-verified held-in corpus sources: nvidia/OpenCodeInstruct, nvidia/OpenCodeReasoning-2 python/cpp; KernelBook
UNVERIFIED and excluded; SakanaAI/AI-CUDA-Engineer-Archive excluded as KernelBench-L1-derived), asserted n-gram
disjoint from every L1/L1b row and every L2 item text; generated at the L2 setting (chat, greedy, 4,096 cap). At
least 50% on-policy code tokens; the rest off-policy held-in calibration rows with cached teacher top-32. Teacher
top-32 for the on-policy stream from ONE s03 layer-major pass (`V41_S1=<tag>`, see "Teacher scoring" below).

**Training (option A).** Loss = forward KL(teacher top-32 renormalised over its 32 ids || student full softmax at
those ids). Steps of 65,536 tokens, Adam on the gains only, lr {LR, default 1e-3}. Two-pass layer-major backward
(header of `l3_train.py`), checkpoint every k = 4 layers: 10 stored boundaries + 4 segment boundaries = 35.0 GiB of
activations (planned, `l3_train.py plan`; all 41 boundaries would be 102.5 GiB). Weight passes per step: 2.75.
Step time = 2.75 x 40 x {T_LAYER_FWD_64K} + head {T_HEAD_64K} = {T_STEP} (placeholder; from check 3:
{T_LAYER_FWD} s per layer per {CHECK3_TOKENS} tokens, {T_DEQUANT} s cuda dequant per layer, {T_SRC_READ} s
non-routed source read per layer). Budget: 300,000 training tokens = {N_STEPS} steps = {T_TRAIN} h.
- **Check 3 MEASURED (v41-l3-fid-skip, 2026-12-06 21:52-22:08, gpuq 987 s):** skip_routed forward of cov_d rows 0-1
  (15,939 tokens) is bit-identical to the base fid run (kl32 per row identical; check 2 PASS d -0.0033 / -0.0012),
  peak alloc 25.7 GiB (reserved 26.2), per-layer wall 23.35 s mean (min 20, max 34, 40 layers) = source read +
  cuda dequant + forward, vs ~131-140 s/layer without skip_routed. **Estimate (not measured), for sizing only:** with
  the tick-152 split (forward ~9 s / 16k tok, dequant ~5 s, rest ~9 s), one weight pass at 64k tokens ~ 4x9 + 5 + 9
  = ~50 s/layer, so a step ~ 2.75 x 40 x 50 s = ~1.5 h before backward-compute overhead; 300k tokens = ~4.6 steps =
  ~7 h (+ backward, est. up to ~2x the forward compute: ~10-12 h), inside the 24 h cap. Real numbers come from a
  timed first step; the budget-cut rule above applies before training starts.
- **Early stop (registered rule):** held-in KL on {N_EVAL_ROWS} fixed held-in eval rows (disjoint from training
  rows) after every step; stop when it fails to improve by more than 0 for 2 consecutive evaluations (patience 2),
  or at 300k tokens, or at the 24 h GPU cap, whichever first. The gains of the BEST evaluation are the candidate.
- **Cap:** 24 h of GPU time for training. If {T_STEP} x {N_STEPS} > 24 h, the budget is cut to what fits, decided
  before training starts.

**Gate (candidate vs cached U312g control; all must hold).**
1. **Loops (primary).** The five L2 code-gen suites (gamedev.humanevalpack_rust, mlsys.kernelbench_l1,
   quantum.qiskit_he_hard, rtl.verilogeval_v2, rtl.rtllm) at batch 1, replaying the U312g S10 L2 header argv per
   suite: `ops/eval/run.py run <suite> --n <header n> --gen-override '{"thinking_mode": "chat", "max_tokens": 4096}'`
   (resolved gen: temperature 0.0, top_p 1.0, seed 0, reasoning_effort high, max_tokens 4096), server `--seqmax
   65536`, pairing keys (suite, harness_version, item_ids_sha256, gen, seqmax) equal to the U312g.l2 files. n per
   suite: humanevalpack_rust 150, kernelbench_l1 100 (heavy-verifier rescore), qiskit_he_hard 138, verilogeval_v2 156,
   rtllm 50. Loop = truncated row whose last 3,000 chars repeat one non-empty line >= 5 times (S10 L2 definition).
   Pass: pooled loop count lower, paired exact McNemar p < 0.05, AND pooled pass rate not lower (paired difference CI
   lower bound > -0.02).
2. **No knowledge loss.** Held-out L1 over all 69 rows: metric **kl32 as `replay.unit_head` defines it (teacher
   top-32 NOT renormalised; not the training loss)**; delta upper CI < +0.01, and no S10 L1 bucket worse by more than
   its CI. The non-code L2 guard suites (guard.*) not worse (exact McNemar, p >= 0.05 or better).
3. **Speed.** 8k AR tok/s within run-to-run noise of U312g (same bytes).

**Order.** Gate verdict starts the eval and the GGUF norm swap (FP-7, FP-9), not the HF upload. If the gate fails,
the release proceeds with U312+GPTQ.

## Teacher scoring of the on-policy stream (FP-5, reuse of s03, no new teacher script)

`ops/levers/l3_onpolicy.py pack --tag <tag>` writes the on-policy stream as an S1 corpus at
`$W/s1/corpus_<tag>/`: `tokens.npy` (uint32, prompt ids + generated ids per row), `types.npy` (int8, all -1: no
images), `valid.npy` (uint8, 1), `flags.npy` (uint8, 0), `rows.jsonl` (row, bucket "code", bucket_id 0, offset,
length, heldout false, n_valid, images [], docs [{source, id, tokens, prompt_tokens}]) and `manifest.json`
(buckets ["code"], rows, tokens_total, tokens_valid, max_row_len, tokens_sha256, panel "lever3_onpolicy", builder).
Rows are whole sequences, never split across rows. Then one gpuq job runs the existing teacher pass with
`V41_S1=<tag>`: `ops/s03_saliency.py` units (embed, 40 layers, head) -> `$W/s1/s03_<tag>/teacher/top32_logprob.npy`,
`top32_ids.npy` (the same format s5_g3 and replay.unit_head read). One pass over the whole stream; fallback: `pack
--chunk-tokens N` writes `<tag>_c0, <tag>_c1, ...` corpora of at most N tokens each when the one-pass activation
peak does not fit 100 GiB (time one layer at full size first).

## B3 norm-name check

Done 2026-12-06 (CPU, safetensors headers only). Build: `$W/thor/KU312` (`layer-NN.safetensors`, `globals.safetensors`;
thor.json `arm: S5`, heal.gains empty). Trainer side: `U312Layers.layer` names every module whose class ends in
`RMSNorm` as `layers.<L>.<module path>.weight`; in the reference `inference/model.py` those modules are Block
`attn_norm`/`ffn_norm`, Attention `q_norm`/`kv_norm`, Compressor `norm` (only on kv_source_layers 2/8/14/20),
Indexer `k_norm` (only when `owns_k`, i.e. the same 4 layers; the 4 other index layers 24/28/32/36 have no k_norm),
and Transformer `norm`. Engram and hc have no RMSNorm. GGUF names from `llamacpp/fork-pub` (c0a9532b3)
`conversion/deepseek.py` `DeepseekV4Model._map_dsv4_tensor_name` + `DeepseekV41Model` v41_only map, names from
`gguf-py/gguf/constants.py`; all 8 MODEL_TENSORs are in `MODEL_ARCH.DEEPSEEK41`'s tensor list.

| build name (KU312) | layers | count | dtype | shape | GGUF tensor | GGUF dtype |
|---|---|---|---|---|---|---|
| `layers.<L>.attn_norm.weight` | 0-39 | 40 | BF16 | [5120] | `blk.<L>.attn_norm.weight` (ATTN_NORM) | F32 |
| `layers.<L>.ffn_norm.weight` | 0-39 | 40 | BF16 | [5120] | `blk.<L>.ffn_norm.weight` (FFN_NORM) | F32 |
| `layers.<L>.attn.q_norm.weight` | 0-39 | 40 | BF16 | [1280] | `blk.<L>.attn_q_a_norm.weight` (ATTN_Q_A_NORM) | F32 |
| `layers.<L>.attn.kv_norm.weight` | 0-39 | 40 | BF16 | [512] | `blk.<L>.attn_kv_a_norm.weight` (ATTN_KV_NORM) | F32 |
| `layers.<L>.attn.compressor.norm.weight` | 2,8,14,20 | 4 | BF16 | [512] | `blk.<L>.attn_compressor_norm.weight` (ATTN_COMPRESSOR_NORM) | F32 |
| `layers.<L>.attn.indexer.k_norm.weight` | 2,8,14,20 | 4 | BF16 | [128] | `blk.<L>.indexer.k_norm.weight` (INDEXER_K_NORM, V4.1-only map) | F32 |
| `norm.weight` (globals) | final | 1 | BF16 | [5120] | `output_norm.weight` (OUTPUT_NORM) | F32 |

Total trainable gains: 169 tensors (168 per-layer + final), 488,960 scalars. Every name the trainer will emit exists in
the build with the shape above; the build has no backbone norm the trainer would miss. GGUF norm dtype is F32 because
the converter forces `n_dims <= 1` to F32.

Mismatches / notes (none blocking the name map):
- dtype: build and engine gains are BF16; `save_gains` writes FP32 and the forward copies `.to(mod.weight.dtype)`.
  A swapped-in engine checkpoint gets the BF16-rounded gain (what training saw only if the module weight is BF16 at
  train time: assert this at swap). The GGUF gets F32; converting from the BF16 swap is exact, converting directly
  from the FP32 checkpoint is NOT what the trainer's forward saw: convert from the BF16-rounded tensor.
- The converter map also has `attn.indexer.compressor.norm.weight` (INDEXER_COMPRESSOR_NORM, V4 layout); V4.1 has
  no such tensor (indexer keys come from the attention compressor latent), harmless.
- Out of scope, not trained: MTP norms (`mtp.<i>.{attn_norm,ffn_norm,attn.q_norm,attn.kv_norm}`, `mtp.0.main_norm`,
  `mtp.2.norm`: 14 tensors) and the vision tower (`vision.blocks.*.norm1/2`, `vision.norm`: 65). Gain training moves
  the backbone hidden distribution the MTP drafter reads, so spec acceptance must be re-measured after the swap.
- Found while checking (B1-adjacent): `U312Layers.layer().fwd` calls `self.blk(h, 0, pm, im)` directly; replay's
  `forward_row` runs `s03.run_engram(blk, x, L, gsl, im, chunk)` first on layers with `blk.engram` (1 and 14).
  The trainer forward must do the same or layers 1/14 are trained against a different function than served.

## B1 adapter status (2026-12-06, CPU only)

`U312Layers._install/_grab` implemented in `ops/levers/l3_train.py` (GPU-untested): kv/ik/topk/cand installed into
`M.shared_attn` as live tensors and grabbed with `.clone()` (no numpy); engine x = `pack_x(h, pre_mix)` (f32
`[...,HC,dim+1]`, Store keeps it as bf16 h + f32 pm via `XCodec`, so boundary bytes are unchanged); per-row states
flattened by `pack_rows`/`unpack_rows` (shapes kept in `U312Layers.meta`, asserted equal across passes). Also added:
per-row `_reset_caches` (fresh storage for compress_kv/window_kv/k_cache/kv_state/score_state, same values) so row
r+1's in-place cache writes cannot clobber row r's graph; `ste_inplace` on the reference's in-place
`act_quant`/`fp4_act_quant` (q, k, kv, latent, o; without it those paths pass a zero/garbage gradient); engram on
layers 1/14 as `forward_row`. CPU selftest `flatten` PASS. Still open for the first GPU slot: head_loss must
`unpack_x` x_N; `run_engram` reads `$s03/engram/L{1,14}_vals.npy` by global row offset, so the L3 stream needs
its own engram rows; whether torch `sparse_attn`/`hc_split_sinkhorn` backward is correct is untested (B2 covers
forward only): run a 1-layer finite-difference check on a gain before training.

## Blocker status, tick 167 (2026-12-06 23:2x, CPU only, no lever 3 data)

- B1 head loss: DONE. `U312Head` (ops/levers/l3_train.py) = unpack_x -> pre_mix merge -> final RMSNorm (trainable
  `norm.weight`) -> head -> kl_top32, numerics as `replay.unit_head`, 1024-token chunks under checkpoint, optional
  prompt-token mask. Selftest `head` PASS (loss equal to 1e-6, max|dg| 3e-8, max|dx| 0).
- Lever-3 Engram rows: CLOSED by construction. `l3_onpolicy pack` writes ONE S1 corpus (on- and off-policy rows
  together); the s03 teacher pass over it (units hash + engram + embed + 40 layers + head, `V41_S1=<tag>`) writes the
  stream's own `$W/s1/s03_<tag>/engram/L{1,14}_{vals,scales}.npy`; `U312Layers.__init__` asserts V41_S1 is set,
  s03.D is that dir, and the Engram files exist. Consequence for the data recipe: off-policy rows are re-scored by the
  same teacher pass (their cached top-32 from other s03 dirs is not mixed in).
- B2 forward: REGISTERED + QUEUED (SPRINT_LOG tick 167; ops/levers/l3_b2.sh, unit v41-l3-b2 behind v41-batch-s2;
  PASS iff both rows |mean kl32_torch - mean kl32_engine| <= 0.01).
- Backward check (finite-difference gain check, one layer): still to write + register before it runs.

## Candidate build without a KU312 copy (tick 172, 2026-12-07 05:04; implementation, CPU only)

All 40 layer files carry norm gains, so a patched copy of KU312 (109 GB) breaks the 60 GiB NVMe floor. Instead
`ops/levers/l3_candidate.py build` writes `$W/lever3/<dir>/a-l3-gains.safetensors` (the 169 gains as BF16, build
names), symlinks every other KU312 file, and a thor.json with that file added to "files" and the gains' "tensors"
entries pointed at it. The engine (binary unchanged, md5 ef6c59cd975d) serves the new gains because Store::Store
iterates thor.json "files" keys from nlohmann::json (std::map, sorted) and inserts with unordered_map::emplace (first
file wins); "a-l3-gains..." sorts first (v41_model.cu Store::Store, code read). The engine reads "tensors" only for
qtypes. Trainer gains are fp32: layer gains are bf16-rounded in the forward already (exact); the final norm is fp32 in
training and RNE-rounded to BF16 at the swap (reported as bf16_round_max_abs_final_norm). CPU selftest PASS; real
noop build $W/lever3/cand_noop: 169 gains, identical_to_source 169, 0.95 MB. Plumbing checks P1/P2 are registered in
SPRINT_LOG (2026-12-07 05:04) and run inside the gate job before any gate data.
