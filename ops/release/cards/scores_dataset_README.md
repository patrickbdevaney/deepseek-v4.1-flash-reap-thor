---
license: mit
pretty_name: DeepSeek-V4.1-Flash-1017 U312 evaluation scores (S10)
tags:
- evaluation
- model-compression
- expert-pruning
- jetson-thor
size_categories:
- 1M<n<10M
---

# DeepSeek-V4.1-Flash-1017 U312: S10 evaluation scores

These are the raw per-token and per-item scores behind the S10 comparison that chose **U312** as the recommended
Jetson AGX Thor build of DeepSeek-V4.1-Flash-1017.

- Model: [`patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor`](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor)
- Code and reports: [`patrickbdevaney/deepseek-v4.1-flash-reap-thor`](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor)
  (`docs/S10_WRITEUP.md`, `docs/S10_L1B.md`, `docs/S10_L2.md`)

Arms: **U312** (KU312 experts + full NVFP4 dense overlay) and **A192** (the earlier published REAP-192 Thor build).
The FA206 arm was scored on L1 and L2 but is not included here.

## Files

| path | rows | what |
|---|---:|---|
| `l1/<panel>/<arm>.parquet` | 521,895 scored positions per arm | L1: teacher-forced, held-out text. Per scored position: `row`, `pos`, `bucket`, `kl32`, `s_nll` (student), `t_nll` (teacher), `dnll`, `top1_agree` |
| `l1_rows.parquet` | 69 | L1 per-row aggregates: panel, row, bucket, source names, length, per-arm n / kl32 / dnll |
| `l1b/<chunk>/<arm>.parquet` | 949,535 scored positions per arm | L1b: held-out tool-call panel (11 chunks); same columns as L1 |
| `l1b_rows.parquet` | 130 | L1b per-row aggregates |
| `l2/<arm>.parquet` | 2,472 per arm | L2: free-running answers, 21 suites. `suite`, `id`, `pass`, `score`, `finish_reason`, `truncated`, `completion_tokens`, `latency_s`, `served_model`, `rescored`, `response` |
| `MANIFEST.json` | | file list, row counts, sha256, and the scoring-code reference (git revision + paths) |

`kl32` is KL(teacher ‖ student) over the teacher's top-32 tokens. The teacher is the unpruned DeepSeek-V4.1-Flash-1017.

## What is deliberately left out

- **Token ids.** The top-1 ids would reconstruct the source text, so no token ids are stored anywhere.
- **Prompt text.** It is never included. Each row carries its id and source name.
- **Response text** appears only for the 13 suites whose source licence clearly allows redistribution. The licences
  were re-checked on the live source pages on 2026-12-02. For the other 8 suites `response` is null; their pass,
  truncation and length records are still included.

| suite | source | licence | response text |
|---|---|---|---|
| chain.smartbugs_curated | github.com/smartbugs/smartbugs-curated | Apache-2.0 | yes |
| gamedev.humanevalpack_cpp / _rust | bigcode/humanevalpack | MIT | yes |
| guard.ifeval | google/IFEval | Apache-2.0 | yes |
| guard.mmlu_pro | TIGER-Lab/MMLU-Pro | MIT | yes |
| guard.toolcall_parse, guard.toolfmt | written for this project | MIT (this dataset) | yes |
| lifesci.medxpertqa | TsinghuaC3I/MedXpertQA | MIT | yes |
| mlsys.kernelbench_l1 | github.com/ScalingIntelligence/KernelBench | MIT | yes |
| quanttheory.theoremqa_fin | TIGER-Lab/TheoremQA | MIT | yes |
| robotics.eai_goal | Inevitablevalor/EmbodiedAgentInterface | Apache-2.0 | yes |
| rtl.rtllm | github.com/hkust-zhiyao/RTLLM | MIT | yes |
| rtl.verilogeval_v2 | xyjoey/VerilogEval-v2-EXT (NVlabs/verilog-eval v2) | MIT | yes |
| cyberdef.ctibench_rcm / _vsp | CTIBench | CC-BY-NC-SA-4.0 | no |
| cyberdef.cybermetric | CyberMetric | unclear | no |
| lifesci.medcalc | MedCalc-Bench-Verified | CC-BY-SA-4.0 | no |
| quant.financereasoning_pot, quanttheory.financereasoning | FinanceReasoning | unclear | no |
| quantum.qiskit_he, quantum.qiskit_he_hard | Qiskit HumanEval | dataset licence not stated | no |

The model responses are this project's own outputs. They are released under MIT. Where a response quotes a source
item, that source's licence (above) applies: the MIT and Apache-2.0 notices of the respective projects apply to any
quoted material.

## Headline results (from the reports; measured)

| measure | U312 | A192 |
|---|---|---|
| L1 kl32, 69 held-out rows (lower is closer to the teacher) | **0.490** | 0.764 |
| L1b decision-token kl32, 2,122 held-out tool calls | **0.0649** | 0.1469 |
| L2 pooled domain pass rate (1,922 items) | **0.460** | 0.407 |
| L2 guard pass rate (250 items) | **0.816** | 0.744 |
| L2 truncation rate (2,464 items with a finish reason) | 0.163 | **0.116** |

U312's higher truncation rate comes entirely from loops on long code generation. That costs it KernelBench L1
(0.18 vs 0.32). See the write-up for the confidence intervals and the full limitations.

## Limitations

- L1 and L1b are teacher-forced, so they measure closeness to the teacher, not task success.
- 73% of the L1b calls come from short tool episodes (nemo2_tool), not long agentic traces.
- L2 used chat mode only (no thinking), one greedy sample per item and a 4,096-token cap.
