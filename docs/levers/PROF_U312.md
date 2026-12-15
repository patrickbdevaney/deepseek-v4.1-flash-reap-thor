# U312 decode ledger (prof_u312, u312g_c8k.sqlite)

Registered SPRINT_LOG 2026-12-12 15:22 before data. Engine ~/v41-s5 v41_decode, KU312 + overlay_nvfp4_gptq,
8k prompt (ids_8192), greedy, V41_SFX=0.

- Plain (unprofiled) decode: **22.96 tok/s** = 43.55 ms/token.
- Profiled decode window: 107 steps, 44.74 ms/step (22.35 tok/s under nsys).
- Bytes per token [C]: 6491 MB -> 149 GB/s achieved = **65% of the 230 GB/s streaming probe** (60% of 247 TMA).

| family | ms/step (kernel sum) | MB/step | achieved GB/s |
|---|---:|---:|---:|
| nvfp4_dense | 19.43 | 3672 | 189 |
| routed_experts | 15.23 | 1876 | 123 |
| glue | 6.94 | 200 | 29 |
| sparse_attn | 2.35 | 25 | 11 |
| head_nvfp4 | 1.57 | 372 | 238 |
| fp8_dense | 1.30 | 315 | 242 |
| topk_index | 1.19 | 30 | 25 |
| bf16_head | 0.47 | 0 | 0 |
| head_select | 0.02 | 0 | 0 |

Kernel times overlap on side streams, so their sum can exceed the step.

Routed-expert kernels (ms/step):

- `void v41g::k_d2m<`: 14.926
- `void v41k::k_experts<v41k::MXDec<`: 0.277
- `void v41g::k_kqm<`: 0.024

## moe_kern go rule

- t_exp 15.23 ms, B_exp 1876 MB -> 123 GB/s achieved.
- At the 200 GB/s K-quant rate: 9.38 ms. Headroom H = **5.85 ms = 13.4% of the plain step** (threshold 2.18 ms = 5%).
- Verdict: **GO**.
