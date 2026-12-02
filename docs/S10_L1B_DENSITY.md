# S10 L1b density probe

Written 2026-11-30 10:09 EST by ops/s10_l1b_density.py (658 s, CPU only).

- Teacher budget: 24 h x 20.83 tok/s (plan estimate, ~4 h per 300k tokens) = **1,800,000 tokens**.
- Candidates rendered: 7,763 documents absent from every S1 panel (up to 4000 rendered per source).
- **Achievable held-out tool calls inside the cap (densest prefixes first): 3,256** in 1,799,243 tokens; the 2,000-call target is reached at 871,609 tokens.
- Registered rule: target 2,000, floor 1,000. Verdict: **target reachable**
- Prefix token counts are an estimate (rendered once; a shorter render can differ slightly in thinking mode). The panel build re-renders every prefix exactly.

| source | docs | in S1 panels | rendered | ok | calls picked | mean calls/1k tok (ok docs) |
|---|---:|---:|---:|---:|---:|---:|
| nemo2_tool | 1,828 | 63 | 1,765 | 1,665 | 2,365 | 1.22 |
| nemo2_agent | 3,417 | 31 | 3,386 | 2,530 | 80 | 0.47 |
| nemo2_search | 670 | 15 | 655 | 639 | 31 | 0.70 |
| nemo1_tool | 1,735 | 29 | 1,706 | 1,602 | 780 | 0.80 |
| nemo1_agent | 914 | 25 | 889 | 500 | 0 | 0.37 |
| swe_rebench | 900 | 4 | 896 | 827 | 0 | 0.30 |

Rejections: nemo1_agent: first assistant turn exceeds cap 195, nemo1_agent: no tool call in kept prefix 194, nemo1_agent: no tool calls 135, nemo1_tool: first assistant turn exceeds cap 84, nemo1_tool: no tool call in kept prefix 19, nemo1_tool: no tool calls 223, nemo1_tool: roundtrip 1, nemo2_agent: first assistant turn exceeds cap 480, nemo2_agent: no tool call in kept prefix 376, nemo2_agent: no tool calls 275, nemo2_search: first assistant turn exceeds cap 16, nemo2_tool: first assistant turn exceeds cap 98, nemo2_tool: no tool call in kept prefix 2, nemo2_tool: no tool calls 81, swe_rebench: first assistant turn exceeds cap 69
