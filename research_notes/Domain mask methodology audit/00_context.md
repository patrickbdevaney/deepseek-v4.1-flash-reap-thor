# Context for the methodology audit (read first)

Model: DeepSeek-V4.1-Flash-1017 (~763B MoE, 384 routed experts/layer, 40 MoE layers, MXFP4 experts at
source, noaux_tc routing: bias selects, unbiased sigmoid weights, hyper-connections, Engram n-gram memory,
shared expert). Target hardware: one Jetson AGX Thor (122 GiB unified, sm_110a). We serve a 192/384
expert REAP ("A192", general-calibrated) at ~2.85 bpw K-quants in our own CUDA engine.

Goal now: DOMAIN masks (keep 192 of 384 experts per layer, uniform per layer because of the server)
that perform as close as possible to the unpruned model on their domain while keeping general,
instruction-following and tool-calling quality. Masks must apply bit-exact to the MXFP4 master
(surgery copies kept expert bytes) and to the Thor K-quant build (384-expert pool + keep-set).
Ship window ~10 days (selection D2 starts ~2026-11-03). Optional later: per-mask LoRA/router healing.

Domains (10): gamedev (Rust/Bevy), mlsys (ML eng + CUDA), chain (multi-chain crypto eng), quant
(trading research eng), quanttheory (finance theory), cyberdef (defensive security), rtl (chip design),
quantum computing, lifesci (hazard-screened), robotics; plus a composed 'polymath' mask.

## Our current method (to audit: keep / change / add, with evidence)
- Calibration per domain: 409,600 tokens (50 rows x 8192), sub-area stratified (>=8% per sub-area),
  >=10% tool-call tokens, ~15% self-traces (the already-pruned A192 model's own greedy answers on
  domain prompts, thinking + chat), plus Claude Code transcripts and owner repo commits for some domains.
  Licence-clean (no NC/SA in calibration or training).
- Saliency pass on the UNPRUNED 384-expert teacher over all domain rows: REAP saliency (router-weighted
  expert output norm, with the 2026-03 logit-renormalization fix), HOPE pairwise interaction matrix F
  (384x384; p^T F p objective, arXiv 2609.18916), heal gain, super-expert max; teacher top-32 logits and
  routing banked for every token.
- Selection: score = weighted mix {domain 0.45, code+agentic 0.25, general 0.15, other 0.15} plus a
  protected general slice (protect_frac 0.02/0.04/0.06); domain weight swept {0.35, 0.45, 0.6};
  criteria mass vs mean -> 18 candidates per domain; uniform 192 per layer (layer-adaptive measured
  ~5% better in our earlier work, not supported by the server).
- Ranking: held-out teacher-routed replay kl32/top-1 per sub-area; top-3 candidates on executable domain
  evals; gates: general kl32 <= A192 + 0.10, IFEval and tool-call parse not worse.
- Prior findings (our GLM-5.3 REAP): reconstruction-residual and saliency-mass proxies improved while
  end-to-end top-1 agreement did not move; criterion differences were dominated by corpus domain
  imbalance; protecting a per-domain top slice is required or thin domains collapse; HOPE gave
  +2.8-6.1% agentic at 40-50% ratios; expert pruning is ~14x more damaging per byte than quantization.
- Healing (stage F, later): attention / shared-expert / lm_head LoRA r16 + routers + norms via top-32
  KD from the banked teacher + SFT on verified agent trajectories; experts frozen; adapters served
  unmerged (merging into FP4/K-quant measured destructive).
