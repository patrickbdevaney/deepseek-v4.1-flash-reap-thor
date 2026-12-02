#!/usr/bin/env bash
# G3 diagnosis 2 (registered before data, SPRINT_LOG 19:1x): which NVFP4 overlay tensors cost U312 ~0.18 kl32? U312, rows 2 and 7:
#   ov_attn   = overlay on attention only (shared experts FP8);  ov_shared = overlay on shared experts only (attention FP8)
set -uo pipefail
export GPUQ_MIN_GIB=108 V41_BIN=/home/patrickd/v41-s5/cuda/build/v41_decode V41_G3_ROWS=2,7 V41_SRC=/home/patrickd/models/v41-work/fa/src_mirror
cd /home/patrickd/deepseek-v4.1-flash-reap-thor
for a in "ov_attn shared_experts" "ov_shared attn."; do
  set -- $a
  V41_OVERLAY_SKIP=$2 ops/zenith/gpuq.sh g3d-$1 /home/patrickd/deepseek-v4.1-flash-reap-thor/.venv/bin/python -I /home/patrickd/v41-s5/ops/s5/s5_g3.py kl $1 /home/patrickd/models/v41-work/thor/KU312 /home/patrickd/models/v41-work/thor/KU312/keepset.json >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s5_g3_diag.log 2>&1 || { echo "[diag2] $1 failed" >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s5_g3_diag.log; exit 1; }
done
echo "[diag2] done $(date -Is)" >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s5_g3_diag.log
