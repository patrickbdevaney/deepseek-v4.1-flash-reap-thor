#!/usr/bin/env bash
# S7 islands screen (registered SPRINT_LOG 2026-11-26 23:4x, before data). U312, rows 2+7, attention FP8 in every layer
# (V41_OVERLAY_SKIP "attn." measured 19:1x: +1.32 GiB) plus shared experts FP8 in one band of 8 layers.
set -uo pipefail
export GPUQ_MIN_GIB=108 V41_BIN=/home/patrickd/v41-s5/cuda/build/v41_decode V41_G3_ROWS=2,7 V41_SRC=/home/patrickd/models/v41-work/fa/src_mirror
cd /home/patrickd/deepseek-v4.1-flash-reap-thor
for b in 0 1 2 3 4; do
  sk="attn."; for L in $(seq $((b*8)) $((b*8+7))); do sk="$sk,layers.$L.ffn.shared_experts"; done
  V41_OVERLAY_SKIP="$sk" ops/zenith/gpuq.sh s7-band$b /home/patrickd/deepseek-v4.1-flash-reap-thor/.venv/bin/python -I /home/patrickd/v41-s5/ops/s5/s5_g3.py kl s7_band$b /home/patrickd/models/v41-work/thor/KU312 /home/patrickd/models/v41-work/thor/KU312/keepset.json >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s7_screen.log 2>&1 || { echo "[s7] band$b failed" >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s7_screen.log; exit 1; }
done
echo "[s7] screen done $(date -Is)" >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s7_screen.log
