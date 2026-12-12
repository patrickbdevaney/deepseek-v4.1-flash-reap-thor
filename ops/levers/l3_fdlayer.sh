#!/usr/bin/env bash
# Lever 3 diagnostic (tick 174, not a gate): single-layer FD localisation after the frozen FD arm FAIL. Log ops/logs/l3_fdlayer.log.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
export V41_S1=cov_d V41_SRC=$HOME/models/v41-work/lever3/src_nonrouted L3_FD_QUANT=off L3_FD_FREEZE=1 L3_FDL_J=${L3_FDL_J:-attn}
echo "[l3-fdl] $(date -Is) queueing"
ops/zenith/gpuq.sh l3-fdlayer .venv/bin/python -I ops/levers/l3_fdlayer.py
rc=$?
echo "[l3-fdl] $(date -Is) done rc=$rc"
