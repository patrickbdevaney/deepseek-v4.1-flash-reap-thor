#!/usr/bin/env bash
# Lever 3 training precondition: finite-difference backward check (registered SPRINT_LOG 2026-12-07 tick 168).
# FP-0: waits for v41-l3-onpolicy, then one gpuq job (governing arm L3_FD_QUANT=off). Log: ops/logs/l3_fdcheck.log.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
export V41_S1=cov_d V41_SRC=$HOME/models/v41-work/lever3/src_nonrouted L3_FD_QUANT=${L3_FD_QUANT:-off}
sleep 30
while systemctl --user is-active -q v41-l3-onpolicy; do sleep 60; done
test -f $V41_SRC/model.safetensors.index.json || { echo "[l3-fd] $(date -Is) STOP: no source cache"; exit 1; }
test -d $HOME/models/v41-work/s1/s03_cov_d/teacher || { echo "[l3-fd] $(date -Is) STOP: no cov_d teacher"; exit 1; }
echo "[l3-fd] $(date -Is) queueing arm $L3_FD_QUANT"
ops/zenith/gpuq.sh l3-fd-$L3_FD_QUANT .venv/bin/python -I ops/levers/l3_fdcheck.py
rc=$?
echo "[l3-fd] $(date -Is) done rc=$rc"
