#!/usr/bin/env bash
# Lever 3 check 3 timing + exactness (registered SPRINT_LOG 2026-12-06 tick 153): rerun the check-1/2 fidelity forward
# with replay skip_routed=True on the NVMe non-routed source cache. Waits for v41-l2b-run, then one gpuq job.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108 L3_VARIANT=skip
while systemctl --user is-active -q v41-l2b-run; do sleep 60; done
test -f ~/models/v41-work/lever3/src_nonrouted/model.safetensors.index.json || { echo "[l3-fid-skip] $(date -Is) STOP: no source cache"; exit 1; }
echo "[l3-fid-skip] $(date -Is) queueing"
ops/zenith/gpuq.sh l3-fid-skip .venv/bin/python ops/levers/l3_fidelity.py run
rc=$?
echo "[l3-fid-skip] $(date -Is) done rc=$rc"
