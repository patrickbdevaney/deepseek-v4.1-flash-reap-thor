#!/usr/bin/env bash
# Lever 3 blocker B2 (registered SPRINT_LOG 2026-12-06 tick 167): the check-1/2 fidelity forward with replay
# kernels="torch" (the trainer's differentiable path) + skip_routed, cov_d rows 0-1, vs the engine kl32 (tol 0.01) and
# vs the tilelang skip run. Waits for v41-batch-s2 (FP-0 GPU chain), then one gpuq job.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108 L3_VARIANT=torch
sleep 30
while systemctl --user is-active -q v41-engine-core || systemctl --user is-active -q v41-batch-s2; do sleep 60; done
test -f ~/models/v41-work/lever3/src_nonrouted/model.safetensors.index.json || { echo "[l3-b2] $(date -Is) STOP: no source cache"; exit 1; }
test -d ~/models/v41-work/lever3/fid_skip/U312g/metrics || { echo "[l3-b2] $(date -Is) STOP: no tilelang skip metrics"; exit 1; }
echo "[l3-b2] $(date -Is) queueing"
ops/zenith/gpuq.sh l3-b2 .venv/bin/python ops/levers/l3_fidelity.py run
rc=$?
echo "[l3-b2] $(date -Is) done rc=$rc"
