#!/usr/bin/env bash
# GPU-chain item: G2 continuation gate on the pinned eval binary (registered SPRINT_LOG 2026-12-10, tick 234).
cd /home/patrickd/deepseek-v4.1-flash-reap-thor
export GPUQ_MIN_GIB=108
exec ops/zenith/gpuq.sh g2-recheck .venv/bin/python -I ops/engine/g2_recheck.py >> ops/logs/g2_recheck.log 2>&1
