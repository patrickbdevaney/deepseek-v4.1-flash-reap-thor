#!/usr/bin/env bash
# S10 L1b step 1 launcher (supervisor tick 41, 2026-11-30): waits for v41-s10-l2-post (KernelBench rescore = GPU job)
# to end, then runs the CPU density probe in a 6G scope. Never runs beside a model process.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; LOG=$R/ops/logs/s10_l1b_density.log
cd $R
while systemctl --user is-active -q v41-s10-l2-post; do sleep 60; done
if pgrep -x v41_server >/dev/null || pgrep -x v41_decode >/dev/null; then echo "[l1b] STOP: model process running" >> $LOG; exit 1; fi
echo "[l1b] $(date -Is) start" >> $LOG
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/s10_l1b_density.py \
  --out docs/S10_L1B_DENSITY.md --json ops/logs/s10_l1b_density.json >> $LOG 2>&1 \
  || { echo "[l1b] $(date -Is) STOP: probe failed" >> $LOG; exit 1; }
echo "[l1b] $(date -Is) done" >> $LOG
