#!/usr/bin/env bash
# S10 L2 driver: waits for L1 (v41-s10-l1), builds v41_server from s5-build, then U312 and FA206 as one gpuq job each.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/s10_l2.log
log() { echo "[l2] $(date -Is) $*" >> $LOG; }
cd $R
export PATH=/usr/local/cuda/bin:$PATH   # 2026-11-29: systemd user units lack nvcc on PATH (first L2 launch failed at the build)
while systemctl --user is-active -q v41-s10-l1; do sleep 60; done
grep -q '\[s10\].*done' ops/logs/s10_l1.log || { log "STOP: L1 did not finish cleanly"; exit 1; }
( cd /home/patrickd/v41-s5/cuda && systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 scripts/build_v41.sh v41_server ) >> $LOG 2>&1 \
  || { log "STOP: v41_server build failed"; exit 1; }
export GPUQ_MIN_GIB=108
ops/zenith/gpuq.sh s10-l2-U312 ops/s10_l2_arm.sh U312 $W/thor/KU312 $W/thor/KU312/keepset.json >> $LOG 2>&1 || { log "STOP U312 arm"; exit 1; }
ops/zenith/gpuq.sh s10-l2-FA206 ops/s10_l2_arm.sh FA206 $W/thor/FA206 $W/fa/FA206/keepset.json >> $LOG 2>&1 || { log "STOP FA206 arm"; exit 1; }
log "done"
