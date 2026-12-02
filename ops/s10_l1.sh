#!/usr/bin/env bash
# S10 L1 (SPRINT_LOG 2026-11-27): engine kl on every held-out text row for U312, A192, FA206; then the report.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; V=/home/patrickd/v41-s5; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/s10_l1.log
PY="$R/.venv/bin/python -I"
export GPUQ_MIN_GIB=108 V41_BIN=$V/cuda/build/v41_decode V41_SRC=$W/fa/src_mirror
log() { echo "[s10] $(date -Is) $*" >> $LOG; }
cd $R
ARMS=("FA206 $W/thor/FA206 $W/fa/FA206/keepset.json" "U312 $W/thor/KU312 $W/thor/KU312/keepset.json" "A192 $W/thor/A192 $W/s04/keepset.json")
for a in "${ARMS[@]}"; do
  set -- $a
  for p in dsml50k old_confirm full_a full_b full_d full_e; do
    rows=$($PY $V/ops/s5/s10_l1.py rows $p 2>/dev/null); [ -n "$rows" ] || continue
    log "kl $1 $p"
    V41_G3_PANEL=$p V41_G3_OUT=$W/s5/h2h/$p V41_G3_ROWS=$rows ops/zenith/gpuq.sh s10-$1-$p $PY $V/ops/s5/s5_g3.py kl $1 $2 $3 >> $LOG 2>&1 || { log "STOP kl $1 $p"; exit 1; }
  done
done
cd $V && systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/s5/s10_l1.py report >> $LOG 2>&1 || { log "STOP report"; exit 1; }
log "done"
