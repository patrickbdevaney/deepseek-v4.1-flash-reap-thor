#!/usr/bin/env bash
# S10 L1b scoring (S10_EVAL_PLAN "L1b"; SPRINT_LOG 2026-11-30): engine kl on every row of the finished L1b chunks for
# U312 first, then FA206 and A192 (the L1 machinery: ops/s10_l1.sh, s5_g3.py kl), then the decision-token report.
# Run as a systemd user unit AFTER v41-s10-l1b-teacher has ended (one GPU job at a time; each kl goes through gpuq):
#   systemd-run --user --unit=v41-s10-l1b-score --working-directory=$PWD bash -c \
#       "exec ops/s10_l1b_score.sh < /dev/null"     (log ops/logs/s10_l1b_score.log)
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; V=/home/patrickd/v41-s5; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/s10_l1b_score.log
PY="$R/.venv/bin/python -I"
# SPRINT_LOG 2026-12-01 08:55: arms U312 + A192 (~18 h each, measured row 0 projected); FA206 deferred.
export V41_L1B_ARMS="U312 A192" PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108 V41_BIN=$V/cuda/build/v41_decode V41_SRC=$W/fa/src_mirror
log() { echo "[l1b-score] $(date -Is) $*" >> $LOG; }
cd $R
systemctl --user is-active -q v41-s10-l1b-teacher && { log "STOP: v41-s10-l1b-teacher still running"; exit 1; }
tags=$($PY ops/s5/s10_l1b.py chunks); [ -n "$tags" ] || { log "STOP: no finished chunk"; exit 1; }
log "chunks: $tags"
ARMS=("U312 $W/thor/KU312 $W/thor/KU312/keepset.json" "A192 $W/thor/A192 $W/s04/keepset.json")
for a in "${ARMS[@]}"; do
  set -- $a
  for p in $tags; do
    rows=$($PY ops/s5/s10_l1b.py rows $p 2>/dev/null); [ -n "$rows" ] || { log "STOP rows $p"; exit 1; }
    log "kl $1 $p"
    V41_G3_PANEL=$p V41_G3_OUT=$W/s5/h2h/$p V41_G3_ROWS=$rows ops/zenith/gpuq.sh s10b-$1-$p $PY $V/ops/s5/s5_g3.py kl $1 $2 $3 >> $LOG 2>&1 || { log "STOP kl $1 $p"; exit 1; }
  done
done
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/s5/s10_l1b.py report >> $LOG 2>&1 || { log "STOP report"; exit 1; }
log "done"
