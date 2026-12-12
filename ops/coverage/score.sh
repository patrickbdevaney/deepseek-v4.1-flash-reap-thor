#!/usr/bin/env bash
# Queue item a (coverage) step 4: engine kl32 of the shipped build over every coverage chunk whose teacher pass finished,
# then the registered-rule report (ops/coverage/report.py; rule in SPRINT_LOG 2026-12-04 12:18). Same machinery as
# ops/s10_l1b_score.sh (s5_g3.py kl, one gpuq job per chunk x arm, finished rows skip). Launch AFTER v41-cov-teacher:
#   systemd-run --user --unit=v41-cov-score --working-directory=$PWD bash -c "exec ops/coverage/score.sh < /dev/null"
# Arms (V41_COV_ARMS, default "U312g"): U312g = KU312 + GPTQ overlay (shipped); U2a = lever 2a build, only if lever 2 PASSED.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; V=/home/patrickd/v41-s5; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/cov_score.log
PY="$R/.venv/bin/python -I"
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108 V41_BIN=$V/cuda/build/v41_decode V41_SRC=$W/fa/src_mirror
ARMS=${V41_COV_ARMS:-U312g}
OV=$W/thor/overlay_nvfp4_gptq
log() { echo "[cov-score] $(date -Is) $*" >> $LOG; }
cd $R
for u in v41-cov-teacher v41-lever2 v41-l2b-build; do systemctl --user is-active -q $u && { log "STOP: $u still running"; exit 1; }; done
tags=$($PY -c "import json; print(' '.join(c['tag'] for c in json.load(open('$W/coverage/panel_report.json'))['chunks']))")
log "start arms=$ARMS chunks=$tags (bin md5 $(md5sum $V41_BIN | cut -c1-12))"
for a in $ARMS; do
  case $a in
    U312g) ck=$W/thor/KU312 ;;
    U2a) ck=$W/lever2/KU312_2a ;;
    U2b) ck=$W/lever2/b/KU312_2b ;;   # lever 2b (registered 2026-12-06 05:58): coverage C1/C3 need the 2b arm scored
    *) log "STOP: unknown arm $a"; exit 1 ;;
  esac
  for p in $tags; do
    grep -q " $p s03_rc=0 validation_rc=0" $W/s1/STATUS || { log "skip $p (teacher not finished: VOID in report)"; continue; }
    rows=$($PY ops/coverage/report.py rows $p) || { log "STOP rows $p"; exit 1; }
    log "kl $a $p"
    V41_G3_OVERLAY=$OV V41_G3_PANEL=$p V41_G3_OUT=$W/coverage/score/$p V41_G3_ROWS=$rows ops/zenith/gpuq.sh cov-$a-$p \
      $PY $V/ops/s5/s5_g3.py kl $a $ck $ck/keepset.json >> $LOG 2>&1 || { log "STOP kl $a $p"; exit 1; }
  done
done
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/coverage/report.py report $ARMS >> $LOG 2>&1 || { log "STOP report"; exit 1; }
log "done"
