#!/usr/bin/env bash
# Coverage panel v2, k part: engine kl32 of an arm over every v2 chunk whose teacher pass finished, then the registered
# v2 report (ops/coverage/v2_report.py report; rule in the SPRINT_LOG "Coverage panel v2" registration). Same machinery
# as ops/coverage/score.sh (s5_g3.py kl, one gpuq job per chunk x arm, finished rows skip). NOT queued by its builder:
# the supervisor appends it to $W/gpu_chain/queue.txt when the GPU order allows (estimate in docs/COVERAGE_PLAN_V2.md).
#   V41_COV_ARMS="U312g" bash ops/coverage/v2_score.sh        (log ops/logs/cov2_score.log)
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; V=/home/patrickd/v41-s5; W=/home/patrickd/models/v41-work
LOG=$R/ops/logs/cov2_score.log; PY="$R/.venv/bin/python -I"
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108 V41_BIN=$V/cuda/build/v41_decode V41_SRC=$W/fa/src_mirror
ARMS=${V41_COV_ARMS:-U312g}
OV=$W/thor/overlay_nvfp4_gptq
log() { echo "[cov2-score] $(date -Is) $*" >> $LOG; }
cpu() { systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env CUDA_VISIBLE_DEVICES= "$@"; }
cd $R
tags=$(env CUDA_VISIBLE_DEVICES= $PY -c "import json; print(' '.join(c['tag'] for c in json.load(open('$W/coverage/v2/panel_report.json'))['chunks']))")
log "start arms=$ARMS chunks=$tags (bin md5 $(md5sum $V41_BIN | cut -c1-12))"
for a in $ARMS; do
  case $a in
    U312g) ck=$W/thor/KU312 ;;
    *) log "STOP: unknown arm $a (add its checkpoint here with a dated note)"; exit 1 ;;
  esac
  for p in $tags; do
    grep -q " $p s03_rc=0 validation_rc=0" $W/s1/STATUS || { log "skip $p (teacher not finished: VOID in report)"; continue; }
    rows=$(env CUDA_VISIBLE_DEVICES= $PY ops/coverage/v2_report.py rows $p) || { log "STOP rows $p"; exit 1; }
    log "kl $a $p"
    V41_G3_OVERLAY=$OV V41_G3_PANEL=$p V41_G3_OUT=$W/coverage/score/$p V41_G3_ROWS=$rows ops/zenith/gpuq.sh cov2-$a-$p \
      $PY $V/ops/s5/s5_g3.py kl $a $ck $ck/keepset.json >> $LOG 2>&1 || { log "STOP kl $a $p"; exit 1; }
  done
done
cpu $PY ops/coverage/v2_report.py report $ARMS >> $LOG 2>&1 || { log "STOP report"; exit 1; }
log "done"
