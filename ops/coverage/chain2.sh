#!/usr/bin/env bash
# Queue item a chain, restart (tick 136, 2026-12-05): the first chain stopped on cov_a validation (S1-only DSML check
# + fp16 routing underflow; validator amended, cov_a re-validated rc=0 and retired). Waits for v41-weekend (GPU queue)
# to end, then teacher.sh (skips cov_a via STATUS) -> score.sh -> report. Log ops/logs/cov_chain.log.
#   systemd-run --user --unit=v41-cov-chain2 --working-directory=$HOME/deepseek-v4.1-flash-reap-thor bash -c "exec ops/coverage/chain2.sh < /dev/null"
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; C=$R/ops/logs/cov_chain.log
cd $R
log() { echo "[cov-chain] $(date -Is) $*" >> $C; }
log "chain2: waiting for v41-weekend to end"
while systemctl --user is-active -q v41-weekend; do sleep 60; done
log "weekend queue ended; teacher start (resume)"
ops/coverage/teacher.sh >> ops/logs/cov_teacher.log 2>&1 < /dev/null
tail -1 ops/logs/cov_teacher.log | grep -q "^\[cov\] [^ ]* done" || { log "STOP: teacher did not finish (ops/logs/cov_teacher.log)"; exit 1; }
log "teacher done; score start"
ops/coverage/score.sh < /dev/null
tail -1 ops/logs/cov_score.log | grep -q "^\[cov-score\] [^ ]* done$" || { log "STOP: score did not finish (ops/logs/cov_score.log)"; exit 1; }
log "done"
