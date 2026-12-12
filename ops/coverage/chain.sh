#!/usr/bin/env bash
# Queue item a chain: waits for v41-lever2 to end with "[lever2] <ts> done", then runs the coverage teacher passes
# (ops/coverage/teacher.sh, log ops/logs/cov_teacher.log) and, if they end with "[cov] ... done", the scorer + report
# (ops/coverage/score.sh, log ops/logs/cov_score.log). On a lever2 STOP (or the unit gone without done) it exits and
# runs nothing (the supervisor handles lever 2 first). Launch detached:
#   systemd-run --user --unit=v41-cov-chain --working-directory=$HOME/deepseek-v4.1-flash-reap-thor bash -c "exec ops/coverage/chain.sh < /dev/null"
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; L=$R/ops/logs/lever2.log; C=$R/ops/logs/cov_chain.log
cd $R
log() { echo "[cov-chain] $(date -Is) $*" >> $C; }
log "waiting for lever2 done"
while systemctl --user is-active -q v41-lever2; do sleep 60; done
sleep 5
tail -1 $L | grep -q "^\[lever2\] [^ ]* done$" || { log "STOP: v41-lever2 ended without done (last: $(tail -1 $L))"; exit 1; }
log "lever2 done; teacher start"
ops/coverage/teacher.sh >> ops/logs/cov_teacher.log 2>&1 < /dev/null
tail -1 ops/logs/cov_teacher.log | grep -q "^\[cov\] [^ ]* done" || { log "STOP: teacher did not finish (ops/logs/cov_teacher.log)"; exit 1; }
log "teacher done; score start"
ops/coverage/score.sh < /dev/null
tail -1 ops/logs/cov_score.log | grep -q "^\[cov-score\] [^ ]* done$" || { log "STOP: score did not finish (ops/logs/cov_score.log)"; exit 1; }
log "done"
