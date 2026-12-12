#!/usr/bin/env bash
# Queue item a chain, restart 2 (tick 141, 2026-12-05): chain2 stopped 18:46 on cov_c validation "routing L38"
# (one two-expert fp16-underflow row; validator AMENDMENT 2, SPRINT_LOG 19:45). Waits for v41-speed460k (GPU) to
# end, re-validates cov_c on CPU, appends its STATUS line, retires it and drops its Engram gathers (as teacher.sh
# does), then teacher.sh (cov_d) -> score.sh -> report. Log ops/logs/cov_chain.log.
#   systemd-run --user --unit=v41-cov-chain3 --working-directory=$HOME/deepseek-v4.1-flash-reap-thor bash -c "exec ops/coverage/chain3.sh < /dev/null"
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; C=$R/ops/logs/cov_chain.log
cd $R
W=$HOME/models/v41-work; S=$W/s1; PY=.venv/bin/python; tag=cov_c; D=$S/s03_$tag
log() { echo "[cov-chain] $(date -Is) $*" >> $C; }
cpu() { systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 "$@"; }
log "chain3: waiting for v41-speed460k to end"
while systemctl --user is-active -q v41-speed460k; do sleep 60; done
log "speed460k ended; re-validate $tag (amendment 2)"
if ! grep -q " $tag s03_rc=0 validation_rc=0" $S/STATUS; then
    cpu $PY -I ops/s1/validate_pass.py $tag > $D/validation.out 2>&1; vrc=$?
    echo "$(date -Is) $tag s03_rc=0 validation_rc=$vrc" >> $S/STATUS
    [ $vrc -eq 0 ] || { log "STOP: $tag re-validation rc=$vrc ($D/validation.out)"; exit 1; }
    cpu $PY -I ops/s1/retire_pass.py $tag || { log "STOP: $tag retire failed"; exit 1; }
    [ -f $D/routing/L39_idx.npy ] || { log "STOP: $tag routing/L39_idx.npy missing after retire"; exit 1; }
    b=$(du -sb $D | cut -f1); rm -f $D/engram/L*_vals.npy $D/engram/L*_scales.npy; a=$(du -sb $D | cut -f1)
    echo "[cov] $(date -Is) $tag finished (chain3, amendment 2); retired; dropped Engram gathers ($(( (b - a) / 1048576 )) MiB); kept $(( a / 1048576 )) MiB incl. routing" >> ops/logs/cov_teacher.log
    log "$tag re-validated rc=0, retired"
fi
log "teacher start (resume)"
ops/coverage/teacher.sh >> ops/logs/cov_teacher.log 2>&1 < /dev/null
tail -1 ops/logs/cov_teacher.log | grep -q "^\[cov\] [^ ]* done" || { log "STOP: teacher did not finish (ops/logs/cov_teacher.log)"; exit 1; }
log "teacher done; score start"
ops/coverage/score.sh < /dev/null
tail -1 ops/logs/cov_score.log | grep -q "^\[cov-score\] [^ ]* done$" || { log "STOP: score did not finish (ops/logs/cov_score.log)"; exit 1; }
log "done"
