#!/usr/bin/env bash
# Waits for v41-l2-build to finish; on "[l2-build] ... done" runs ops/levers/l2_run.sh, on STOP (or the unit gone
# without done) exits without running anything. Launch detached:
#   systemd-run --user --unit=v41-lever2 --working-directory=$HOME/deepseek-v4.1-flash-reap-thor bash -c "exec ops/levers/l2_chain.sh < /dev/null"
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; L=$R/ops/logs/l2_build.log
cd $R
while :; do
  grep -q "^\[l2-build\] [^ ]* done$" $L && exec ops/levers/l2_run.sh
  if grep -q "\[l2-build\] .* STOP" $L || ! systemctl --user is-active -q v41-l2-build; then
    sleep 5; grep -q "^\[l2-build\] [^ ]* done$" $L && exec ops/levers/l2_run.sh
    echo "[lever2] $(date -Is) STOP: build did not finish (see ops/logs/l2_build.log)" >> $R/ops/logs/lever2.log; exit 1
  fi
  sleep 30
done
