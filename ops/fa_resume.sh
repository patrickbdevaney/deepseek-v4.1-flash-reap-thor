#!/usr/bin/env bash
# Restart v41-fa ONLY when memguard killed one of its units (a kill line < 15 min old in logs/memguard.log naming ops/fa/)
# and the unit has failed. At most 2 restarts in total; any other failure is left for the coordinator.
set -u
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; n=0
while :; do
  sleep 60
  [ "$(systemctl --user is-active v41-fa)" = failed ] || continue
  [ "$n" -lt 2 ] || continue
  k=$(grep -a 'killing stage' "$R/logs/memguard.log" | grep 'ops/fa/' | tail -1); [ -n "$k" ] || continue
  t=$(date -d "$(echo "$k" | sed -E 's/^\[memguard ([^]]+)\].*/\1/')" +%s 2>/dev/null) || continue
  [ $(( $(date +%s) - t )) -lt 900 ] || continue
  n=$((n+1))
  echo "$(date -Is) v41-fa failed after a memguard kill; restart $n of 2"
  sleep 60
  systemctl --user reset-failed v41-fa
  systemd-run --user --unit=v41-fa --working-directory=$R -p KillMode=process /bin/bash -c "exec ops/fa/run_fa.sh >> ops/logs/fa/run_fa.log 2>&1 < /dev/null"
done
