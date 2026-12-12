#!/usr/bin/env bash
# Sprint event watcher: appends one line per event to ops/logs/alerts.log. Read-only (never kills, frees or queues anything).
# Events: every new gpuq receipt, F-A driver log lines, unit state changes, new STOP in STATUS files, disk < 58 GiB,
# lane idle >= 10 min while a job waits, and no GPU-stage log written for 45 min while a lane job runs.
set -u
cd ~/deepseek-v4.1-flash-reap-thor
W=$HOME/models/v41-work; A=ops/logs/alerts.log; R=ops/logs/gpuq/receipts.tsv
say() { echo "$(date -Is) $*" >> $A; }
n_r=$(wc -l < $R); n_fa=$(wc -l < ops/logs/fa/run_fa.log); n_s1=$(wc -l < $W/s1/STATUS)
declare -A st; idle0=0; idle_said=0; quiet_said=0; disk_said=0
say "watch start"
while :; do
  n=$(wc -l < $R); [ "$n" -gt "$n_r" ] && { while IFS=$'\t' read -r t tag _ rc s _; do say "RECEIPT $tag rc=$rc ${s}s"; done < <(tail -n +$((n_r+1)) $R); n_r=$n; }
  n=$(wc -l < ops/logs/fa/run_fa.log); [ "$n" -gt "$n_fa" ] && { while read -r l; do say "FA ${l:0:180}"; done < <(tail -n +$((n_fa+1)) ops/logs/fa/run_fa.log | grep -v 'waiting for S1'); n_fa=$n; }
  n=$(wc -l < $W/s1/STATUS); [ "$n" -gt "$n_s1" ] && { while read -r l; do say "S1 ${l:0:180}"; done < <(tail -n +$((n_s1+1)) $W/s1/STATUS); n_s1=$n; }
  for u in v41-fa v41-lane-unstick s5-abclean s5-s2smoke dsv41-memguard; do
    s=$(systemctl --user is-active $u 2>/dev/null); [ -n "${st[$u]:-}" ] && [ "${st[$u]}" != "$s" ] && say "UNIT $u ${st[$u]} -> $s"; st[$u]=$s; done
  d=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9)
  if [ "$d" -lt 58 ]; then [ $disk_said = 0 ] && say "DISK ${d} GiB free"; disk_said=1; else disk_said=0; fi
  g=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); w=$(ps -eo args | grep -c '^bash .*[g]puq\.sh ')
  now=$(date +%s)
  if [ -z "$g" ] && [ "$w" -gt 0 ]; then [ $idle0 = 0 ] && idle0=$now
    [ $((now-idle0)) -ge 600 ] && [ $idle_said = 0 ] && { say "STALL lane idle 10 min with $w gpuq process(es)"; idle_said=1; }
  else idle0=0; idle_said=0; fi
  last=$(find $(ls -d ops/logs/*.log | grep -vE '/(alerts|sd_health)[.]log$') ops/logs/fa ops/logs/s1 ops/logs/s2lite.log ops/logs/s5_write.log ops/logs/s5_g3.log $HOME/v41-s5/work-s5 -name '*.log' -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
  if [ -n "$g" ] && [ -n "$last" ] && [ $((now-last)) -ge 2700 ]; then [ $quiet_said = 0 ] && say "QUIET GPU busy but no log written for 45 min"; quiet_said=1; else quiet_said=0; fi
  sleep 30
done
