#!/usr/bin/env bash
# gpuq.sh drops caches only AFTER its MemAvailable floor passes, so cache + the hidden driver pool can stall an idle lane.
# Every 60 s: drop caches only if a gpuq job is waiting, NO process uses the GPU (nvidia-smi, so python jobs count too),
# and MemAvailable is below the 108 GiB floor, on two checks 20 s apart. Never acts while a GPU job runs.
set -u
low() { [ "$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 108 ]; }
idle() { local a; a=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader) || return 1; a=$(printf '%s\n' "$a" | grep -vE 'rustdesk|Xorg|gnome-shell|nautilus' | grep -v '^$'); [ -z "$a" ]; }   # desktop apps (RustDesk registers as compute) do not count
waiting() { ps -eo args | grep -q '^bash .*[g]puq\.sh '; }
while :; do
  if waiting && low && idle; then
    sleep 20
    if waiting && low && idle; then
      b=$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo)
      sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
      echo "$(date -Is) idle lane: $b -> $(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
    fi
  fi
  sleep 60
done
