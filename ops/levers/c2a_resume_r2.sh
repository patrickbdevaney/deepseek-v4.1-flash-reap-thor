#!/usr/bin/env bash
# GPU-chain item (owner 2026-12-11 16:5x): C2a re-run after the 14:50 disk STOP (c2a_resume.sh is already in done.txt).
# Waits (up to 12 h, no GPU held) until NVMe has >= 85 GiB free -- the supervisor parks lever3 / G1M to the Seagate
# meanwhile (STATE.md owner decision 16:5x) -- then runs the unchanged registered C2a driver.
W=/home/patrickd/models/v41-work; LOG=/home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/c2a_lazy.log
say(){ echo "[c2a-r2] $(date -Is) $*" | tee -a "$LOG"; }
end=$((SECONDS+12*3600)); last=0
while :; do
  f=$(df -BG --output=avail $W | tail -1 | tr -dc 0-9)
  [ "$f" -ge 85 ] && break
  [ $SECONDS -lt $end ] || { say "STOP: NVMe still ${f} GiB free after 12 h (needs 85); free space and re-queue"; exit 1; }
  [ $((SECONDS-last)) -ge 1800 ] && { say "waiting for NVMe room: ${f} GiB free, need 85"; last=$SECONDS; }
  sleep 120
done
say "NVMe ${f} GiB free: starting C2a"
exec bash /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/levers/c2a_lazy.sh
