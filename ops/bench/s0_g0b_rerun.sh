#!/usr/bin/env bash
# Runbook item 8: rerun the G0b 0.25 GB/s outlier (p95 40.5 ms on 11-23) x3, bracketed by 0 and 0.5 GB/s controls.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
W=$HOME/models/v41-work; O=ops/logs/s0; E=$W/engram_rows
WF=$(ls $W/thor/A192/layer-*.safetensors)
IDS=$O/ids/ids_200000.txt; LAT=$O/s0_engram_lat
echo "[g0br] start $(date -Is)"
$LAT $E $IDS 180 40000 engram_rr_0GBps
for r in 0.25a 0.25b 0.25c 0.5; do
  python3 -I ops/bench/s0_nvme.py stream 186 ${r%[abc]} 4 $WF &
  sp=$!; sleep 3
  $LAT $E $IDS 180 40000 engram_rr_${r}GBps
  wait $sp
done
echo "[g0br] done $(date -Is)"
