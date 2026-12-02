#!/usr/bin/env bash
# S6b: 3 rounds of {engine masked-pick telemetry on 9 calibration rows (S1 full_c..e) -> bias update}. Then the final
# sidecar is /home/patrickd/models/v41-work/s6/it3/s6.json, evaluated per docs/S6_PLAN.md.
set -uo pipefail
export GPUQ_MIN_GIB=108 DSV4_NVFP4_OVERLAY=/home/patrickd/models/v41-work/thor/overlay_nvfp4 V41_SFX=0
BIN=/home/patrickd/v41-s5/cuda/build/v41_decode; S=/home/patrickd/models/v41-work/s6; B=/home/patrickd/models/v41-work/thor/KU312
cd /home/patrickd/deepseek-v4.1-flash-reap-thor
log() { echo "[s6b] $(date -Is) $*" >> ops/logs/s6.log; }
# fixed target: UNMASKED picks, no sidecar, same rows (s6.py fit reads $S/tele_base)
mkdir -p $S/tele_base
for k in 0 1 2 3 4 5 6 7 8; do
  [ -s $S/tele_base/tele_$k.bin ] && continue
  ops/zenith/gpuq.sh s6u-$k env V41_ROUTE_TELE=9000 V41_ROUTE_TELE_OUT=$S/tele_base/tele_$k.bin     $BIN --ckpt $B --keepset $B/keepset.json --engram /home/patrickd/models/v41-work/engram_rows --seqmax 16384 --ids-file $S/cal/cal$k.txt --n 1 > $S/tele_base/run_$k.log 2>&1     || { log "STOP base telemetry row $k"; exit 1; }
done
prev=-
for it in 0 1 2; do
  D=$S/tele_it$it; mkdir -p $D
  for k in 0 1 2 3 4 5 6 7 8; do
    [ -s $D/tele_$k.bin ] && continue
    sc=""; [ "$prev" != - ] && sc="V41_S6_SIDECAR=$prev"
    ops/zenith/gpuq.sh s6t-$it-$k env $sc V41_ROUTE_TELE=9000 V41_ROUTE_TELE_MASKED=1 V41_ROUTE_TELE_OUT=$D/tele_$k.bin       $BIN --ckpt $B --keepset $B/keepset.json --engram /home/patrickd/models/v41-work/engram_rows --seqmax 16384 --ids-file $S/cal/cal$k.txt --n 1 > $D/run_$k.log 2>&1       || { log "STOP telemetry it$it row $k"; exit 1; }
  done
  systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 /home/patrickd/deepseek-v4.1-flash-reap-thor/.venv/bin/python -I /home/patrickd/v41-s5/ops/s5/s6.py fit $D $prev $S/it$((it+1)) >> ops/logs/s6.log 2>&1 || { log "STOP fit it$it"; exit 1; }
  prev=$S/it$((it+1))
done
log "fit done: $prev"
