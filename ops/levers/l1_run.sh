#!/usr/bin/env bash
# Lever 1 driver (docs/levers/LEVER1_GPTQ_OVERLAY.md, gate registered 2026-12-02 19:09):
#   capture + GPTQ, one gpuq job per layer (resumable) -> finish (CPU) -> A/B per panel, control then lever, on every
#   S10 L1 held-out row -> 8k AR speed, control then lever -> report. Launch detached:
#   systemd-run --user --unit=v41-lever1 --working-directory=$HOME/deepseek-v4.1-flash-reap-thor bash -c "exec ops/levers/l1_run.sh < /dev/null"
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; V=/home/patrickd/v41-s5; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/lever1.log
PY="$R/.venv/bin/python -I"
export GPUQ_MIN_GIB=108 V41_BIN=$V/cuda/build/v41_decode V41_SRC=$W/fa/src_mirror
log() { echo "[lever1] $(date -Is) $*" >> $LOG; }
# torch replay leaves a CUDA driver pool that keeps MemAvailable below GPUQ_MIN_GIB until caches drop (tick 97, L1 waited);
# gpuq drops caches only AFTER its wait, so drop them before queueing (the one permitted sudo).
dropc() { echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true; }
cd $R
log "start (bin md5 $(md5sum $V41_BIN | cut -c1-12))"
for L in $(seq 0 39); do
  [ -f $W/thor/overlay_nvfp4_gptq/L$(printf %02d $L).safetensors ] && grep -q "\"teacher/L$L\"" $W/lever1/run/ledger.json 2>/dev/null && continue
  log "layer $L"
  dropc; ops/zenith/gpuq.sh lever1-L$L $PY ops/levers/l1_gptq_overlay.py layer $L >> $LOG 2>&1 || { log "STOP layer $L"; exit 1; }
done
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/levers/l1_gptq_overlay.py finish >> $LOG 2>&1 || { log "STOP finish"; exit 1; }
log "overlay built; A/B"
for p in dsml50k old_confirm full_a full_b full_d full_e; do
  rows=$($PY $V/ops/s5/s10_l1.py rows $p 2>/dev/null); [ -n "$rows" ] || continue
  for arm in "U312c $W/thor/overlay_nvfp4" "U312g $W/thor/overlay_nvfp4_gptq"; do
    set -- $arm
    log "kl $1 $p"
    dropc; V41_G3_OVERLAY=$2 V41_G3_PANEL=$p V41_G3_OUT=$W/lever1/ab/$p V41_G3_ROWS=$rows ops/zenith/gpuq.sh lever1-$1-$p \
      $PY $V/ops/s5/s5_g3.py kl $1 $W/thor/KU312 $W/thor/KU312/keepset.json >> $LOG 2>&1 || { log "STOP kl $1 $p"; exit 1; }
  done
done
I8=ops/logs/s0/ids/ids_8192.txt
for arm in "KU312L1c_c8k_ar $W/thor/overlay_nvfp4" "KU312L1g_c8k_ar $W/thor/overlay_nvfp4_gptq"; do
  set -- $arm
  [ -f ops/logs/fa/bench/$1.json ] && continue
  log "speed $1"
  dropc; ops/zenith/gpuq.sh lever1-$1 ops/fa/fa_arm.sh $1 $W/thor/KU312 $W/thor/KU312/keepset.json 524288 $I8 256 3 "V41_SFX=0 DSV4_NVFP4_OVERLAY=$2" "" >> $LOG 2>&1 || { log "STOP speed $1"; exit 1; }
done
cd $V && systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY $R/ops/levers/l1_report.py >> $LOG 2>&1 || { log "STOP report"; exit 1; }
log "done"
