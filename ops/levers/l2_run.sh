#!/usr/bin/env bash
# Lever 2 arm 2a A/B driver (docs/levers/LEVER2_PLAN.md, gate registered 2026-12-03 16:55 before data). Needs
# v41-l2-build done ("[l2-build] ... done" in ops/logs/l2_build.log). A/B per panel, control then lever, on every S10 L1
# held-out row -> 8k AR speed, control then lever -> report. Same machinery as ops/levers/l1_run.sh. Launch detached:
#   systemd-run --user --unit=v41-lever2 --working-directory=$HOME/deepseek-v4.1-flash-reap-thor bash -c "exec ops/levers/l2_run.sh < /dev/null"
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; V=/home/patrickd/v41-s5; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/lever2.log
PY="$R/.venv/bin/python -I"
export GPUQ_MIN_GIB=108 V41_BIN=$V/cuda/build/v41_decode V41_SRC=$W/fa/src_mirror
log() { echo "[lever2] $(date -Is) $*" >> $LOG; }
dropc() { echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true; }
OV=$W/thor/overlay_nvfp4_gptq; B=$W/lever2/KU312_2a
cd $R
grep -q "^\[l2-build\] [^ ]* done$" ops/logs/l2_build.log || { log "STOP: 2a build not done"; exit 1; }
log "start (bin md5 $(md5sum $V41_BIN | cut -c1-12))"
for p in dsml50k old_confirm full_a full_b full_d full_e; do
  rows=$($PY $V/ops/s5/s10_l1.py rows $p 2>/dev/null); [ -n "$rows" ] || continue
  for arm in "U312g $W/thor/KU312" "U2a $B"; do
    set -- $arm
    log "kl $1 $p"
    dropc; V41_G3_OVERLAY=$OV V41_G3_PANEL=$p V41_G3_OUT=$W/lever2/ab/$p V41_G3_ROWS=$rows ops/zenith/gpuq.sh lever2-$1-$p \
      $PY $V/ops/s5/s5_g3.py kl $1 $2 $2/keepset.json >> $LOG 2>&1 || { log "STOP kl $1 $p"; exit 1; }
  done
done
I8=ops/logs/s0/ids/ids_8192.txt
for arm in "KU312L2c_c8k_ar $W/thor/KU312" "KU312L2a_c8k_ar $B"; do
  set -- $arm
  [ -f ops/logs/fa/bench/$1.json ] && continue
  log "speed $1"
  dropc; FA_TIMEOUT=10h ops/zenith/gpuq.sh lever2-$1 ops/fa/fa_arm.sh $1 $2 $2/keepset.json 524288 $I8 256 3 "V41_SFX=0 DSV4_NVFP4_OVERLAY=$OV" "" >> $LOG 2>&1 || { log "STOP speed $1"; exit 1; }
done
cd $V && systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY $R/ops/levers/l2_report.py >> $LOG 2>&1 || { log "STOP report"; exit 1; }
log "done"
