#!/bin/bash
# Lever 2 prerequisite (owner 12-03 13:45): measure the resident footprint at 200k context on the CURRENT engine with
# the released GPTQ overlay, AR then spec K=3, seqmax 524288 (as the 11-26 S0/FA 200k runs; conservative vs a 262144
# deploy). fa_arm.sh logs min MemAvailable (1 s samples) + engine state. Launch detached:
#   systemd-run --user --unit=v41-l2-mem --working-directory=$PWD bash -c "exec ops/levers/l2_mem200k.sh < /dev/null"
set -u
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/l2_mem200k.log
cd $R
export GPUQ_MIN_GIB=108 V41_BIN=/home/patrickd/v41-s5/cuda/build/v41_decode
log() { echo "[l2-mem] $(date -Is) $*" >> $LOG; }
dropc() { echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true; }
OV=$W/thor/overlay_nvfp4_gptq; I=ops/logs/s0/ids/ids_200000.txt
log start
dropc; ops/zenith/gpuq.sh l2mem-ar ops/fa/fa_arm.sh KU312L1g_c200k_ar $W/thor/KU312 $W/thor/KU312/keepset.json 524288 $I 256 3 "V41_SFX=0 DSV4_NVFP4_OVERLAY=$OV" "" >> $LOG 2>&1 || { log "STOP ar"; exit 1; }
dropc; ops/zenith/gpuq.sh l2mem-spec ops/fa/fa_arm.sh KU312L1g_c200k_spec $W/thor/KU312 $W/thor/KU312/keepset.json 524288 $I 256 3 "DSV4_NVFP4_OVERLAY=$OV" "--spec 3" >> $LOG 2>&1 || { log "STOP spec"; exit 1; }
log done
