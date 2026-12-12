#!/usr/bin/env bash
# 460k long-context speed, KU312 + GPTQ overlay, AR then spec K=3 (rerun of weekend_queue step 4, which failed 12-05
# 14:46 rc=134 "no routed experts" because it did not set V41_BIN: fa_arm.sh fell back to the main engine without the
# D2 pool loader). Waits for v41-cov-chain2 (cov teacher + score) to end. Log ops/logs/speed460k.log.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export GPUQ_MIN_GIB=108 V41_BIN=/home/patrickd/v41-s5/cuda/build/v41_decode
W=$HOME/models/v41-work; LOG=ops/logs/speed460k.log
log(){ echo "[speed460k] $(date -Is) $*" | tee -a $LOG; }
log "waiting for v41-cov-chain2 (bin md5 $(md5sum $V41_BIN | cut -c1-12))"
while systemctl --user is-active -q v41-cov-chain2; do sleep 60; done
log "cov-chain2 ended (last: $(tail -1 ops/logs/cov_chain.log))"
OV=$W/thor/overlay_nvfp4_gptq; I=ops/logs/s0/ids/ids_460000.txt
for m in "KU312g_c460k_ar|V41_SFX=0 DSV4_NVFP4_OVERLAY=$OV|" "KU312g_c460k_spec|DSV4_NVFP4_OVERLAY=$OV|--spec 3"; do
  IFS='|' read -r tag envs extra <<< "$m"
  [ -f ops/logs/fa/bench/$tag.json ] && { log "$tag json exists, skip"; continue; }
  FA_TIMEOUT=6h ops/zenith/gpuq.sh sp-$tag ops/fa/fa_arm.sh $tag $W/thor/KU312 $W/thor/KU312/keepset.json 524288 $I 256 1 "$envs" "$extra" >> $LOG 2>&1 \
    && log "speed $tag done" || log "FAIL speed $tag"
done
log "done"
