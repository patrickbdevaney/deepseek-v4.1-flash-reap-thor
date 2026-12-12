#!/usr/bin/env bash
# GPU-chain queue item (12-08 23:2x, owner: "start the gguf fix on the moe kernel now"). Sits BEFORE gguf_park so the
# fixed-kernel re-validation reads the GGUF from NVMe (the Seagate reads at 5-16 MB/s). Waits up to FIX_WAIT_H (6 h)
# for $W/gguf/fix/READY (written by the fix builder once the patch is committed on the fork and
# ops/gguf/fix_check_gpu.sh exists), then runs that driver (its own gpuq jobs). Timeout -> log SKIP, exit 0, and the
# chain continues with gguf_park (re-validation then has to load from the Seagate or wait for a copy back).
# Never edit this file while it runs; the builder edits only fix_check_gpu.sh (read when the wait ends).
set -uo pipefail
R=$HOME/deepseek-v4.1-flash-reap-thor; W=$HOME/models/v41-work; LOG=$R/ops/logs/gguf_fix.log
FIX_WAIT_H=${FIX_WAIT_H:-6}
say() { echo "[gguf-fix] $(date -Is) $*" >> $LOG; }
say "waiting up to ${FIX_WAIT_H} h for $W/gguf/fix/READY (GPU idle meanwhile; gguf_park held behind this item)"
end=$(( $(date +%s) + FIX_WAIT_H * 3600 ))
while [ ! -e $W/gguf/fix/READY ] && [ $(date +%s) -lt $end ] && [ ! -e $W/gpu_chain/STOP ]; do sleep 60; done
if [ ! -e $W/gguf/fix/READY ]; then say "SKIP: no READY within ${FIX_WAIT_H} h (or STOP); chain continues"; exit 0; fi
[ -f $R/ops/gguf/fix_check_gpu.sh ] || { say "STOP: READY but ops/gguf/fix_check_gpu.sh missing"; exit 1; }
say "READY: running ops/gguf/fix_check_gpu.sh"
bash $R/ops/gguf/fix_check_gpu.sh >> $LOG 2>&1; rc=$?
say "done rc=$rc"
exit $rc
