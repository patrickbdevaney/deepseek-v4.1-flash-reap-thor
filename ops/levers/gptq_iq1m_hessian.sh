#!/usr/bin/env bash
# GPTQ-IQ1M pilot, step 1 (GPU): replay U312g over the POOL384 calibration corpus to layer $GPTQ1M_LAYER (default 17)
# and dump that layer's FFN inputs + top-6 routing (Hessians are built from them by the pilot). Queue line:
#   bash /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/levers/gptq_iq1m_hessian.sh
# Disk: ~21 GiB peak on NVMe (stream 16.8 + dump 4.2), refused below the 60 GiB floor (CPU preflight first).
set -uo pipefail
source "$(dirname "$0")/gptq_iq1m_common.sh"
cd $R
[ -f $D/hessian.json ] && { log "hessian L$L already done"; exit 0; }
need_selftest
env CUDA_VISIBLE_DEVICES= $PY ops/levers/gptq_iq1m.py hessian --layer $L --dry-run >> $LOG 2>&1 || { log "STOP: hessian preflight (disk) failed"; exit 1; }
log "hessian L$L start"
gq gptq1m-hessian-L$L $PY ops/levers/gptq_iq1m.py hessian --layer $L >> $LOG 2>&1 || { log "STOP: hessian L$L failed (resumable: rerun)"; exit 1; }
log "hessian L$L done"
