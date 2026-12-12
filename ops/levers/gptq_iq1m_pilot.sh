#!/usr/bin/env bash
# GPTQ-IQ1M pilot, step 2 (REGISTERED docs/SPRINT_LOG.md 2026-12-07 "B3 GPTQ-IQ1M PILOT"): GPTQ-IQ1M of layer
# $GPTQ1M_LAYER's IQ1_M pool (GPU), held-out reconstruction vs U312 RTN, swapped build, 2-row engine kl32 vs the cached
# U312g rows, then the CPU verdict ($D/pilot_verdict.json). Needs gptq_iq1m_hessian.sh first. Queue line:
#   bash /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/levers/gptq_iq1m_pilot.sh
set -uo pipefail
source "$(dirname "$0")/gptq_iq1m_common.sh"
cd $R
[ -f $D/hessian.json ] || { log "STOP: $D/hessian.json missing (run gptq_iq1m_hessian.sh)"; exit 1; }
need_selftest; need_bin
if [ ! -f $D/pilot.json ]; then
  log "pilot L$L start"
  gq gptq1m-pilot-L$L $PY ops/levers/gptq_iq1m.py pilot --layer $L >> $LOG 2>&1 || { log "STOP: pilot L$L failed"; exit 1; }
fi
engine_kl G$L $D/build $D/ab dsml50k:0 full_a:10
env CUDA_VISIBLE_DEVICES= $PY ops/levers/gptq_iq1m.py report pilot --layer $L >> $LOG 2>&1 || { log "STOP: report failed"; exit 1; }
log "pilot L$L verdict $($PY -c "import json; print(json.load(open('$D/pilot_verdict.json'))['verdict'])")"
