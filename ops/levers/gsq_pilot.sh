#!/usr/bin/env bash
# gsq_pilot (REGISTERED docs/SPRINT_LOG.md 2026-12-07 "GSQ_PILOT"): GSQ-style learned IQ1_M rounding of one full layer
# ($GPTQ1M_LAYER, all its GPTQ'd IQ1_M experts x 3 projections) initialised from the GPTQ-IQ1M pilot codes, timed on
# Thor; held-out reconstruction + 2-row engine kl32 vs the GPTQ-IQ1M layer; decision in $D/gsq_verdict.json.
# Runs whatever the GPTQ pilot verdict was (it measures). Needs gptq_iq1m_pilot.sh's pilot.json. Queue line:
#   bash /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/levers/gsq_pilot.sh
set -uo pipefail
source "$(dirname "$0")/gptq_iq1m_common.sh"
cd $R
[ -f $D/pilot.json ] || { log "STOP: $D/pilot.json missing (run gptq_iq1m_pilot.sh)"; exit 1; }
need_selftest; need_bin
if [ ! -f $D/gsq/gsq.json ]; then
  log "gsq L$L start"
  gq gsq-pilot-L$L $PY ops/levers/gptq_iq1m.py gsq --layer $L >> $LOG 2>&1 || { log "STOP: gsq L$L failed"; exit 1; }
fi
engine_kl G$L $D/build $D/ab dsml50k:0 full_a:10
engine_kl S$L $D/gsq/build $D/ab dsml50k:0 full_a:10
env CUDA_VISIBLE_DEVICES= $PY ops/levers/gptq_iq1m.py report gsq --layer $L >> $LOG 2>&1 || { log "STOP: report failed"; exit 1; }
log "gsq L$L decision $($PY -c "import json; print(json.load(open('$D/gsq_verdict.json'))['decision'])")"
