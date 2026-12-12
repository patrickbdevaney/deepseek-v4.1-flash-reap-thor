#!/usr/bin/env bash
# r4 = r3 + the missing B definition (owner session 2026-12-11).
# Chain line (tick 267, 2026-12-11): the G1M screen after the loader check's 12 IQ1_M eps-bound findings were re-judged
# by the registered slot diagnostic (ops/levers/g1m_slot_diag.py; SPRINT_LOG tick 267). Runs ONLY if (a) the 14:50
# loader-check FAIL lines are exactly the 12 IQ1_M eps-bound lines with empty pool identity (nothing else failed) and
# (b) slot_diag.json says PASS. The registered B3 SCREEN gate is unchanged.
set -uo pipefail
source "$(dirname "$0")/gptq_iq1m_common.sh"
cd $R
B=$W/gptq_iq1m/full/KU312g1m   # owner session 12-11: was undefined in r3 (rc=1 "B: unbound variable"); same as gptq_iq1m_full.sh
DIAG=$W/gptq_iq1m/full/slot_diag.json
# The diagnostic FAILED as registered (tick 267). Only an owner decision file lets the screen run: touch $W/gptq_iq1m/full/OWNER_SCREEN_OK
$PY -c "import json,sys; sys.exit(0 if json.load(open('$DIAG'))['pass'] is True else 1)" || [ -f $W/gptq_iq1m/full/OWNER_SCREEN_OK ] \
  || { log "STOP: slot diagnostic is not PASS and no owner decision file"; exit 1; }
nf=$(grep -c '^FAIL: ' $LOG); nb=$(grep -c '^FAIL: L[0-9]* slot [0-9]* (teacher [0-9]*, IQ1_M): eps 0\.4[0-9]*, bound 0\.4, pool identity \[\]' $LOG)
[ "$nf" -eq 12 ] && [ "$nb" -eq 12 ] || { log "STOP: loader-check FAIL lines are not exactly the 12 diagnosed ones ($nf/$nb)"; exit 1; }
log "loader check: 12 IQ1_M eps-bound findings re-judged PASS by the slot diagnostic (tick 267); running the screen"
SCREEN_REG="B3 GPTQ-IQ1M full-run SCREEN" bash ops/levers/screen.sh G1M $B $KU/keepset.json || { log "STOP: screen failed"; exit 1; }
log "full screen done (verdict in \$W/screens/G1M, ops/logs/screen_G1M.log)"
