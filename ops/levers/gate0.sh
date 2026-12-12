#!/usr/bin/env bash
# Wave B1 Gate 0 (U384 oracle) + A5 TempQuant: chain DRIVER (bash ops/levers/gate0.sh; registered SPRINT_LOG before data).
#   CPU  wait for the tail build (v41-g0-tail) + stream prep (v41-g0-prep), check both
#   GPU  one gpuq job: gate0.py all = 1-row pilot (cov_d r0, both arms) -> measured estimate -> STOP if P0 fails or the
#        estimate > 12 GPU-h (G0_OVER_CAP_OK=1 overrides after a decision) -> full run (resumable: rerun this script)
#   CPU  report (validity, gap, decision, TempQuant) -> $W/gate0/report.json + docs/levers/GATE0_RESULT.md
# Log: ops/logs/gate0.log. Progress marker: ops/progress/state/gate0.json.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/gate0.log
PY="$R/.venv/bin/python -I"
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
cd $R
log() { echo "[gate0] $(date -Is) $*" | tee -a $LOG; }
state() { $PY -c "import json,sys; p='ops/progress/state/gate0.json'; import os; d=json.load(open(p)) if os.path.exists(p) else {}; d.update(json.loads(sys.argv[1])); json.dump(d, open(p,'w'), indent=1)" "$1"; }
while systemctl --user is-active -q v41-g0-tail; do sleep 60; done
$PY ops/levers/g0_tail.py check >> $LOG 2>&1 || { log "STOP: tail incomplete (rerun: systemd-run --user --unit=v41-g0-tail ... g0_tail.py build)"; exit 1; }
# INTERACTIVE FIX 12-07 15:10: g0_prep's Engram re-gather (s03_saliency unit engram) runs on CUDA, so it must go
# through gpuq. Run outside gpuq beside l3-train, it caused Xid 109 (CTX SWITCH TIMEOUT) and killed lever 3 training.
if ! $PY ops/levers/g0_prep.py status > /dev/null 2>&1; then
  log "stream prep incomplete -> gpuq g0-prep"
  GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh g0-prep $PY ops/levers/g0_prep.py all >> $LOG 2>&1
  $PY ops/levers/g0_prep.py status > /dev/null 2>&1 || { log "STOP: stream prep incomplete after gpuq g0-prep"; exit 1; }
fi
log "preconditions OK; queueing (NVMe free $(df -BG --output=avail $W | tail -1))"
state "{\"started\": \"$(date -Is)\", \"done\": null, \"skip\": false, \"note\": \"gpuq gate0: pilot then full run\"}"
ops/zenith/gpuq.sh gate0 $PY ops/levers/gate0.py all >> $LOG 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  log "gpu step rc=$rc (pilot STOP rules or crash; see $W/gate0/pilot.json; resumable)"
  state "{\"note\": \"gpu step rc=$rc, see ops/logs/gate0.log\"}"
  exit $rc
fi
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/levers/gate0.py report >> $LOG 2>&1 || { log "STOP report"; exit 1; }
state "{\"done\": \"$(date -Is)\", \"frac\": 1.0, \"note\": \"report: \$W/gate0/report.json, docs/levers/GATE0_RESULT.md\"}"
log "done"
