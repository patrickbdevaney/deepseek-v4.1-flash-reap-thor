#!/usr/bin/env bash
# Wave C2a lazy-fill KL screen: chain DRIVER (bash ops/levers/c2a_lazy.sh; registered SPRINT_LOG 2026-12-08 before data).
# A REPORTED lever screen, not a release gate. Runs after Gate 0 (needs its report + per-row U312r/U384r metrics).
#   CPU  gatecheck: Gate 0 decision build_wave_c=false -> SKIP (exit 0, no GPU); Gate 0 outputs missing -> STOP
#   CPU  selftest (CUDA_VISIBLE_DEVICES="")
#   GPU  one gpuq job: c2a_lazy.py all = 1-row pilot (cov_d r0: k0 control + U312L-k8 + U312L-k16 + P384L + P384L-C154
#        + P384L-C62) -> measured estimate for the 5 arms -> STOP if P0 fails or the estimate > 14 GPU-h (C2A_OVER_CAP_OK=1
#        overrides after a decision) -> full run (resumable: rerun). Disk: 5 arm streams, largest group ~19.2 GiB -> needs
#        ~83 GiB NVMe free. P384L-C154 (40% cache, 12-08b) and P384L-C62 (16% cache, 12-08c) are REPORTED ONLY.
#   Rule (amendment 12-08): GO wave C2 iff max(closure(U312L-k16), closure(P384L)) >= 0.5 with that arm's CI lo > 0.
#   CPU  report -> $W/c2a/report.json + docs/levers/C2A_RESULT.md
# Log: ops/logs/c2a_lazy.log. Progress marker: ops/progress/state/c2a_lazy.json.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/c2a_lazy.log
PY="$R/.venv/bin/python -I"
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
cd $R
log() { echo "[c2a] $(date -Is) $*" | tee -a $LOG; }
state() { $PY -c "import json,sys; p='ops/progress/state/c2a_lazy.json'; import os; d=json.load(open(p)) if os.path.exists(p) else {}; d.update(json.loads(sys.argv[1])); json.dump(d, open(p,'w'), indent=1)" "$1"; }
cpu() { systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env CUDA_VISIBLE_DEVICES= $PY "$@"; }
cpu ops/levers/c2a_lazy.py gatecheck >> $LOG 2>&1
rc=$?
if [ $rc -eq 10 ]; then
  log "SKIP: Gate 0 registered decision build_wave_c=false (no U384 headroom); no GPU work"
  cpu ops/levers/c2a_lazy.py report >> $LOG 2>&1
  state "{\"started\": \"$(date -Is)\", \"done\": \"$(date -Is)\", \"skip\": true, \"frac\": 1.0, \"note\": \"SKIP: Gate 0 build_wave_c=false\"}"
  exit 0
elif [ $rc -ne 0 ]; then
  log "STOP: gatecheck rc=$rc (Gate 0 report/decision/per-row metrics missing; see log line above)"
  state "{\"note\": \"STOP gatecheck rc=$rc: Gate 0 outputs missing\"}"
  exit 1
fi
cpu ops/levers/c2a_lazy.py selftest >> $LOG 2>&1 || { log "STOP: selftest failed"; exit 1; }
log "preconditions OK; queueing (NVMe free $(df -BG --output=avail $W | tail -1))"
state "{\"started\": \"$(date -Is)\", \"done\": null, \"skip\": false, \"note\": \"gpuq c2a-lazy: pilot then full run\"}"
ops/zenith/gpuq.sh c2a-lazy $PY ops/levers/c2a_lazy.py all >> $LOG 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  log "gpu step rc=$rc (pilot STOP rules or crash; see $W/c2a/pilot.json; resumable)"
  state "{\"note\": \"gpu step rc=$rc, see ops/logs/c2a_lazy.log\"}"
  exit $rc
fi
cpu ops/levers/c2a_lazy.py report >> $LOG 2>&1 || { log "STOP report"; exit 1; }
state "{\"done\": \"$(date -Is)\", \"frac\": 1.0, \"note\": \"report: \$W/c2a/report.json, docs/levers/C2A_RESULT.md\"}"
log "done"
