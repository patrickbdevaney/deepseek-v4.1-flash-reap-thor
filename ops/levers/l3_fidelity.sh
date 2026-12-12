#!/usr/bin/env bash
# Lever 3 Gate-0 checks 1+2 (registered SPRINT_LOG 2026-12-06 tick 150). Waits for the cov_d Engram re-gather
# (v41-l3-engram) to end with both ledger keys done, then one gpuq job: ops/levers/l3_fidelity.py run.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
while systemctl --user is-active -q v41-l3-engram; do sleep 30; done
.venv/bin/python - <<'PY' || { echo "[l3-fid] $(date -Is) STOP: engram re-gather incomplete"; exit 1; }
import json, sys
d = json.load(open('/home/patrickd/models/v41-work/s1/s03_cov_d/s03_ledger.json'))
need = [f"engram/L{L}/{n}" for L in (1, 14) for n in ("vals", "scales")]
sys.exit(0 if all(d.get(k, {}).get("done") for k in need) else 1)
PY
echo "[l3-fid] $(date -Is) engram ok, queueing"
ops/zenith/gpuq.sh l3-fid .venv/bin/python ops/levers/l3_fidelity.py run
rc=$?
echo "[l3-fid] $(date -Is) done rc=$rc"
