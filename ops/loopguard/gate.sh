#!/usr/bin/env bash
# Lever A1 gate driver (REGISTERED docs/SPRINT_LOG.md 2026-12-07, "A1 GATE"). Queued by the supervisor in the GPU
# order of ops/supervisor/STATE.md (after h2h-ista); run it detached, e.g.
#   systemd-run --user --unit=v41-a1-gate --working-directory=$R -p StandardOutput=append:$R/ops/logs/a1_gate.log \
#     -p StandardError=append:$R/ops/logs/a1_gate.log bash ops/loopguard/gate.sh
# Steps: (0) frozen-code check -> (1) CPU: frozen detector over the cached U312g.l2 rows -> fired list + controls
# -> (2) ONE gpuq job ops/loopguard/gate_arm.sh (v41_server as the U312g.l2 run + loopguard proxy; controls first,
# STOP on control FAIL; then only the fired items) -> (3) kernelbench heavy rescore (server down, gpuq)
# -> (4) CPU report docs/A1_GATE.md + $G/report.json (verdict rule = the registration).
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/a1_gate.log
G=$W/loopguard/gate; PY=$R/.venv/bin/python
FROZEN=7ae59bd98071c28e68364b6d1b742813293d5fd5          # git commit that froze detector.py + proxy.py (the registered arm)
log() { echo "[a1-gate] $(date -Is) $*" >> $LOG; }
cd $R
mkdir -p $G
git diff --quiet $FROZEN -- ops/loopguard/detector.py ops/loopguard/proxy.py \
  || { log "STOP: ops/loopguard/{detector,proxy}.py differ from the frozen commit $FROZEN"; exit 1; }
log "start (frozen $FROZEN, HEAD $(git rev-parse --short HEAD))"
if [ ! -s $G/fired.json ]; then
  systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY -I ops/loopguard/replay.py --arm U312g --frozen \
    --json $G/replay_U312g.json --fired-list $G/fired.json --out $G/replay_U312g.md >> $LOG 2>&1 \
    || { log "STOP: replay failed"; exit 1; }
  $PY -I ops/loopguard/gate_check.py controls $G/replay_U312g.json $G/controls.json >> $LOG 2>&1 \
    || { log "STOP: controls failed"; exit 1; }
fi
log "fired $(python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1]))["fired"]; print({k: len(v) for k, v in d.items() if v})' $G/fired.json)"
export GPUQ_MIN_GIB=108
ops/zenith/gpuq.sh a1-gate ops/loopguard/gate_arm.sh $G >> $LOG 2>&1; rc=$?
[ $rc -eq 3 ] && { log "STOP: control FAIL -> gate INVALID (registered); see $G/ctrl.json"; exit 3; }
[ $rc -eq 0 ] || { log "STOP: a1-gate rc=$rc"; exit 1; }
KB=$W/eval_results/A1g.l2/mlsys.kernelbench_l1
if [ -s $KB.jsonl ] && [ ! -s $KB.rescored.jsonl ]; then
  ops/zenith/gpuq.sh a1-rescore $PY -I ops/eval/run.py rescore $KB.jsonl >> $LOG 2>&1 || { log "STOP: kernelbench rescore"; exit 1; }
fi
$PY -I ops/loopguard/gate_check.py report $W/eval_results/A1g.l2 $W/eval_results/U312g.l2 $G/replay_U312g.json \
  $G/proxy.jsonl $R/docs/A1_GATE.md > $G/report.json 2>> $LOG || { log "STOP: report failed"; exit 1; }
log "VERDICT $(python3 -I -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["verdict"]))' $G/report.json)"
