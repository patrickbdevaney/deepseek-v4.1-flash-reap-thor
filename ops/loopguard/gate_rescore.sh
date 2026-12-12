#!/usr/bin/env bash
# A1 gate completion step (tick 202, 2026-12-08). NOT a gate change: the registered rule (gate_check.py report) is
# unchanged and still marks the verdict INCOMPLETE while any fired arm row is pending.
# Why: while gate_arm.sh's v41_server was up, the light verifier refused at MemAvailable ~2 GiB, so A1g.l2 Rust
# (the PRIMARY suite) ended with 27/28 rows pending (same failure as L3c, see ops/levers/l3_rust_rescore.sh).
# Steps: for every A1g.l2 suite file with pending rows and no .rescored.jsonl yet, run `run.py rescore` inside the gpuq
# lane with no model process up (rescores pending rows only), then re-run the registered report
# (gate_check.py report reads .rescored.jsonl when present) and log the VERDICT.
# Queued in $W/gpu_chain/queue.txt right after ops/loopguard/gate.sh. Log: ops/logs/a1_gate.log.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/a1_gate.log
G=$W/loopguard/gate; PY=$R/.venv/bin/python; A=$W/eval_results/A1g.l2
log() { echo "[a1-rescore] $(date -Is) $*" >> $LOG; }
cd $R
export GPUQ_MIN_GIB=108
[ -d $A ] || { log "STOP: $A missing (gate.sh did not run the arm)"; exit 1; }
log start
for f in $A/*.jsonl; do
  case $f in *.rescored.jsonl) continue;; esac
  [ -s ${f%.jsonl}.rescored.jsonl ] && { log "skip $(basename $f): already rescored"; continue; }
  np=$(python3 -I -c '
import json, sys
n = 0
for l in open(sys.argv[1]):
    l = l.strip()
    if not l: continue
    r = json.loads(l)
    if r.get("type") == "header": n = 0
    elif r.get("type") == "item" and (r.get("result") or {}).get("pass") is None: n += 1
print(n)' $f)
  [ "$np" -gt 0 ] || continue
  log "rescore $(basename $f): $np pending"
  ops/zenith/gpuq.sh a1-rescore-$(basename ${f%.jsonl}) $PY -I ops/eval/run.py rescore $f >> $LOG 2>&1 \
    || { log "STOP: rescore $(basename $f)"; exit 1; }
done
$PY -I ops/loopguard/gate_check.py report $A $W/eval_results/U312g.l2 $G/replay_U312g.json \
  $G/proxy.jsonl $R/docs/A1_GATE.md > $G/report.json 2>> $LOG || { log "STOP: report failed"; exit 1; }
log "VERDICT $(python3 -I -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["verdict"]))' $G/report.json)"
