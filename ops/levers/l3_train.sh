#!/usr/bin/env bash
# Lever 3 training (l3_train segment; REGISTERED SPRINT_LOG 2026-12-07 tick 168). FP-0: waits for v41-l3-teacher (and
# v41-l3-fdcheck), checks the preconditions, then one gpuq job: ops/levers/l3_train_run.py train (resumable: rerun
# the unit after a crash; it continues from $W/lever3/train/state.json). Log: ops/logs/l3_train.log.
# --micro-tokens 16384: operational memory setting (gradient accumulation keeps one Adam step per 65,536 loss tokens);
# revisit from the FD check's measured peak before launch if it allows larger micro-batches.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
export V41_S1=l3op V41_SRC=$HOME/models/v41-work/lever3/src_nonrouted
W=$HOME/models/v41-work
say() { echo "[l3-train] $(date -Is) $*"; }
sleep 30
while systemctl --user is-active -q v41-l3-teacher || systemctl --user is-active -q v41-l3-fdcheck \
  || systemctl --user is-active -q v41-l3-fdfrz; do sleep 60; done
# AMENDMENT 2026-12-07 tick 173: precondition = frozen-selection FD arm PASS. It FAILED (07:13).
# OWNER OVERRIDE 2026-12-07 13:0x (interactive, "L3 TRAIN OK"): train despite both FAILED FD preconditions, on the
# diagnostic fdlayer_attn.json (no located backward defect; bf16 noise). Recorded in $W/lever3/owner_l3_train_ok.json
# + SPRINT_LOG. The registered lever 3 gate is unchanged and decides release.
python3 -I -c "import json,sys; d=json.load(open('$W/lever3/owner_l3_train_ok.json')); sys.exit(0 if d.get('decision')=='L3 TRAIN OK' else 1)" \
  || { say "STOP: no owner L3 TRAIN OK record"; exit 1; }
[ -s $W/lever3/fdlayer_attn.json ] || { say "STOP: no fdlayer_attn.json"; exit 1; }
grep -q " l3op s03_rc=0 validation_rc=0" $W/s1/STATUS || { say "STOP: no passing l3op teacher STATUS line"; exit 1; }
say "preconditions OK; queueing"
ops/zenith/gpuq.sh l3-train .venv/bin/python -I ops/levers/l3_train_run.py train --micro-tokens ${L3_MICRO:-16384}
rc=$?
say "done rc=$rc"
