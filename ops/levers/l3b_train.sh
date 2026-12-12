#!/usr/bin/env bash
# Lever 3b (wave B2) chain DRIVER: router KD + noaux bias, joint with the norm gains (registered SPRINT_LOG before data).
#   precondition (CPU): lever 3 training finished ($W/lever3/train/result.json + best.safetensors), l3op teacher STATUS
#   GPU  one gpuq job: ops/levers/l3b_train.py train (12 h cap inside; early stop on held-in KL; resumable from
#        $W/lever3b/train/state.json: rerun this script after a crash). L3B_MICRO (default 8192) / L3B_C (default 2)
#        are operational memory settings (logged), not registered quality parameters.
#   then the registered screen: bash ops/levers/l3b_screen.sh
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/l3b_train.log
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
export V41_S1=l3op V41_SRC=$W/lever3/src_nonrouted
cd $R
log() { echo "[l3b-train] $(date -Is) $*" | tee -a $LOG; }
state() { .venv/bin/python -I -c "import json,sys,os; p='ops/progress/state/l3b.json'; d=json.load(open(p)) if os.path.exists(p) else {}; d.update(json.loads(sys.argv[1])); json.dump(d, open(p,'w'), indent=1)" "$1"; }
systemctl --user is-active -q v41-l3-train && { log "STOP: lever 3 training still running"; exit 1; }
[ -s $W/lever3/train/result.json ] && [ -s $W/lever3/train/best.safetensors ] || { log "STOP: lever 3 training not finished"; exit 1; }
grep -q " l3op s03_rc=0 validation_rc=0" $W/s1/STATUS || { log "STOP: no passing l3op teacher STATUS line"; exit 1; }
if [ ! -s $W/lever3b/train/result.json ]; then
  log "preconditions OK; queueing (micro ${L3B_MICRO:-8192}, c ${L3B_C:-2})"
  state "{\"started\": \"$(date -Is)\", \"done\": null, \"skip\": false, \"est_h\": [8, 13], \"note\": \"training (12 h cap) then screen\"}"
  ops/zenith/gpuq.sh l3b-train .venv/bin/python -I ops/levers/l3b_train.py train --micro-tokens ${L3B_MICRO:-8192} --c ${L3B_C:-2} >> $LOG 2>&1
  rc=$?
  [ $rc -eq 0 ] || { log "train rc=$rc (resumable: rerun)"; state "{\"note\": \"train rc=$rc\"}"; exit $rc; }
fi
bash ops/levers/l3b_screen.sh || { log "screen failed"; exit 1; }
state "{\"done\": \"$(date -Is)\", \"frac\": 1.0, \"note\": \"screen: \$W/lever3b/screen.json\"}"
log "done"
