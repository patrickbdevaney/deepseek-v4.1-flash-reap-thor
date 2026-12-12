#!/bin/bash
# Lever 2b build (registered 2026-12-06 05:58, selection 06:01): 3-layer patch write of plan_2b.json (s5_build write
# --layers 13 14 18 --reuse-from KU312 --emit d2 --iq2 cuda: unchanged experts copied byte for byte, the 3 adds
# quantized to IQ1_M from the MXFP4 source), then ops/levers/l2b_assemble.py (symlinked full build
# $W/lever2/b/KU312_2b, full keepset, byte assertion), then the CPU loader check. The write goes through gpuq
# (one GPU/model job at a time). Launch detached:
#   systemd-run --user --unit=v41-l2b-build --working-directory=$PWD bash -c "exec ops/levers/l2b_build.sh < /dev/null"
set -u
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; V=/home/patrickd/v41-s5
LOG=$R/ops/logs/l2b_build.log; PY=$R/.venv/bin/python; PART=$W/lever2/b/part; OUT=$W/lever2/b/KU312_2b
export GPUQ_MIN_GIB=108
log() { echo "[l2b-build] $(date -Is) $*" >> $LOG; }
LAYERS=$($PY -c "import json;print(' '.join(map(str,json.load(open('$W/lever2/b/plan_2b.info.json'))['changed_layers'])))")
[ "$LAYERS" = "13 14 18" ] || { log "STOP: changed layers '$LAYERS' != registered selection 13 14 18"; exit 1; }
cd $V
log "start plan $(sha256sum $W/lever2/b/plan_2b.json | cut -c1-16) layers $LAYERS part $PART"
$R/ops/zenith/gpuq.sh l2b-build systemd-run --user --scope -p MemoryMax=40G env V41_SRC=$W/fa/src_mirror $PY $V/ops/s5/s5_build.py write \
  --plan $W/lever2/b/plan_2b.json --out $PART --layers $LAYERS --emit d2 --iq2 cuda --workers 12 --reuse-from $W/thor/KU312 >> $LOG 2>&1 \
  || { log "STOP: write failed"; exit 1; }
log "write done; assemble"
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY -I $R/ops/levers/l2b_assemble.py >> $LOG 2>&1 \
  || { log "STOP: assemble failed"; exit 1; }
log "assembled; check"
systemd-run --user --scope -q -p MemoryMax=6G env V41_SRC=$W/fa/src_mirror nice -n 19 $PY -I ops/s5/s5_build.py check \
  --build $OUT --keepset $OUT/keepset.json --sample 2 >> $LOG 2>&1 || { log "STOP: check failed"; exit 1; }
log done
