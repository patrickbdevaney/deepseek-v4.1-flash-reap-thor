#!/usr/bin/env bash
# Lever 3b standard SCREEN (registered SPRINT_LOG before 3b data): arm definition + scoring driver.
#   ARM L3B = KU312 + $W/lever3b/cand (a-l3-gains.safetensors BF16 gains + a-l3b-router.safetensors router override,
#             built on CPU by ops/levers/l3b_train.py candidate from $W/lever3b/train/best.*) + GPTQ NVFP4 overlay,
#             engine v41_decode (~/v41-s5), keep-set KU312's.
#   CONTROL U312g cached at $W/lever2/ab/<panel>/U312g/metrics. Rows: the 12 gguf_validate rows (2 per panel).
#   One gpuq job per panel (ops/s5/s5_g3.py kl, the lever 2 A/B scorer) -> $W/lever3b/ab/<panel>/L3B; CPU report
#   ops/levers/l3b_screen.py -> $W/lever3b/screen.json. Resumable (scored rows are skipped by s5_g3).
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; V=/home/patrickd/v41-s5; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/l3b_screen.log
PY="$R/.venv/bin/python -I"
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108 V41_BIN=$V/cuda/build/v41_decode V41_SRC=$W/fa/src_mirror
OV=$W/thor/overlay_nvfp4_gptq; CAND=$W/lever3b/cand
cd $R
log() { echo "[l3b-screen] $(date -Is) $*" | tee -a $LOG; }
[ -s $W/lever3b/train/result.json ] || { log "STOP: no 3b training result"; exit 1; }
if [ ! -s $CAND/thor.json ]; then
  systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/levers/l3b_train.py candidate --out $CAND >> $LOG 2>&1 \
    || { log "STOP: candidate build"; exit 1; }
  $PY ops/levers/l3_candidate.py check --out $CAND >> $LOG 2>&1 || { log "STOP: candidate check"; exit 1; }
fi
log "start (bin md5 $(md5sum $V41_BIN | cut -c1-12))"
for p in dsml50k full_a full_b full_d full_e old_confirm; do
  rows=$($PY -c "
import sys; sys.path.insert(0, 'ops/gguf'); import validate as V
print(','.join(str(r) for q, r in V.row_set() if q == '$p'))")
  [ -n "$rows" ] || { log "STOP: no rows for $p"; exit 1; }
  log "kl L3B $p rows $rows"
  V41_G3_OVERLAY=$OV V41_G3_PANEL=$p V41_G3_OUT=$W/lever3b/ab/$p V41_G3_ROWS=$rows ops/zenith/gpuq.sh l3b-screen-$p \
    $PY $V/ops/s5/s5_g3.py kl L3B $CAND $CAND/keepset.json >> $LOG 2>&1 || { log "STOP kl $p"; exit 1; }
done
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/levers/l3b_screen.py report >> $LOG 2>&1 || { log "STOP report"; exit 1; }
log "done: $(python3 -c "import json; print(json.load(open('$W/lever3b/screen.json'))['verdict'])")"
