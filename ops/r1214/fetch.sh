#!/bin/bash
# 1214 SHIP fetch (2026-12-14): pinned 1214 small files + shards 43-46 (verified, kept on NVMe), then the two
# Engram shards one at a time -> sha verify -> s09 rowfile build + verify -> delete the shard.
# Resumable: every step skips when its output is already verified.
set -u
REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214; REV=1589ebaad349c28fa53ee02584ff0b48c1728522
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); W=${V41_WORK_ROOT:-$HOME/models/v41-work}; D=${V41_1214_SRC:-$HOME/models/DeepSeek-V4.1-Flash-1214}
TREE=$(dirname $D)/v41_1214_tree.json; ROWS=$W/1214/engram_rows; L=$R/ops/logs/1214_fetch.log
PY=$R/.venv/bin/python; HF=$R/.venv/bin/hf
export HF_XET_HIGH_PERFORMANCE=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_PROGRESS_BARS=1
export V41_SRC=$D V41_REV=$REV V41_BASE_REPO=$REPO V41_TREE=v41_1214_tree.json CUDA_VISIBLE_DEVICES=""
log() { echo "[$(date -Is)] $*" >> $L; }
mkdir -p $D $ROWS $D/../v41_1214_ok
OK=$D/../v41_1214_ok
log "fetch start; free $(df -h $W | tail -1 | awk '{print $4}')"
if [ ! -s $TREE ]; then
  curl -sf "https://huggingface.co/api/models/$REPO/tree/$REV?recursive=1" > $TREE.tmp && mv $TREE.tmp $TREE || { log "FATAL tree"; exit 1; }
fi
fetch() {  # fetch + verify one file, 3 tries
  local f=$1
  [ -e $OK/$f ] && return 0
  for t in 1 2 3; do
    $HF download $REPO $f --revision $REV --local-dir $D >> $L 2>&1 && $PY -I $R/ops/r1214/shaverify.py $TREE $D/$f >> $L 2>&1 \
      && { touch $OK/$f; log "verified $f"; return 0; }
    log "try $t failed for $f"; rm -f $D/$f; sleep 60
  done
  log "FATAL: $f failed 3 times"; return 1
}
for t in 1 2 3; do
  $HF download $REPO --revision $REV --local-dir $D --exclude "*.safetensors" >> $L 2>&1 && break; sleep 60
done
log "small files: $(ls $D | tr '\n' ' ')"
for i in 43 44 45 46; do fetch model-000$i-of-00048.safetensors || exit 1; done
for pair in "47 1" "48 14"; do
  set -- $pair; f=model-000$1-of-00048.safetensors; layer=$2
  if [ -e $OK/rows_L$layer ]; then log "rows L$layer already verified"; continue; fi
  fetch $f || exit 1
  log "rowfile build L$layer"
  $PY -I $R/ops/s09_engram_rowfile.py build --dst $ROWS --layers $layer >> $L 2>&1 || { log "FATAL rowfile build L$layer"; exit 1; }
  $PY -I $R/ops/s09_engram_rowfile.py verify --dst $ROWS --layers $layer --sample 8192 --full >> $L 2>&1 || { log "FATAL rowfile verify L$layer"; exit 1; }
  $PY -I $R/ops/r1214/engram_small.py $D/$f $W/1214/engram_small >> $L 2>&1 || { log "FATAL engram_small $f"; exit 1; }
  touch $OK/rows_L$layer; rm -f $D/$f; log "rows L$layer verified; deleted $f; free $(df -h $W | tail -1 | awk '{print $4}')"
done
log "fetch DONE"
