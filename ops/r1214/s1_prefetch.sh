#!/bin/bash
# 1214 S1 shard prefetch ring: keeps the next AHEAD decoder shards of the s03 pass on NVMe, sha-verified, while the
# GPU pass runs with --fetch-shards --drop-shards (it fetches serially only if the ring is behind, and deletes each
# shard after its layer). Usage: s1_prefetch.sh <s03 ledger json> [AHEAD]
set -u
LED=$1; AHEAD=${2:-3}
REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214; REV=1589ebaad349c28fa53ee02584ff0b48c1728522
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); D=${V41_1214_SRC:-$HOME/models/DeepSeek-V4.1-Flash-1214}; TREE=$(dirname $D)/v41_1214_tree.json
PY=$R/.venv/bin/python; HF=$R/.venv/bin/hf; L=$R/ops/logs/1214_s1_prefetch.log
export HF_XET_HIGH_PERFORMANCE=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_PROGRESS_BARS=1
log() { echo "[$(date -Is)] $*" >> $L; }
log "start ledger=$LED ahead=$AHEAD"
while :; do
  todo=$(python3 -c "
import json,os,sys
d=json.load(open('$LED')) if os.path.exists('$LED') else {}
print(' '.join(str(L) for L in range(40) if not d.get(f'layer/L{L}',{}).get('done')))")
  [ -z "$todo" ] && { log "all layers done"; exit 0; }
  n=0
  for Lr in $todo; do
    n=$((n+1)); [ $n -gt $((AHEAD+1)) ] && break
    f=$(printf 'model-%05d-of-00048.safetensors' $((Lr+3)))
    [ -e $D/$f ] && continue
    avail=$(df --output=avail -B1G / | tail -1)
    [ $avail -lt 75 ] && { log "NVMe ${avail}G < 75G: not prefetching"; break; }
    for t in 1 2 3; do
      $HF download $REPO $f --revision $REV --local-dir $D >> $L 2>&1 && $PY -I $R/ops/r1214/shaverify.py $TREE $D/$f >> $L 2>&1 && { log "ready L$Lr $f"; break; }
      log "try $t failed $f"; rm -f $D/$f; sleep 60
    done
  done
  sleep 30
done
