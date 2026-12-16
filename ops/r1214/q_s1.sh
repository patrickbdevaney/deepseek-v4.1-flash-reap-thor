#!/bin/bash
# 1214 SHIP gpu_chain line: S1 teacher + saliency pass over $W/1214/s1/corpus_x1214 (one pass), decoder shards
# streamed from HF by the prefetch ring (v41-1214-s1ring) + s03 --fetch-shards/--drop-shards fallback. Resumable:
# re-running skips ledger-done units. Hard timeout 18 h on the GPU part.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env1214.sh"
cd $R
TAG=x1214; D=$W14/s1/s03_$TAG; LOG=$R/ops/logs/1214_s1.log
exec >> $LOG 2>&1
say "start"; mark r1214_s1 started=NOW note='"waiting for rows + corpus"'
ready() { [ -e $OK/rows_L1 ] && [ -e $OK/rows_L14 ] && [ -e $OK/model-00001-of-00048.safetensors ] && [ -e $OK/model-00002-of-00048.safetensors ] \
          && [ -s $W14/engram_small/model-00047-of-00048.safetensors ] && [ -s $W14/engram_small/model-00048-of-00048.safetensors ] \
          && [ -s $W14/s1/corpus_$TAG/manifest.json ] && [ -e $W14/s1/corpus_$TAG/READY ]; }
waitfor 8 ready || { say "FAIL: preconditions not met after 8 h"; mark r1214_s1 note='"FAIL preconditions"'; act "S1 FAIL: preconditions not met"; exit 2; }
mkdir -p $D
systemctl --user is-active -q v41-1214-s1ring || systemd-run --user --unit=v41-1214-s1ring -p MemoryMax=6G -p Nice=19 \
  -E CUDA_VISIBLE_DEVICES= /bin/bash $R/ops/r1214/s1_prefetch.sh $D/s03_ledger.json 3
cpu() { systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env CUDA_VISIBLE_DEVICES= V41_S1=$TAG "$@"; }
cpu $PY ops/s03_saliency.py unit hash --taps none --kernels torch || { say "FAIL hash"; exit 1; }
for L in 1 14; do cpu $PY ops/s03_saliency.py unit engram --layer $L --taps none --kernels torch || { say "FAIL engram L$L"; exit 1; }; done
act "S1 pass x1214 starting (GPU)"; mark r1214_s1 note='"GPU pass running"'
sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
GPUQ_MIN_GIB=108 timeout 18h ops/zenith/gpuq.sh s1-1214 env V41_S1=$TAG $PY ops/s03_saliency.py run --taps none \
  --min-avail-gib 100 --fetch-shards --drop-shards
rc=$?; say "s03 run rc=$rc"
[ $rc -eq 0 ] || { mark r1214_s1 note='"FAIL s03 rc='$rc' (resumable: re-queue q_s1)"'; act "S1 FAIL rc=$rc"; exit $rc; }
cpu $PY -I ops/s1/validate_pass.py $TAG > $D/validation.out 2>&1; vrc=$?
say "validation rc=$vrc"; tail -5 $D/validation.out
echo "$(date -Is) $TAG s03_rc=$rc validation_rc=$vrc" >> $W14/s1/STATUS
[ $vrc -eq 0 ] || { mark r1214_s1 note='"FAIL validation (see validation.out)"'; act "S1 validation FAIL"; exit 3; }
mark r1214_s1 done=NOW frac=1.0 note='"PASS"'; act "S1 pass x1214 DONE + validated"
say "done"
