#!/usr/bin/env bash
# FP-9 scaletest (patch A NVFP4 .scale; rule registered SPRINT_LOG 2026-12-07 tick 177 before data).
# Arms N (NVFP4 + .scale) vs F (independent F32 dequant) on a 2-layer slice; layer-0 tensors dumped on CPU + CUDA.
#   systemd-run --user --unit=v41-gguf-scaletest --working-directory=REPO \
#     -p StandardOutput=append:ops/logs/gguf_scaletest.log -p StandardError=append:ops/logs/gguf_scaletest.log \
#     bash ops/gguf/scaletest.sh
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
OUT=~/models/v41-work/gguf/scaletest
FORK=llamacpp/fork-pub
mkdir -p $OUT
echo "[scaletest] $(date -Is) start; fork $(git -C $FORK rev-parse --short=9 HEAD)"
[ "$(git -C $FORK rev-parse --short=9 HEAD)" = "c4a50729d" ] || { echo "[scaletest] STOP fork HEAD is not c4a50729d"; exit 2; }
[ -x $FORK/build-pooltest/bin/logits_dump ] || { echo "[scaletest] STOP no build-pooltest/bin/logits_dump"; exit 2; }
cp -n ~/models/v41-work/gguf/pooltest/tokens.txt $OUT/tokens.txt
for a in N F; do
  [ -s $OUT/slice_$a.gguf ] && continue
  systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 python3 -I ops/gguf/scaletest_write.py $OUT $a \
    || { echo "[scaletest] STOP write $a rc=$?"; rm -f $OUT/slice_$a.gguf; exit 2; }
done
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh gguf-scaletest bash ops/gguf/scaletest_gpu.sh $OUT
rc=$?
echo "[scaletest] $(date -Is) gpu rc=$rc"
[ $rc -eq 0 ] || exit $rc
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 python3 -I ops/gguf/scaletest_compare.py $OUT $OUT/verdict.json
echo "[scaletest] $(date -Is) done rc=$?"
