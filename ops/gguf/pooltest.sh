#!/usr/bin/env bash
# FP-9 pooltest (rule registered SPRINT_LOG 2026-12-07 tick 175): fork build (branch v41-nvfp4-scale, patches A+B)
# + 2-layer GGUF slices (layer 0 tested, layer 1 = real Engram layer) U/S/P/R + logits on CPU and CUDA + verdict. Launch detached:
#   systemd-run --user --unit=v41-gguf-pooltest --working-directory=REPO \
#     -p StandardOutput=append:ops/logs/gguf_pooltest.log -p StandardError=append:ops/logs/gguf_pooltest.log \
#     bash ops/gguf/pooltest.sh
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
OUT=~/models/v41-work/gguf/pooltest
FORK=llamacpp/fork-pub
mkdir -p $OUT
echo "[pooltest] $(date -Is) start; fork $(git -C $FORK rev-parse --short HEAD) branch $(git -C $FORK branch --show-current)"
[ "$(git -C $FORK rev-parse --short=9 HEAD)" = "c4a50729d" ] || { echo "[pooltest] STOP fork HEAD is not c4a50729d (c0a9532b3 + CUDA mmid fix)"; exit 2; }
# tokens: fixed text, tokenised with the fork's gguf-py vocab of the donor (CPU, small)
if [ ! -s $OUT/tokens.txt ]; then
  systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/gguf/pooltest_tokens.py $OUT/tokens.txt \
    || { echo "[pooltest] STOP tokens rc=$?"; exit 2; }
fi
# 1) slices (CPU only; no model process runs yet)
for a in U S P R; do
  [ -s $OUT/slice_$a.gguf ] && continue
  systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 python3 -I ops/gguf/pooltest_write.py $OUT $a \
    || { echo "[pooltest] STOP write $a rc=$?"; rm -f $OUT/slice_$a.gguf; exit 2; }
done
# 2) GPU lane: build + run
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh gguf-pooltest bash ops/gguf/pooltest_gpu.sh $OUT
rc=$?
echo "[pooltest] $(date -Is) gpu rc=$rc"
[ $rc -eq 0 ] || exit $rc
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/gguf/pooltest_compare.py $OUT \
  "$(cat $OUT/n_vocab)" $OUT/verdict.json
echo "[pooltest] $(date -Is) done rc=$?"
