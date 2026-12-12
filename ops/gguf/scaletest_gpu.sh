#!/usr/bin/env bash
# inside gpuq: dump layer-0 tensors downstream of the scaled matmuls for arms N and F on CPU and CUDA (no compile:
# reuses build-pooltest at fork c4a50729d)
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
cd ~/deepseek-v4.1-flash-reap-thor
OUT=$1
B=llamacpp/fork-pub/build-pooltest
export LLAMA_ENGRAM_ROWFILE_DIR=$HOME/models/v41-work/engram_rows
export LD_DUMP=q-0,attn_wo_a-0,attn_out-0,ffn_shexp-0
mkdir -p $OUT/dump
for be in cpu cuda; do
  ngl=0; [ $be = cuda ] && ngl=99
  for a in N F; do
    $B/bin/logits_dump $OUT/slice_$a.gguf $OUT/tokens.txt $OUT/dump/${a}_$be $ngl 2>&1 \
      | grep "\[logits_dump\]\|error\|failed\|abort" | tail -20
  done
done
echo "[scaletest] dumps done $(date -Is)"
