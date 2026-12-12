#!/usr/bin/env bash
# FP-9 pooltest diagnostic (registered SPRINT_LOG tick 176; not a gate): dump layer-0 ffn_moe_out and layer-1
# routing (ffn_moe_topk-1) + ffn_moe_out-1 for arms P and U on cuda and cpu. Run inside gpuq:
#   systemd-run --user --unit=v41-gguf-pooltest-diag --working-directory=REPO -E GPUQ_MIN_GIB=108 \
#     -p StandardOutput=append:ops/logs/gguf_pooltest_diag.log -p StandardError=append:ops/logs/gguf_pooltest_diag.log \
#     ops/zenith/gpuq.sh pooltest-diag bash ops/gguf/pooltest_diag.sh
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
cd ~/deepseek-v4.1-flash-reap-thor
P=~/models/v41-work/gguf/pooltest; D=$P/diag; mkdir -p $D
F=llamacpp/fork-pub; B=$F/build-pooltest
g++ -O2 -std=c++17 ops/gguf/logits_dump.cpp -I$F/include -I$F/ggml/include -L$B/bin -lllama -lggml -lggml-base \
  -Wl,-rpath,$(realpath $B/bin) -o $B/bin/logits_dump
export LLAMA_ENGRAM_ROWFILE_DIR=$HOME/models/v41-work/engram_rows
export LD_DUMP=ffn_moe_out-0,ffn_moe_topk-1,ffn_moe_out-1
for be in cuda cpu; do
  ngl=0; [ $be = cuda ] && ngl=99
  for a in U P; do
    $B/bin/logits_dump $P/slice_$a.gguf $P/tokens.txt $D/${a}_$be $ngl 2>&1 | grep "\[logits_dump\]\|error\|failed"
  done
done
echo "[pooltest-diag] done $(date -Is)"
