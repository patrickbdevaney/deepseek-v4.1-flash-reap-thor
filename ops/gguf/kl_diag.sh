#!/usr/bin/env bash
# gguf_validate FAIL diagnosis D1 (registered SPRINT_LOG 2026-12-08 tick 197; diagnostic, not a gate). Queue item of
# v41-gpu-chain (serial). Inside ONE gpuq job: build logits_dump against build-validate (the fork that failed), decode
# the first 256 tokens of dsml50k r0 with the U312 GGUF on CUDA (ngl 99) and on CPU (ngl 0), dumping logits and every
# layer's ffn_moe_topk; then the CPU report ops/gguf/kl_diag.py -> $W/gguf/kl_diag/diag.json.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
W=$HOME/models/v41-work; D=$W/gguf/kl_diag; GGUF=$W/gguf/full/DeepSeek-V4.1-Flash-1017-U312-GPTQ.gguf; N=256
exec >> ops/logs/gguf_kl_diag.log 2>&1
[ -s $D/diag.json ] && grep -q '"cuda_cpu_top1_agree"' $D/diag.json && { echo "[kl-diag] done already"; exit 0; }
echo "[kl-diag] $(date -Is) start"
CUDA_VISIBLE_DEVICES="" systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/gguf/kl_diag.py prep $N || exit 2
cat > /tmp/v41_kl_diag_gpu.sh <<EOS
set -euo pipefail
export PATH=/usr/local/cuda/bin:\$PATH
cd ~/deepseek-v4.1-flash-reap-thor
F=llamacpp/fork-pub; B=\$F/build-validate
g++ -O2 -std=c++17 ops/gguf/logits_dump.cpp -I\$F/include -I\$F/ggml/include -L\$B/bin -lllama -lggml -lggml-base \
  -Wl,-rpath,\$(realpath \$B/bin) -o \$B/bin/logits_dump
export LLAMA_ENGRAM_ROWFILE_DIR=$W/engram_rows
export LD_DUMP=\$(seq -s, -f 'ffn_moe_topk-%g' 0 79)
for a in cuda cpu; do
  ngl=0; [ \$a = cuda ] && ngl=99
  rm -f $D/\$a.f32 $D/\$a.f32.*
  \$B/bin/logits_dump $GGUF $D/tokens.txt $D/\$a.f32 \$ngl 2>&1 | grep -v ' dump ffn_moe_topk' | tail -5
done
EOS
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh gguf-kl-diag bash /tmp/v41_kl_diag_gpu.sh; rc=$?
echo "[kl-diag] $(date -Is) gpu rc=$rc"
CUDA_VISIBLE_DEVICES="" systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/gguf/kl_diag.py report $N
echo "[kl-diag] $(date -Is) done rc=$rc"
exit $rc
