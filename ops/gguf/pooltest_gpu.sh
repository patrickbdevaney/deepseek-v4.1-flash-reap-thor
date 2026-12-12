#!/usr/bin/env bash
# inside gpuq: compile the fork (nothing else runs) then dump logits for every arm on CPU and CUDA
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
cd ~/deepseek-v4.1-flash-reap-thor
OUT=$1
F=llamacpp/fork-pub
B=$F/build-pooltest
if [ ! -x $B/bin/logits_dump ]; then
  cmake -S $F -B $B -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=110 -DGGML_NATIVE=ON \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=ON
  nice -n 19 cmake --build $B -j 8 --target llama
  g++ -O2 -std=c++17 ops/gguf/logits_dump.cpp -I$F/include -I$F/ggml/include -L$B/bin -lllama -lggml -lggml-base \
    -Wl,-rpath,$(realpath $B/bin) -o $B/bin/logits_dump
  echo "[pooltest] build done $(date -Is)"
fi
# incremental rebuild (no-op when unchanged): picks up fork fixes on top of an existing build
nice -n 19 cmake --build $B -j 8 --target llama
export LLAMA_ENGRAM_ROWFILE_DIR=$HOME/models/v41-work/engram_rows
for be in cpu cuda; do
  ngl=0; [ $be = cuda ] && ngl=99
  for a in U S P R; do
    f=$OUT/logits_${a}_$be.f32
    [ -s $f ] && continue
    $B/bin/logits_dump $OUT/slice_$a.gguf $OUT/tokens.txt $f $ngl 2>&1 | grep -v "^llama_model_loader: - \|^load_tensors: \s*- " | tail -25
  done
done
python3 -I -c "import sys,os; n=os.path.getsize('$OUT/logits_U_cpu.f32')//4; t=len(open('$OUT/tokens.txt').read().split()); print(n//t)" > $OUT/n_vocab
echo "[pooltest] n_vocab $(cat $OUT/n_vocab)"
