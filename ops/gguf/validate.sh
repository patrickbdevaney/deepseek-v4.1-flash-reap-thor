#!/usr/bin/env bash
# gguf_validate kl part (gate registered SPRINT_LOG 2026-12-07 tick 177). Inside gpuq: build the fork at HEAD into
# build-validate (+ gguf_score), score the 12 fixed rows teacher-forced on CUDA, then the CPU report. Launch:
#   systemd-run --user --unit=v41-gguf-validate --working-directory=REPO \
#     -p StandardOutput=append:ops/logs/gguf_validate.log -p StandardError=append:ops/logs/gguf_validate.log \
#     bash ops/gguf/validate.sh <model.gguf (first shard)> [CTRL=U312g]
# 1214: export V41_WORK=$W/1214 V41_GGUF_VAL_PANELS=<1214 panels> V41_GGUF_VAL_AB=<G-KL metrics root> V41_ENGRAM_DIR=$W/1214/engram_rows
#       (exported variables reach validate.py through gpuq and the CPU scope)
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
GGUF=$1; CTRL=${2:-U312g}
[ -s "$GGUF" ] || { echo "[gguf-validate] STOP no $GGUF"; exit 2; }
F=llamacpp/fork-pub; B=$F/build-validate
echo "[gguf-validate] $(date -Is) start; fork $(git -C $F rev-parse --short=9 HEAD) gguf $GGUF ctrl $CTRL"
cat > /tmp/v41_gguf_validate_gpu.sh <<EOS
set -euo pipefail
export PATH=/usr/local/cuda/bin:\$PATH
cd ~/deepseek-v4.1-flash-reap-thor
[ -f $B/CMakeCache.txt ] || cmake -S $F -B $B -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=110 \
  -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=ON
nice -n 19 cmake --build $B -j 8 --target llama
g++ -O2 -std=c++17 ops/gguf/gguf_score.cpp -I$F/include -I$F/ggml/include -L$B/bin -lllama -lggml -lggml-base \
  -Wl,-rpath,\$(realpath $B/bin) -o $B/bin/gguf_score
.venv/bin/python -I ops/gguf/validate.py kl $GGUF
EOS
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh gguf-validate bash /tmp/v41_gguf_validate_gpu.sh
rc=$?
echo "[gguf-validate] $(date -Is) gpu rc=$rc"
[ $rc -eq 0 ] || exit $rc
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/gguf/validate.py report $CTRL
echo "[gguf-validate] $(date -Is) done rc=$?"
