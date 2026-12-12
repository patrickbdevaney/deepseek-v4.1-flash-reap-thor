#!/usr/bin/env bash
# H2H-ISTA + H2H-COV driver (REGISTERED SPRINT_LOG 2026-12-07 13:53 + AMENDMENT 13:58; implementation note same day).
# Run by ops/gpu_chain.sh (or alone, detached). Steps:
#   1. CPU prep (if $H/prep.json missing): shard check + sha256, Engram row plans, row store extract (one sequential
#      Seagate pass), verify. ops/gpu_chain.sh normally runs this earlier, in the background, right after the download.
#   2. ONE gpuq job: build upstream llama.cpp b11870 (llamacpp/upstream-h2h, CUDA arch 110) + gguf_score_multi;
#      build the fork's llama-bench in build-validate; score ISTA (12 rows + 41 coverage rows); llama-bench (b) + (c).
#   3. CPU report -> $W/h2h/ista/report.json + docs/h2h/H2H_ISTA.md
#   systemd-run --user --unit=v41-h2h-ista --working-directory=REPO -p StandardOutput=append:REPO/ops/logs/h2h_ista.log \
#     -p StandardError=append:REPO/ops/logs/h2h_ista.log bash ops/h2h/h2h_ista.sh
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
W=$HOME/models/v41-work; H=$W/h2h/ista; PY=".venv/bin/python -I"
say() { echo "[h2h-ista] $(date -Is) $*"; }
UP=llamacpp/upstream-h2h; F=llamacpp/fork-pub
[ "$(git -C $UP describe --tags --exact-match 2>/dev/null)" = b11870 ] || { say "STOP: $UP is not at tag b11870"; exit 2; }
if [ ! -s $H/prep.json ]; then
  say "prep (CPU)"
  systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/h2h/h2h_ista.py prep || { say "STOP prep"; exit 1; }
fi
[ -d $W/gguf/validate/dsml50k/GGUF/metrics ] || say "note: no gguf_validate rows yet: arm (b) will be VOID in the report"
cat > /tmp/v41_h2h_ista_gpu.sh <<EOS
set -euo pipefail
export PATH=/usr/local/cuda/bin:\$PATH
cd ~/deepseek-v4.1-flash-reap-thor
trap '.venv/bin/python -I ops/h2h/h2h_ista.py cleanup' EXIT
B=$UP/build-h2h
[ -f \$B/CMakeCache.txt ] || cmake -S $UP -B \$B -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=110 \
  -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
nice -n 19 cmake --build \$B -j 8 --target llama llama-bench
g++ -O2 -std=c++17 -DH2H_UPSTREAM ops/h2h/gguf_score_multi.cpp -I$UP/include -I$UP/ggml/include -L\$B/bin -lllama -lggml -lggml-base \
  -Wl,-rpath,\$(realpath \$B/bin) -o \$B/bin/gguf_score_multi
if [ -f $F/build-validate/CMakeCache.txt ]; then nice -n 19 cmake --build $F/build-validate -j 8 --target llama-bench || echo "fork llama-bench build failed: (b) bench skipped"; fi
.venv/bin/python -I ops/h2h/h2h_ista.py score
.venv/bin/python -I ops/h2h/h2h_ista.py bench
EOS
say "queue gpuq h2h-ista (upstream $(git -C $UP rev-parse --short=9 HEAD))"
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh h2h-ista bash /tmp/v41_h2h_ista_gpu.sh
rc=$?
say "gpu rc=$rc"
[ $rc -eq 0 ] || exit $rc
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/h2h/h2h_ista.py report
say "done rc=$?"
