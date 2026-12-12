#!/usr/bin/env bash
# gguf_validate serving part, retry 1 (tick 197, 2026-12-08). The 11:37 attempt never reached the gate: the llama-server
# build stopped in llama-ui-assets because the HF prebuilt-UI download (LLAMA_USE_PREBUILT_UI default ON) left a dist/
# without the hashed bundle/workbox files that ui-assets.cmake validates. Fix (build glue only, the gate is unchanged):
# move the stale dist aside and reconfigure with LLAMA_USE_PREBUILT_UI=OFF (server builds without an embedded web UI;
# the API endpoints the gate uses are unaffected). Run by v41-gpu-chain's queue (serial, nothing else on the GPU);
# the reconfigure + build happen inside the gpuq job like the original.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
W=$HOME/models/v41-work; GGUF=$W/gguf/full/DeepSeek-V4.1-Flash-1017-U312-GPTQ.gguf
[ -s $W/gguf/validate/serve_verdict.json ] && { echo "[serve-retry] serve_verdict.json exists, skip"; exit 0; }
exec >> ops/logs/gguf_serve.log 2>&1
echo "[serve-retry] $(date -Is) start"
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh gguf-serve bash -c '
  B=llamacpp/fork-pub/build-validate
  [ -d $B/tools/ui/dist ] && mv $B/tools/ui/dist $B/tools/ui/dist.stale-prebuilt-$(date +%Y%m%d%H%M)
  export PATH=/usr/local/cuda/bin:$PATH
  cmake -S llamacpp/fork-pub -B $B -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF >/dev/null || { echo "[serve-retry] STOP reconfigure"; exit 2; }
  exec bash ops/gguf/serve_check.sh '"$GGUF"
rc=$?
echo "[serve-retry] $(date -Is) rc=$rc"
exit $rc
