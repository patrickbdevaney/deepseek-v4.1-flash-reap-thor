#!/usr/bin/env bash
# gguf_validate serving part (gate registered SPRINT_LOG 2026-12-07 tick 177). Run inside gpuq (after validate.sh has
# built build-validate): starts llama-server on the GGUF, runs serve_check.py, stops the server by PID.
#   systemd-run --user --unit=v41-gguf-serve --working-directory=REPO -E GPUQ_MIN_GIB=108 \
#     -p StandardOutput=append:ops/logs/gguf_serve.log -p StandardError=append:ops/logs/gguf_serve.log \
#     ops/zenith/gpuq.sh gguf-serve bash ops/gguf/serve_check.sh <first shard>
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
GGUF=$1; B=llamacpp/fork-pub/build-validate; OUT=$HOME/models/v41-work/gguf/validate; PORT=18080
mkdir -p $OUT
export PATH=/usr/local/cuda/bin:$PATH
nice -n 19 cmake --build $B -j 8 --target llama-server || { echo "[gguf-serve] STOP build"; exit 2; }
LLAMA_ENGRAM_ROWFILE_DIR=$HOME/models/v41-work/engram_rows $B/bin/llama-server -m "$GGUF" -ngl 999 -c 16384 -np 1 \
  --jinja --host 127.0.0.1 --port $PORT > $OUT/llama_server.log 2>&1 &
SP=$!
echo "[gguf-serve] $(date -Is) llama-server pid $SP"
# Memory record (measurement only, not part of the gate): MemAvailable + server RSS/HWM every 5 s, for the
# 128 GB headroom question (owner 12-07). The KV/compute buffer sizes are in llama_server.log.
( echo -e "ts\tmem_avail_kib\tvmrss_kib\tvmhwm_kib"
  while kill -0 $SP 2>/dev/null; do
    echo -e "$(date +%s)\t$(awk '/MemAvailable/{print $2}' /proc/meminfo)\t$(awk '/VmRSS/{print $2}' /proc/$SP/status 2>/dev/null)\t$(awk '/VmHWM/{print $2}' /proc/$SP/status 2>/dev/null)"
    sleep 5
  done ) > $OUT/serve_mem.tsv 2>/dev/null &
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null && break
  kill -0 $SP 2>/dev/null || { echo "[gguf-serve] STOP server exited (see $OUT/llama_server.log)"; exit 3; }
  sleep 10
done
python3 -I ops/gguf/serve_check.py http://127.0.0.1:$PORT $OUT/serve_verdict.json
rc=$?
kill $SP; wait $SP 2>/dev/null
awk -F'\t' 'NR>1 && $2!="" {if(min==""||$2<min)min=$2} NR>1 && $4!="" {h=$4} END {printf "[gguf-serve] memory: min MemAvailable %.1f GiB, server VmHWM %.1f GiB\n", min/1048576, h/1048576}' $OUT/serve_mem.tsv
grep -iE "KV buffer size|compute buffer size|model buffer size" $OUT/llama_server.log | sed 's/^/[gguf-serve] /' | head -20
echo "[gguf-serve] $(date -Is) done rc=$rc"
