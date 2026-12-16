#!/bin/bash
# 12-16: GPU smoke of the PREBUILT fork binary (GitHub release v41-1214-u312-bin1, aarch64 CUDA 13) on the local 312E GGUF:
# load + 5 smoke prompts (chat, code, tool single, tool parallel, s20 grounding) via ops/r1214/smoke.py subset. Before q_free_for_384 deletes the GGUF.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env1214.sh"
cd $R
BIN=${BIN:-$W14/gguf/bin_smoke/llama-v41-1214-u312-bin1-bin-linux-aarch64-cuda13.0-sm110-sm121}   # unpacked release archive
O=$W14/gguf/bin_smoke; mkdir -p $O
GGUF=$W14/gguf/full/DeepSeek-V4.1-Flash-1214-U312-GPTQ.gguf; MM=$W14/s09/mmproj/mmproj-DeepSeek-V4.1-Flash-1214-bf16.gguf
say2() { echo "[bin_smoke] $(date -Is) $*" | tee -a $R/ops/logs/1214_gguf.log; }
[ -x $BIN/llama-server ] && [ -s $GGUF ] || { say2 "STOP: binary or GGUF missing"; exit 2; }
if [ "${1:-}" = gpu ]; then
  sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
  LLAMA_ENGRAM_ROWFILE_DIR=$W14/engram_rows $BIN/llama-server -m $GGUF --mmproj $MM -ngl 999 -c 16384 -np 1 --jinja --no-prefill-assistant \
    --host 127.0.0.1 --port 18082 > $O/server.log 2>&1 < /dev/null &
  SP=$!; trap 'kill $SP 2>/dev/null; sleep 5; kill -9 $SP 2>/dev/null' EXIT
  ( while kill -0 $SP 2>/dev/null; do a=$(awk '/^MemAvailable/{print $2}' /proc/meminfo); [ "$a" -lt 2097152 ] && kill $SP; sleep 2; done ) &
  for i in $(seq 360); do curl -sf http://127.0.0.1:18082/health >/dev/null && break; kill -0 $SP || { say2 "server exited"; exit 3; }; sleep 10; done
  $PY -I - "$R/ops/r1214/smoke_prompts.json" <<'PY' > $O/prompts.json
import json, sys
P = json.load(open(sys.argv[1]))["prompts"]
keep = [p for p in P if p["id"].split("_")[0] in ("s01", "s06", "s10", "s11", "s20")]
print(json.dumps({"prompts": keep}))
PY
  $PY -I ops/r1214/smoke.py --base http://127.0.0.1:18082 --model bin --prompts $O/prompts.json --out $O/smoke.json; say2 "smoke rc=$?"
  exit 0
fi
GPUQ_MIN_GIB=108 timeout -k 300 2h ops/zenith/gpuq.sh bin-smoke bash $0 gpu; say2 "rc=$? verdict $(python3 -I -c "import json; d=json.load(open('$O/smoke.json')); print(d['verdict'], d['n_ok'], '/', d['n'], 'parallel', d['parallel_max_calls'])" 2>/dev/null)"
