#!/usr/bin/env bash
# GGUF parity P1 (vision) + P2 (drafter) + the P3 32K prefill timing. Gates registered in docs/gguf/PARITY_PLAN.md
# (2026-12-10, before data). A GPU-chain line; calls gpuq itself. Three server loads from the Seagate (read only):
#   plain  mmproj,           -c 16384: P1 + the P2 control arm + P4 (loop suite)
#   draft  mmproj + drafter, -c 16384: the P2 arm + serve_check (mmproj stays loaded, so the memory test is the real one)
#   long   no extras,        -c 40960: one 32,768-token prefill (reported)
# If the G1M screen PASSED, the shipped build changes: exits 0 with no data (rebuild the GGUF, then PARITY_FORCE=1).
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
W=$HOME/models/v41-work; OUT=$W/gguf/parity; F=llamacpp/fork-pub; B=$F/build-validate; PORT=18080; PY=.venv/bin/python
URL=http://127.0.0.1:$PORT
GGUF=${PARITY_GGUF:-$W/gguf/full/DeepSeek-V4.1-Flash-1017-U312-GPTQ.gguf}
MM=$W/s09/mmproj/mmproj-DeepSeek-V4.1-Flash-1017-bf16.gguf
DR="/media/patrickd/Seagate Portable Drive/v41_cold/s09/dspark2/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
say() { echo "[parity] $(date -Is) $*"; }
SP=
stop_server() { [ -n "$SP" ] && kill "$SP" 2>/dev/null && wait "$SP" 2>/dev/null; SP=; }

start_server() { # tag ctx extra-args...; 0 = healthy
  local tag=$1 ctx=$2 t0; shift 2
  stop_server; sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
  LLAMA_ENGRAM_ROWFILE_DIR=$W/engram_rows $B/bin/llama-server -m "$GGUF" -ngl 999 -c $ctx -np 1 --jinja \
    --host 127.0.0.1 --port $PORT "$@" > $OUT/server_$tag.log 2>&1 &
  SP=$!; t0=$(date +%s); say "$tag: llama-server pid $SP"
  # MemAvailable every 2 s; below 2 GiB the server is killed (an OOM here has wedged the GPU before)
  ( echo -e "ts\tmem_avail_kib"
    while kill -0 $SP 2>/dev/null; do
      a=$(awk '/^MemAvailable/{print $2}' /proc/meminfo); echo -e "$(date +%s)\t$a"
      [ "$a" -lt 2097152 ] && { echo "$tag MemAvailable $a KiB" > $OUT/guard_tripped; kill $SP; }
      sleep 2
    done ) > $OUT/mem_$tag.tsv &
  while [ $(($(date +%s) - t0)) -lt 10800 ]; do            # ~100 GB from the Seagate: allow 3 h
    curl -sf $URL/health >/dev/null && { say "$tag: healthy after $(($(date +%s) - t0)) s"; return 0; }
    kill -0 $SP 2>/dev/null || { say "$tag: server EXITED (see $OUT/server_$tag.log)"; SP=; return 1; }
    sleep 10
  done
  say "$tag: not healthy after 3 h"; return 1
}

gpu() {
  trap stop_server EXIT
  nice -n 19 cmake --build $B -j 8 --target llama-server || { say "STOP build"; exit 2; }
  if start_server plain 16384 --mmproj "$MM"; then
    $PY ops/gguf/parity.py vision $URL $OUT/img $F/tools/mtmd/test-1.jpeg $OUT/vision.json
    $PY ops/gguf/parity.py text $URL $OUT/text_plain.json
    $PY ops/gguf/parity_loops.py run $URL $OUT/loops.jsonl   # P4, ~65k tokens
  else exit 3; fi
  if start_server draft 16384 --mmproj "$MM" -md "$DR" -ngld 999 --spec-type draft-dspark --spec-draft-n-max 3 \
      --spec-draft-p-min 0.5; then
    $PY ops/gguf/parity.py text $URL $OUT/text_draft.json
    python3 -I ops/gguf/serve_check.py $URL $OUT/serve_draft.json
  fi
  if start_server long 40960; then
    timeout 7200 $PY ops/gguf/parity.py prefill $URL $OUT/prefill.json || say "P3 prefill failed or > 2 h"
  fi
}

if [ "${1:-}" = gpu ]; then gpu; exit 0; fi
exec >> ops/logs/gguf_parity.log 2>&1
say "start"
v=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['verdict'])" $W/screens/G1M/screen.json 2>/dev/null || echo none)
say "G1M screen verdict: $v"
if [ -z "${PARITY_FORCE:-}" ]; then
  [ "$v" = PASS ] && { say "SKIP: G1M passed, rebuild the GGUF first"; exit 0; }
  [ "$v" = FAIL ] || { say "STOP: no valid G1M screen verdict, so the build isn't decided (PARITY_FORCE=1 overrides)"; exit 1; }
fi
for f in "$GGUF" "$MM" "$DR"; do [ -s "$f" ] || { say "STOP: missing $f"; exit 1; }; done
[ "$(git -C $F rev-parse HEAD)" = "$(git -C $F rev-parse v41-moe-cuda-fix)" ] || { say "STOP: fork not on v41-moe-cuda-fix"; exit 1; }
[ -e $OUT/verdict.json ] && { say "STOP: $OUT/verdict.json exists (move the old run away)"; exit 1; }
mkdir -p $OUT
$PY ops/gguf/parity.py images $OUT/img > /dev/null || { say "STOP: images"; exit 1; }
ops/zenith/gpuq.sh gguf-parity bash ops/gguf/parity.sh gpu; rc=$?
$PY ops/gguf/parity.py verdict $OUT
$PY ops/gguf/parity_loops.py verdict $OUT/loops.jsonl
say "done gpu rc=$rc"; exit $rc
