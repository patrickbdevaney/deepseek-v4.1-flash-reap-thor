#!/usr/bin/env bash
# Lever 3 on-policy generation (l3_onpolicy segment; lever 3 REGISTERED SPRINT_LOG 2026-12-07 tick 168, before data).
#   1. select  (CPU scope 6G, nice 19): held-in code-gen prompts, licence-verified sources, n-gram disjoint from
#              L1/L1b/L2 -> $W/lever3/onpolicy/{prompts.jsonl,manifest.json}   (--max-prompts 128, seed 0)
#   2. drive   (one gpuq job): v41_server (~/v41-s5 engine-g2-raw-ids build, KU312 + GPTQ overlay, seqmax 65536,
#              spec 3 = greedy-exact) + l3_onpolicy.py drive (raw ids, temperature 0, max_tokens 4096)
#              -> gen.jsonl (resumable) + gen_meta.json (served identity, engine sha)
#   (pack + off-policy mix -> ONE S1 corpus for the s03 teacher pass is the next step, not run here)
# Log: ops/logs/l3_onpolicy.log (unit stdout). Server log ops/logs/l3_onpolicy_server.log.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
W=$HOME/models/v41-work; ENG=$HOME/v41-s5/cuda; SRV=$ENG/build/v41_server
CK=$W/thor/KU312; KS=$CK/keepset.json; OV=$W/thor/overlay_nvfp4_gptq; ROWS=$W/engram_rows
PY=.venv/bin/python; OUT=$W/lever3/onpolicy; PORT=18191; NPROMPTS=128
say() { echo "[l3-onpolicy] $(date -Is) $*"; }

# ---------------------------------------------------------------- internal: server + drive (runs inside gpuq)
if [ "${1:-}" = _drive ]; then
  model=U312g-l3op-$$
  for p in v41_server v41_decode llama-server llama-cli; do pgrep -x $p >/dev/null && { say "STOP: $p running"; exit 1; }; done
  [ "$(git -C $HOME/v41-s5 rev-parse --abbrev-ref HEAD)" = engine-g2-raw-ids ] || { say "STOP: ~/v41-s5 not on engine-g2-raw-ids"; exit 1; }
  slog=ops/logs/l3_onpolicy_server.log
  say "launching v41_server (sha256 $(sha256sum $SRV | cut -c1-16), model $model)"
  env DSV4_NVFP4_OVERLAY=$OV setsid $SRV --ckpt $CK --keepset $KS --engram $ROWS --seqmax 65536 \
      --spec 3 --host 127.0.0.1 --port $PORT --model $model > $slog 2>&1 < /dev/null &
  SP=$!
  sleep 2
  exe=$(readlink /proc/$SP/exe 2>/dev/null); cmd=$(tr '\0' ' ' < /proc/$SP/cmdline 2>/dev/null)
  if [ "$exe" != "$(readlink -f $SRV)" ] || [[ "$cmd" != *"--ckpt $CK "* ]] || [[ "$cmd" != *"--model $model"* ]]; then
    say "STOP: pid $SP is not the expected server (exe '$exe', cmd '$cmd')"; kill $SP 2>/dev/null; exit 1
  fi
  grep -qz "DSV4_NVFP4_OVERLAY=$OV" /proc/$SP/environ || { say "STOP: pid $SP lacks the GPTQ overlay env"; kill $SP; exit 1; }
  ( while kill -0 $SP 2>/dev/null; do                       # unified-memory guard: SIGTERM by PID
      a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
      [ "$a" -lt 2097152 ] && { echo "[l3-onpolicy] $(date -Is) GUARD: MemAvailable ${a} KiB < 2 GiB, SIGTERM $SP"; kill $SP; }
      sleep 1; done ) & GP=$!
  up=0
  for i in $(seq 1 90); do
    curl -sf --max-time 10 127.0.0.1:$PORT/health 2>/dev/null | grep -q "\"$model\"" && { up=1; break; }
    kill -0 $SP 2>/dev/null || break; sleep 10
  done
  rc=1
  if [ $up = 1 ]; then
    $PY -I ops/levers/l3_onpolicy.py drive --client server --url http://127.0.0.1:$PORT --expect-model $model; rc=$?
  else
    say "server never became healthy (tail $slog):"; tail -5 $slog
  fi
  kill $SP 2>/dev/null
  for i in $(seq 1 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done
  kill -0 $SP 2>/dev/null && { say "server $SP ignored SIGTERM, SIGKILL"; kill -9 $SP; }
  wait $SP 2>/dev/null; kill $GP 2>/dev/null; wait $GP 2>/dev/null
  exit $rc
fi

# ---------------------------------------------------------------- driver
say "start"
if [ ! -f $OUT/manifest.json ]; then
  systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY -I ops/levers/l3_onpolicy.py select --max-prompts $NPROMPTS --seed 0 \
    || { say "STOP: select failed"; exit 1; }
fi
say "select done: $(python3 -I -c "import json;m=json.load(open('$OUT/manifest.json'));print('n',m['n'],'prompt_tokens',m['prompt_tokens'],'dropped',m['dropped'],'sha',m['prompts_sha256'][:16])")"
while systemctl --user is-active -q v41-engine-core || systemctl --user is-active -q v41-batch-s2 || systemctl --user is-active -q v41-l3-b2; do sleep 60; done
ops/zenith/gpuq.sh l3-onpolicy bash ops/levers/l3_onpolicy.sh _drive || { say "STOP: drive rc=$?"; exit 1; }
say "drive done: $(wc -l < $OUT/gen.jsonl) rows"
say "done (pack is NOT run here: the registered stream mixes off-policy held-in rows 1:1 into ONE S1 corpus; pack is the next step)"
