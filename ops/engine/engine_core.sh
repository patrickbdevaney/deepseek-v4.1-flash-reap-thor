#!/usr/bin/env bash
# engine_core (docs/FAST_PATH.md GPU lane #2; gates DRAFT in docs/engine/ENGINE_FINISH_GATES.md). FP-0: queued behind
# v41-l3-fid-skip, then one gpuq job per step (GPUQ_MIN_GIB=108). Log: ops/logs/engine_core.log (unit stdout).
#   1. ctx1m      s08 ctx1m gate replayed on the s5 engine (unchanged binary): cuda/CHAIN_STEPS.sh ctx1m argv
#                 (--seqmax 1048576 --chunk 128 --ids-file $W/s08/ids64k.txt --n 64, 4 h timeout) with the served
#                 build U312 + GPTQ overlay, AR (V41_SFX=0, no --spec), via ops/fa/fa_arm.sh (memory guard)
#   2. sp460k     ops/speed460k.sh argv replayed exactly (AR then spec K=3), new tags *_ec (12-05 JSONs untouched)
#   3. build      v41_server with the G2 raw-ids patch (~/v41-s5 branch engine-g2-raw-ids = ops/engine/g2.patch)
#   4. g2_c1      v41_server (C1 on, spec 3, seqmax 65536): full / split / continue, ops/engine/g2_continuation.py
#   5. g2_cold    v41_server with V41_C1=0: continuation only, cold re-prefill of the split point
#   6. g2 verdict combine -> $W/engine_core/g2_verdict.json
# EC_SKIP_460K=1 skips step 2 (same binary md5 as the 12-05 run, see the gate draft). Internal: engine_core.sh _g2arm ARM
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
W=$HOME/models/v41-work; ENG=$HOME/v41-s5/cuda; OUT=$W/engine_core
DEC=$ENG/build/v41_decode; SRV=$ENG/build/v41_server
CK=$W/thor/KU312; KS=$W/thor/KU312/keepset.json; OV=$W/thor/overlay_nvfp4_gptq; ROWS=$W/engram_rows
PY=.venv/bin/python; L=ops/logs/engine_core; mkdir -p $L $OUT
G2_BRANCH=engine-g2-raw-ids; G2_PORT=18190; G2_SEQMAX=65536
iso() { date -Is; }
say() { echo "[engine-core] $(iso) $*"; }

# ---------------------------------------------------------------- internal: one G2 server arm (runs inside gpuq)
if [ "${1:-}" = _g2arm ]; then
  arm=$2; model=U312g-g2-$arm-$$; c1=1; ref=(); [ "$arm" = cold ] && { c1=0; ref=(--ref $OUT/g2_c1.json); }
  for p in v41_server v41_decode llama-server llama-cli; do pgrep -x $p >/dev/null && { say "STOP: $p running"; exit 1; }; done
  slog=$L/g2_server_$arm.log
  say "g2 $arm: launching v41_server (sha256 $(sha256sum $SRV | cut -c1-16), C1=$c1, model $model)"
  env DSV4_NVFP4_OVERLAY=$OV V41_C1=$c1 setsid $SRV --ckpt $CK --keepset $KS --engram $ROWS --seqmax $G2_SEQMAX \
      --spec 3 --host 127.0.0.1 --port $G2_PORT --model $model > $slog 2>&1 < /dev/null &
  SP=$!
  sleep 2
  # served identity: $! must BE the server (not a wrapper), with the expected build on its command line
  exe=$(readlink /proc/$SP/exe 2>/dev/null); cmd=$(tr '\0' ' ' < /proc/$SP/cmdline 2>/dev/null)
  if [ "$exe" != "$(readlink -f $SRV)" ] || [[ "$cmd" != *"--ckpt $CK "* ]] || [[ "$cmd" != *"--model $model"* ]]; then
    say "STOP: pid $SP is not the expected server (exe '$exe', cmd '$cmd')"; kill $SP 2>/dev/null; exit 1
  fi
  grep -qz "DSV4_NVFP4_OVERLAY=$OV" /proc/$SP/environ || { say "STOP: pid $SP lacks the GPTQ overlay env"; kill $SP; exit 1; }
  ( while kill -0 $SP 2>/dev/null; do                       # unified-memory guard (as fa_arm.sh): SIGTERM by PID
      a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
      [ "$a" -lt 2097152 ] && { echo "[engine-core] $(date -Is) GUARD: MemAvailable ${a} KiB < 2 GiB, SIGTERM $SP"; kill $SP; }
      sleep 1; done ) & GP=$!
  up=0
  for i in $(seq 1 90); do
    curl -sf --max-time 10 127.0.0.1:$G2_PORT/health 2>/dev/null | grep -q "\"$model\"" && { up=1; break; }
    kill -0 $SP 2>/dev/null || break; sleep 10
  done
  rc=1
  if [ $up = 1 ]; then
    $PY -I ops/engine/g2_continuation.py run --arm $arm --url http://127.0.0.1:$G2_PORT --expect-model $model \
        --out $OUT/g2_$arm.json "${ref[@]}"; rc=$?
  else
    say "g2 $arm: server never became healthy (tail $slog):"; tail -5 $slog
  fi
  kill $SP 2>/dev/null
  for i in $(seq 1 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done
  kill -0 $SP 2>/dev/null && { say "g2 $arm: server $SP ignored SIGTERM, SIGKILL"; kill -9 $SP; }
  wait $SP 2>/dev/null; kill $GP 2>/dev/null; wait $GP 2>/dev/null
  pgrep -x v41_server >/dev/null && say "WARN: a v41_server is still running after the g2 $arm arm"
  exit $rc
fi

# ---------------------------------------------------------------- driver
st() { "$PY" -I - "$@" <<'PYEOF'
import json, sys, time
p = "ops/progress/state/engine_core.json"; k, note = sys.argv[1], sys.argv[2]
try: s = json.load(open(p))
except Exception: s = {"started": None, "done": None, "frac": None, "est_h": [3, 6], "skip": False, "note": ""}
t = time.strftime("%Y-%m-%dT%H:%M:%S%z")
if k == "start": s["started"] = s["started"] or t
if k == "done": s["done"] = t; s["frac"] = 1.0
if k.startswith("frac="): s["frac"] = float(k[5:])
s["note"] = note
json.dump(s, open(p, "w"), indent=1)
PYEOF
}
step() { local name=$1; shift; "$@"; local rc=$?; say "$name rc=$rc"; return $rc; }

say "waiting for v41-l3-fid-skip"
while systemctl --user is-active -q v41-l3-fid-skip; do sleep 60; done
say "v41-l3-fid-skip ended (last: $(tail -1 ops/logs/l3_fid_skip.log 2>/dev/null))"

# preflight: STOP on any missing input (nothing has touched the GPU yet)
miss=0
for f in $DEC $SRV $KS $CK/thor.json $OV $ROWS/engram_L1.v41rows $ROWS/engram_L14.v41rows $W/s08/ids64k.txt \
         ops/logs/s0/ids/ids_460000.txt $W/corpus/rows.jsonl $W/corpus/tokens.npy ops/fa/fa_arm.sh ops/zenith/gpuq.sh \
         ops/engine/g2_continuation.py ops/engine/g2.patch $PY; do
  [ -e $f ] || { say "STOP: missing $f"; miss=1; }
done
[ $miss = 0 ] || exit 1
st start "engine_core running: ctx1m -> 460k -> build -> G2 (ops/logs/engine_core.log)"
say "start: v41_decode md5 $(md5sum $DEC | cut -c1-12) (12-05 460k run: ef6c59cd975d)"

# 1. 1M-context re-gate
export V41_BIN=$DEC
if FA_TIMEOUT=4h step ctx1m ops/zenith/gpuq.sh ec-ctx1m ops/fa/fa_arm.sh KU312g_ctx1m_ec $CK $KS 1048576 $W/s08/ids64k.txt 64 1 \
       "V41_SFX=0 DSV4_NVFP4_OVERLAY=$OV" "--chunk 128"; then
  sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; sleep 5
  a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  $PY -I -c "
import json,sys; d=json.load(open('ops/logs/fa/bench/KU312g_ctx1m_ec.json'))
ok = d['seqmax']==1048576 and len(d['prompt_ids'])==65536 and len(d['ids'])==64 and $a>=100
print('[engine-core] ctx1m check: seqmax', d['seqmax'], 'prompt', len(d['prompt_ids']), 'ids', len(d['ids']),
      'prefill_ms %.0f decode %.2f tok/s reclaim $a GiB ->' % (d['prefill_ms'], d['decode_tok_s']), 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)"
  say "ctx1m gate rc=$? ($(grep -m1 'state ' ops/logs/fa/bench/KU312g_ctx1m_ec.log))"
fi
st frac=0.2 "engine_core: ctx1m done, 460k next"

# 2. 460k speed rerun (ops/speed460k.sh argv)
if [ "${EC_SKIP_460K:-0}" = 1 ]; then say "sp460k skipped (EC_SKIP_460K=1)"; else
  for m in "KU312g_c460k_ar_ec|V41_SFX=0 DSV4_NVFP4_OVERLAY=$OV|" "KU312g_c460k_spec_ec|DSV4_NVFP4_OVERLAY=$OV|--spec 3"; do
    IFS='|' read -r tag envs extra <<< "$m"
    [ -f ops/logs/fa/bench/$tag.json ] && { say "$tag json exists, skip"; continue; }
    FA_TIMEOUT=6h step sp-$tag ops/zenith/gpuq.sh sp-$tag ops/fa/fa_arm.sh $tag $CK $KS 524288 ops/logs/s0/ids/ids_460000.txt 256 1 "$envs" "$extra"
  done
fi
st frac=0.45 "engine_core: ctx1m + 460k done, G2 build next"

# 3. build v41_server with the G2 patch (the build is the only change; v41_decode is not rebuilt)
br=$(git -C $ENG branch --show-current)
if [ "$br" != $G2_BRANCH ]; then
  say "STOP: ~/v41-s5 is on '$br', not $G2_BRANCH (apply ops/engine/g2.patch there first); G2 not run"; brc=1
elif ! grep -q 'const bool raw_ids' $ENG/server/server.cpp; then
  say "STOP: server.cpp lacks the G2 raw-ids patch; G2 not run"; brc=1
else
  [ -f $SRV.pre-g2 ] || cp -p $SRV $SRV.pre-g2              # keep the shipped binary (no delete)
  step build ops/zenith/gpuq.sh ec-build bash -c "cd $ENG && scripts/build_v41.sh v41_server"; brc=$?
  [ $brc = 0 ] && [ $SRV -nt $ENG/server/server.cpp ] || { say "STOP: build failed or binary not newer than source"; brc=1; }
fi

# 4-6. G2
if [ $brc = 0 ]; then
  step g2_c1 ops/zenith/gpuq.sh ec-g2-c1 bash ops/engine/engine_core.sh _g2arm c1
  if [ -f $OUT/g2_c1.json ]; then
    step g2_cold ops/zenith/gpuq.sh ec-g2-cold bash ops/engine/engine_core.sh _g2arm cold
  else say "g2_cold not run: no reference $OUT/g2_c1.json"; fi
  step g2_verdict $PY -I ops/engine/g2_continuation.py combine $OUT/g2_verdict.json $OUT/g2_c1.json $OUT/g2_cold.json
fi
st done "engine_core finished: see ops/logs/engine_core.log, ops/logs/fa/bench/KU312g_*_ec.json, $OUT/g2_verdict.json"
say "done"
