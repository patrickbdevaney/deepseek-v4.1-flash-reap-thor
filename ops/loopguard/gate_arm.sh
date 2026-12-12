#!/usr/bin/env bash
# A1 gate GPU job (ONE gpuq job; started by ops/loopguard/gate.sh, never by hand). Server settings = the cached
# U312g.l2 run (ops/s10_l2_arm.sh via weekend_queue V41_L2_OVERLAY=overlay_nvfp4_gptq; same as
# ops/levers/l3_l2_arm.sh): v41_server --ckpt KU312 --keepset KU312/keepset.json --engram engram_rows --seqmax 65536
# --spec 3, DSV4_NVFP4_OVERLAY=overlay_nvfp4_gptq, V41_SRC=fa/src_mirror. In front of it: the loopguard proxy
# (frozen detector + policy). Each suite replays the U312g.l2 header's own --n / --gen-override (memory:
# eval-replay-baseline-argv). Order: controls first (CPU check, STOP on FAIL), then the fired items.
#   gate_arm.sh G_DIR
set -uo pipefail
G=$1
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/a1_gate.log
BASE=$W/eval_results/U312g.l2
BIN=/home/patrickd/v41-s5/cuda/build/v41_server; PORT=8000; PPORT=8001; SEQMAX=65536
KU=$W/thor/KU312; KEEP=$KU/keepset.json
OV=$W/thor/overlay_nvfp4_gptq
PY=$R/.venv/bin/python
NAME=U312gA1
SHA8=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['sha256'][:8])" "$KEEP")
MID="$NAME@$SHA8"
SUITES="gamedev.humanevalpack_rust gamedev.humanevalpack_cpp mlsys.kernelbench_l1 quantum.qiskit_he quantum.qiskit_he_hard rtl.rtllm rtl.verilogeval_v2 quant.financereasoning_pot"
log() { echo "[a1-arm] $(date -Is) $*" >> $LOG; }
# prints "<n>\t<gen-override json>" from the BASELINE (U312g.l2) header argv
refargs() { python3 -I -c '
import json,sys
a=json.loads(open(sys.argv[1]).readline())["argv"]
n=a[a.index("--n")+1] if "--n" in a else ""
print(n + "\t" + a[a.index("--gen-override")+1])' "$BASE/$1.jsonl"; }
cd $R
[ "$(python3 -I -c 'import json,sys; print(json.loads(open(sys.argv[1]).readline())["seqmax"])' $BASE/gamedev.humanevalpack_rust.jsonl)" = $SEQMAX ] \
  || { log "STOP baseline seqmax is not $SEQMAX"; exit 1; }
for f in $G/fired.json $G/controls.json $KU/tokenizer.json; do [ -s $f ] || { log "STOP missing $f"; exit 1; }; done
export DSV4_NVFP4_OVERLAY=$OV V41_SRC=$W/fa/src_mirror
setsid "$BIN" --ckpt "$KU" --keepset "$KEEP" --engram $W/engram_rows --seqmax $SEQMAX --host 127.0.0.1 --port $PORT \
  --model "$MID" --spec 3 > $R/ops/logs/a1_gate_server.log 2>&1 < /dev/null &
SPID=$!
setsid $PY -I ops/loopguard/proxy.py --upstream http://127.0.0.1:$PORT --port $PPORT --backend v41 \
  --tokenizer $KU/tokenizer.json --log $G/proxy.jsonl > $R/ops/logs/a1_gate_proxy.log 2>&1 < /dev/null &
PPID_=$!
stop() {
  kill "$PPID_" 2>/dev/null
  kill "$SPID" 2>/dev/null; for i in $(seq 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done; kill -9 "$SPID" 2>/dev/null
}
trap stop EXIT
for i in $(seq 360); do
  curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 "$SPID" 2>/dev/null || { log "STOP server died during load"; exit 1; }
  sleep 5
done
curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null || { log "STOP server not ready after 30 min"; exit 1; }
curl -sf http://127.0.0.1:$PPORT/v1/models | grep -q "\"$MID\"" || { log "STOP proxy not serving $MID"; exit 1; }
log "server ready as $MID (pid $SPID, bin md5 $(md5sum $BIN | cut -c1-12)); proxy pid $PPID_ $(head -1 $R/ops/logs/a1_gate_proxy.log | cut -c1-200)"
runset() {   # runset TAG IDS_JSON
  local tag=$1 ids=$2 rc=0
  for s in $SUITES; do
    python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); d=d.get("fired",d); sys.exit(0 if d.get(sys.argv[2]) else 1)' $ids $s || continue
    IFS=$'\t' read -r N GO < <(refargs $s)
    NARG=(); [ -n "$N" ] && NARG=(--n "$N")
    log "$tag $s ${NARG[*]} --gen-override $GO"
    $PY -I ops/loopguard/run_ids.py $s --ids-json $ids --url http://127.0.0.1:$PPORT --expect-model "$MID" --tag $tag \
      "${NARG[@]}" --gen-override "$GO" >> $LOG 2>&1 || { log "WARN $tag $s rc=$?"; rc=1; }
    kill -0 "$SPID" 2>/dev/null || { log "STOP server died"; exit 1; }
    kill -0 "$PPID_" 2>/dev/null || { log "STOP proxy died"; exit 1; }
  done
  return $rc
}
# ---- control: non-fired items through the proxy must reproduce the cached rows exactly, with no fire
if [ ! -s $G/ctrl.json ]; then
  runset A1gC.l2 $G/controls.json || { log "STOP control run failed"; exit 1; }
  mv $G/proxy.jsonl $G/proxy_ctrl.jsonl 2>/dev/null
  $PY -I ops/loopguard/gate_check.py ctrl $W/eval_results/A1gC.l2 $BASE $G/controls.json $G/proxy_ctrl.jsonl > $G/ctrl.json
fi
python3 -I -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' $G/ctrl.json \
  || { log "STOP CONTROL FAIL $(tr -d '\n ' < $G/ctrl.json | cut -c1-600) -> gate INVALID as registered"; exit 3; }
log "CONTROL PASS $(tr -d '\n ' < $G/ctrl.json | cut -c1-300)"
# ---- arm: the fired items
runset A1g.l2 $G/fired.json; rc=$?
log "arm done rc=$rc"
exit $rc
