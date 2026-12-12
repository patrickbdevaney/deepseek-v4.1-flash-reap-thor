#!/usr/bin/env bash
# SCREEN loop part: one arm on gamedev.humanevalpack_rust, replaying the CONTROL file's header argv exactly (--n and
# --gen-override from $W/eval_results/<CTRL_TAG>/<suite>.jsonl; U312g.l2 = --n 150, {"thinking_mode": "chat",
# "max_tokens": 4096}) with the S10 L2 server settings (v41_server, seqmax 65536, spec 3, Engram rows, overlay).
# Same structure as ops/levers/l3_l2_arm.sh (left untouched). Runs as ONE gpuq job (the caller wraps it).
#   screen_l2_arm.sh NAME CKPT KEEPSET CTRL_TAG [NMAX]      -> $W/eval_results/NAME.scr/<suite>.jsonl
# env: SCREEN_LOG (default ops/logs/screen.log), SCREEN_OVERLAY (default the GPTQ overlay)
set -uo pipefail
NAME=$1 CKPT=$2 KEEP=$3 CTRL=$4 NMAX=${5:-}
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=${SCREEN_LOG:-$R/ops/logs/screen.log}
SUITE=gamedev.humanevalpack_rust; REF=$W/eval_results/$CTRL/$SUITE.jsonl
BIN=/home/patrickd/v41-s5/cuda/build/v41_server; PORT=8000; SEQMAX=65536
OV=${SCREEN_OVERLAY:-$W/thor/overlay_nvfp4_gptq}
SHA8=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['sha256'][:8])" "$KEEP")
MID="$NAME@$SHA8"
log() { echo "[screen-l2] $(date -Is) $*" >> $LOG; }
cd $R
[ -s $REF ] || { log "STOP $NAME: no control file $REF"; exit 1; }
[ "$(python3 -I -c 'import json,sys; print(json.loads(open(sys.argv[1]).readline())["seqmax"])' $REF)" = $SEQMAX ] \
  || { log "STOP $NAME: control seqmax is not $SEQMAX"; exit 1; }
IFS=$'\t' read -r N GO < <(python3 -I -c '
import json,sys
a=json.loads(open(sys.argv[1]).readline())["argv"]
print(a[a.index("--n")+1] + "\t" + a[a.index("--gen-override")+1])' "$REF")
[ -n "$NMAX" ] && [ "$N" -gt "$NMAX" ] && N=$NMAX
out=$W/eval_results/$NAME.scr/$SUITE.jsonl
if [ -s $out ] && grep -q '"type": "summary"' $out; then log "$NAME: $out complete, skip"; exit 0; fi
export DSV4_NVFP4_OVERLAY=$OV V41_SRC=$W/fa/src_mirror
setsid "$BIN" --ckpt "$CKPT" --keepset "$KEEP" --engram $W/engram_rows --seqmax $SEQMAX --host 127.0.0.1 --port $PORT \
  --model "$MID" --spec 3 > $R/ops/logs/screen_server_$NAME.log 2>&1 < /dev/null &
SPID=$!
stop() { kill "$SPID" 2>/dev/null; for i in $(seq 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done; kill -9 "$SPID" 2>/dev/null; }
trap stop EXIT
for i in $(seq 360); do
  curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 "$SPID" 2>/dev/null || { log "STOP $NAME server died during load"; exit 1; }
  sleep 5
done
curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null || { log "STOP $NAME server not ready after 30 min"; exit 1; }
log "$NAME server ready as $MID (pid $SPID, bin md5 $(md5sum $BIN | cut -c1-12), ckpt $CKPT, overlay $OV); $SUITE --n $N --gen-override $GO (replayed from $CTRL)"
.venv/bin/python -I ops/eval/run.py run $SUITE --url http://127.0.0.1:$PORT --expect-model "$MID" --tag $NAME.scr \
  --n "$N" --gen-override "$GO" >> $LOG 2>&1
rc=$?
kill -0 "$SPID" 2>/dev/null || { log "STOP $NAME server died"; exit 1; }
log "$NAME done rc=$rc"
exit $rc
