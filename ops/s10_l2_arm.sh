#!/usr/bin/env bash
# One L2 arm (docs/S10_EVAL_PLAN.md on s5-build): start v41_server for ARM, replay every A192p.e2 suite with that
# file's exact --n and --gen-override at A192p.e2's seqmax (65536), check pairing keys, stop the server.
# Runs as ONE gpuq job. Usage: s10_l2_arm.sh NAME CKPT KEEPSET
# 2026-11-29: fixed to replay A192p.e2 argv (first version used card defaults, which do not pair; SPRINT_LOG 01:15).
set -uo pipefail
NAME=$1 CKPT=$2 KEEP=$3
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/s10_l2.log
REF=$W/eval_results/A192p.e2
BIN=/home/patrickd/v41-s5/cuda/build/v41_server; PORT=8000; SEQMAX=65536
SHA8=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['sha256'][:8])" "$KEEP")
MID="$NAME@$SHA8"
SUITES=$(ls $REF/ | grep -E '\.jsonl$' | grep -v rescored | sed 's/\.jsonl$//')
log() { echo "[l2] $(date -Is) $*" >> $LOG; }
# prints "<n>\t<gen-override json>" from the A192p.e2 header argv
refargs() { python3 -I -c '
import json,sys
a=json.loads(open(sys.argv[1]).readline())["argv"]
print(a[a.index("--n")+1] + "\t" + a[a.index("--gen-override")+1])' "$REF/$1.jsonl"; }
# compares pairing keys of the new file vs A192p.e2 (prints mismatches, empty if ok)
pairchk() { python3 -I -c '
import json,sys
a=json.loads(open(sys.argv[1]).readline()); b=json.loads(open(sys.argv[2]).readline())
bad=[k for k in ("suite","harness_version","item_ids_sha256","gen","seqmax") if a.get(k)!=b.get(k)]
print(" ".join(bad))' "$REF/$1.jsonl" "$W/eval_results/$NAME.l2/$1.jsonl"; }
cd $R
[ "$(python3 -I -c 'import json,sys; print(json.loads(open(sys.argv[1]).readline())["seqmax"])' $REF/guard.ifeval.jsonl)" = $SEQMAX ] \
  || { log "STOP $NAME A192p.e2 seqmax is not $SEQMAX"; exit 1; }
export DSV4_NVFP4_OVERLAY=${V41_L2_OVERLAY:-$W/thor/overlay_nvfp4} V41_SRC=$W/fa/src_mirror
setsid "$BIN" --ckpt "$CKPT" --keepset "$KEEP" --engram $W/engram_rows --seqmax $SEQMAX --host 127.0.0.1 --port $PORT \
  --model "$MID" --spec 3 > $R/ops/logs/s10_l2_server_$NAME.log 2>&1 < /dev/null &
SPID=$!
stop() { kill "$SPID" 2>/dev/null; for i in $(seq 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done; kill -9 "$SPID" 2>/dev/null; }
trap stop EXIT
for i in $(seq 360); do
  curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 "$SPID" 2>/dev/null || { log "STOP $NAME server died during load"; exit 1; }
  sleep 5
done
curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null || { log "STOP $NAME server not ready after 30 min"; exit 1; }
log "$NAME server ready as $MID (pid $SPID, seqmax $SEQMAX)"
for s in $SUITES; do
  out=$W/eval_results/$NAME.l2/$s.jsonl
  if ! { [ -s $out ] && grep -q '"type": "summary"' $out; }; then
    IFS=$'\t' read -r N GO < <(refargs $s)
    log "$NAME $s --n $N --gen-override $GO"
    .venv/bin/python -I ops/eval/run.py run $s --url http://127.0.0.1:$PORT --expect-model "$MID" --tag $NAME.l2 \
      --n "$N" --gen-override "$GO" >> $LOG 2>&1 || log "WARN $NAME $s rc=$? (continuing)"
    kill -0 "$SPID" 2>/dev/null || { log "STOP $NAME server died"; exit 1; }
  fi
  [ -s $out ] && { bad=$(pairchk $s); [ -n "$bad" ] && log "WARN $NAME $s does not pair with A192p.e2: $bad"; }
done
log "$NAME done"
