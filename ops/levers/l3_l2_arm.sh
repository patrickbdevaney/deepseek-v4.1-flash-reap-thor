#!/usr/bin/env bash
# Lever 3 gate: one L2 arm on a SUITE SUBSET (copy of ops/s10_l2_arm.sh, which is left untouched). Same server settings
# (v41_server, seqmax 65536, spec 3, engram rows, GPTQ overlay) and the same A192p.e2 argv replay (--n, --gen-override)
# as the cached U312g.l2 run, so pairing keys match. Runs as ONE gpuq job.
#   l3_l2_arm.sh NAME CKPT KEEPSET "SUITE SUITE ..." [NMAX]
# NMAX (optional) caps --n (P3 server-equivalence prefix runs); custom suites (no --n in their argv) run whole.
set -uo pipefail
NAME=$1 CKPT=$2 KEEP=$3 SUITES=$4 NMAX=${5:-}
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/l3_gate.log
REF=$W/eval_results/A192p.e2
BIN=/home/patrickd/v41-s5/cuda/build/v41_server; PORT=8000; SEQMAX=65536
OV=$W/thor/overlay_nvfp4_gptq
SHA8=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['sha256'][:8])" "$KEEP")
MID="$NAME@$SHA8"
log() { echo "[l3-l2] $(date -Is) $*" >> $LOG; }
refargs() { python3 -I -c '
import json,sys
a=json.loads(open(sys.argv[1]).readline())["argv"]
n=a[a.index("--n")+1] if "--n" in a else ""
print(n + "\t" + a[a.index("--gen-override")+1])' "$REF/$1.jsonl"; }
cd $R
for s in $SUITES; do [ -s $REF/$s.jsonl ] || { log "STOP $NAME: no A192p.e2 reference for $s"; exit 1; }; done
export DSV4_NVFP4_OVERLAY=$OV V41_SRC=$W/fa/src_mirror
setsid "$BIN" --ckpt "$CKPT" --keepset "$KEEP" --engram $W/engram_rows --seqmax $SEQMAX --host 127.0.0.1 --port $PORT \
  --model "$MID" --spec 3 > $R/ops/logs/l3_gate_server_$NAME.log 2>&1 < /dev/null &
SPID=$!
stop() { kill "$SPID" 2>/dev/null; for i in $(seq 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done; kill -9 "$SPID" 2>/dev/null; }
trap stop EXIT
for i in $(seq 360); do
  curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 "$SPID" 2>/dev/null || { log "STOP $NAME server died during load"; exit 1; }
  sleep 5
done
curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null || { log "STOP $NAME server not ready after 30 min"; exit 1; }
log "$NAME server ready as $MID (pid $SPID, bin md5 $(md5sum $BIN | cut -c1-12), ckpt $CKPT)"
rc_all=0
for s in $SUITES; do
  out=$W/eval_results/$NAME.l2/$s.jsonl
  if ! { [ -s $out ] && grep -q '"type": "summary"' $out; }; then
    IFS=$'\t' read -r N GO < <(refargs $s)
    NARG=()
    if [ -n "$N" ]; then
      [ -n "$NMAX" ] && { [ "$N" -eq 0 ] || [ "$N" -gt "$NMAX" ]; } && N=$NMAX
      NARG=(--n "$N")
    fi
    log "$NAME $s ${NARG[*]} --gen-override $GO"
    .venv/bin/python -I ops/eval/run.py run $s --url http://127.0.0.1:$PORT --expect-model "$MID" --tag $NAME.l2 \
      "${NARG[@]}" --gen-override "$GO" >> $LOG 2>&1 || { log "WARN $NAME $s rc=$?"; rc_all=1; }
    kill -0 "$SPID" 2>/dev/null || { log "STOP $NAME server died"; exit 1; }
  fi
done
log "$NAME done rc_all=$rc_all"
exit $rc_all
