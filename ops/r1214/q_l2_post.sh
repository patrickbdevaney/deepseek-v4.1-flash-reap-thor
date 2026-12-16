#!/bin/bash
# 1214 SHIP gpu_chain line (GPU, POST-SHIP, INFORMATIONAL: never blocks, never un-ships; registered 12-14 with the gates).
# L2 on the shipped 1214 build, replaying the STORED 1017-U312g run (eval_results/U312g.l2, docs/S10_L2_STATS_U312g.md)
# suite by suite with that run's own header argv (--n, --gen-override) and seqmax (memory: replay the baseline header's
# argv/gen/seqmax, not card defaults), served by the shipped v1.1 engine ($V41_ENGINE v41_server, the binary G-SMOKE used)
# with the 1214 GPTQ overlay, --spec 3, --seqmax <U312g header seqmax>, the 1214 Engram rows. Then KernelBench rescore
# (gpuq) and the paired statistics vs U312g (ops/eval/l2_stats.py, L2_PAIRS_ONLY) -> docs/1214_L2_POST.md.
# Pairing keys (suite, harness_version, item_ids_sha256, gen, seqmax) are checked per suite; a mismatch is logged and
# l2_stats marks that row MISMATCH (excluded from pooled). Resumable per suite (a suite with a summary line is skipped).
# rc: 0 done, 2 not ready (G-SMOKE not PASS), 1 a run failed (re-queue resumes). Log ops/logs/1214_l2_post.log.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env1214.sh"
cd $R
B=${B1214:-$W14/thor/KU312}; KEEP=$B/keepset.json; OVL=$B/overlay_nvfp4_gptq; G=$W14/gates
REF=$W/eval_results/U312g.l2; TAG=U312g1214; OUTD=$W/eval_results/$TAG.l2
BIN=$V41_ENGINE/cuda/build/v41_server; PORT=8015; LOG=$R/ops/logs/1214_l2_post.log
log() { echo "[1214 l2-post] $(date -Is) $*" >> $LOG; }
verdict() { python3 -I -c "import json,sys; print(json.load(open(sys.argv[1])).get('verdict'))" "$1" 2>/dev/null || echo missing; }
SUITES=$(ls $REF/ | grep -E '\.jsonl$' | grep -v rescored | sed 's/\.jsonl$//')
refargs() { python3 -I -c '
import json,sys
a=json.loads(open(sys.argv[1]).readline())["argv"]
print(a[a.index("--n")+1] + "\t" + a[a.index("--gen-override")+1])' "$REF/$1.jsonl"; }
pairchk() { python3 -I -c '
import json,sys
a=json.loads(open(sys.argv[1]).readline()); b=json.loads(open(sys.argv[2]).readline())
print(" ".join(k for k in ("suite","harness_version","item_ids_sha256","gen","seqmax") if a.get(k)!=b.get(k)))' "$REF/$1.jsonl" "$OUTD/$1.jsonl"; }
done_suite() { [ -s $OUTD/$1.jsonl ] && grep -q '"type": "summary"' $OUTD/$1.jsonl; }

# ------------------------------------------------------------------------------------------- GPU part (inside gpuq)
if [ "${1:-}" = gpu ]; then
  SEQMAX=$2; MID=$3
  export DSV4_NVFP4_OVERLAY=$OVL
  cd $V41_ENGINE/cuda
  setsid "$BIN" --ckpt "$B" --keepset "$KEEP" --engram $W14/engram_rows --seqmax $SEQMAX --host 127.0.0.1 --port $PORT \
    --model "$MID" --spec 3 > $R/ops/logs/1214_l2_server.log 2>&1 < /dev/null &
  SPID=$!
  stop() { kill "$SPID" 2>/dev/null; for i in $(seq 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done; kill -9 "$SPID" 2>/dev/null; }
  trap stop EXIT
  cd $R
  for i in $(seq 360); do
    curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break
    kill -0 "$SPID" 2>/dev/null || { log "STOP server died during load"; exit 1; }
    sleep 5
  done
  curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null || { log "STOP server not ready after 30 min"; exit 1; }
  log "server ready as $MID (pid $SPID, seqmax $SEQMAX, overlay $OVL)"
  for s in $SUITES; do
    done_suite $s && continue
    IFS=$'\t' read -r N GO < <(refargs $s)
    log "$s --n $N --gen-override $GO"
    $PY -I ops/eval/run.py run $s --url http://127.0.0.1:$PORT --expect-model "$MID" --tag $TAG.l2 \
      --n "$N" --gen-override "$GO" >> $LOG 2>&1 || log "WARN $s rc=$? (continuing)"
    kill -0 "$SPID" 2>/dev/null || { log "STOP server died"; exit 1; }
  done
  exit 0
fi

# ------------------------------------------------------------------------------------------- driver
log "start build $B"
v=$(verdict $G/g_smoke.json)
[ "$v" = PASS ] || { log "SKIP: G-SMOKE $v (needs PASS); informational, not run"; mark r1214_l2 note="\"waiting: G-SMOKE $v\""; exit 2; }
[ -d $REF ] && [ -s $R/docs/S10_L2_STATS_U312g.md ] || { log "STOP: stored U312g L2 results missing"; exit 1; }
SEQMAX=$(python3 -I -c "
import json,glob,sys
s={json.loads(open(f).readline())['seqmax'] for f in glob.glob('$REF/*.jsonl') if not f.endswith('.rescored.jsonl')}
assert len(s)==1, s; print(s.pop())") || { log "STOP: U312g headers disagree on seqmax"; exit 1; }
SHA8=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['sha256'][:8])" $KEEP)
MID="$TAG@$SHA8"
mark r1214_l2 started=NOW note='"running (informational)"'
mkdir -p $OUTD
need=0; for s in $SUITES; do done_suite $s || need=1; done
if [ $need = 1 ]; then
  act "L2 post-ship (informational) starting: replay of U312g.l2 argv at seqmax $SEQMAX as $MID"
  GPUQ_MIN_GIB=108 timeout -k 300 30h ops/zenith/gpuq.sh 1214-l2-post bash $R/ops/r1214/q_l2_post.sh gpu $SEQMAX "$MID" >> $LOG 2>&1
  rc=$?; pkill -x v41_server 2>/dev/null
  log "L2 gpu rc=$rc"
  [ $rc -eq 0 ] || { mark r1214_l2 note="\"FAIL gpu rc=$rc (resumable: re-queue)\""; act "L2 post-ship gpu rc=$rc (informational; resumable)"; exit 1; }
fi
for s in $SUITES; do
  done_suite $s || { log "WARN $s incomplete"; continue; }
  bad=$(pairchk $s); [ -n "$bad" ] && log "WARN $s does not pair with U312g.l2: $bad"
done
# KernelBench: the stored U312g file is rescored (heavy verifier, server down), so rescore ours the same way
KB=$OUTD/mlsys.kernelbench_l1.jsonl
if [ -s $KB ] && [ ! -s $OUTD/mlsys.kernelbench_l1.rescored.jsonl ]; then
  GPUQ_MIN_GIB=108 timeout -k 300 4h ops/zenith/gpuq.sh 1214-l2-rescore $PY -I ops/eval/run.py rescore $KB >> $LOG 2>&1 \
    || log "WARN KernelBench rescore rc=$? (l2_stats reports it NOT RESCORED)"
fi
L2_ARMS="U312g=U312g.l2,$TAG=$TAG.l2" L2_PAIRS="$TAG:U312g" L2_PAIRS_ONLY=1 \
  $PY -I ops/eval/l2_stats.py --out docs/1214_L2_POST.md >> $LOG 2>&1 || { log "FAIL l2_stats"; exit 1; }
python3 -I - docs/1214_L2_POST.md <<'P' >> $LOG
from pathlib import Path
import sys
p = Path(sys.argv[1]); t = p.read_text()
head = ("# 1214 POST-SHIP L2 (informational)\n\nDeepSeek-V4.1-Flash-1214-U312 (GPTQ overlay, v1.1 engine) vs the stored 1017 U312g "
        "L2 run, replaying U312g.l2's per-suite argv and seqmax. Informational only: registered 2026-12-14 as never blocking "
        "and never un-shipping. Generated by ops/r1214/q_l2_post.sh with ops/eval/l2_stats.py.\n\n")
if not t.startswith("# 1214 POST-SHIP"):
    p.write_text(head + t)
P
res=$(python3 -I -c "
rows=[l for l in open('docs/1214_L2_POST.md') if 'POOLED' in l]
out=[]
for l in rows:
    c=[x.strip() for x in l.strip().strip('|').split('|')]
    out.append(f'{c[2]}: {c[4]} vs {c[5]} (p {c[8]}; trunc {c[10]})')
print('; '.join(out) or 'no pooled rows')")
line="L2-POST (informational) U312g-1214 vs stored 1017 U312g, replayed argv: $res -> docs/1214_L2_POST.md"
echo "- $(date -Is) [DeepSeek-1214] RESULT $line" >> $R/docs/SPRINT_LOG.md
act "$line"; log "$line"
mark r1214_l2 done=NOW frac=1.0 note='"done (informational)"'
