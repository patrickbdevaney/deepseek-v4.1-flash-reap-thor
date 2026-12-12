#!/usr/bin/env bash
# Lever 3 teacher scoring (l3_teacher segment; lever 3 REGISTERED SPRINT_LOG 2026-12-07 tick 168). FP-0 chain:
#   1. wait for v41-l3-onpolicy; pack the registered mix (CPU scope 6G) -> $W/s1/corpus_l3op + onpolicy/mix.json
#   2. wait for v41-l3-fdcheck (one GPU job at a time)
#   3. ops/s1/run_pass.sh l3op: Engram hash + gathers (CPU) -> gpuq s03 run (embed, 40 layers, head) -> validation
#      -> $W/s1/s03_l3op/{teacher,engram}. s03 is row-wise (peak = one layer + one row; rows <= 8,192 tokens here,
#      the same size as the cov_d rows that ran at ~26 GiB), so FP-5's chunk fallback is not needed.
#   NEVER retire_pass.py on l3op: it would merge this pass's bank into the S1 saliency total and hole-punch the
#   Engram rows of non-held-out rows, which the trainer reads for every row.
# Log: ops/logs/l3_teacher.log; pass log ops/logs/s1/pass_l3op.log.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH
PY=.venv/bin/python; W=$HOME/models/v41-work; FLOOR=60; KB_PER_TOK=62
say() { echo "[l3-teacher] $(date -Is) $*"; }
sleep 30
while systemctl --user is-active -q v41-l3-onpolicy; do sleep 60; done
n=$(wc -l < $W/lever3/onpolicy/gen.jsonl 2>/dev/null || echo 0)
[ "$n" = 128 ] || { say "STOP: gen.jsonl has $n rows, want 128 (rerun v41-l3-onpolicy: resumable)"; exit 1; }
if [ ! -f $W/s1/corpus_l3op/manifest.json ]; then
  systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY -I ops/levers/l3_onpolicy.py pack --tag l3op --seed 0 \
    || { say "STOP: pack failed"; exit 1; }
fi
tok=$($PY -I -c "import json;print(json.load(open('$W/s1/corpus_l3op/manifest.json'))['tokens_total'])")
say "pack done: corpus_l3op $tok tokens; mix $(tr -d '\n ' < $W/lever3/onpolicy/mix.json | cut -c1-400)"
while systemctl --user is-active -q v41-l3-fdcheck; do sleep 60; done
say "fdcheck ended: $(tail -1 ops/logs/l3_fdcheck.log)"
avail=$(df --output=avail -B1G / | tail -1); need=$(( (tok * KB_PER_TOK + 1048575) / 1048576 ))
[ $((avail - need)) -ge $FLOOR ] || { say "STOP: NVMe avail ${avail} GiB - need ${need} GiB < ${FLOOR} GiB"; exit 1; }
say "teacher pass start ($tok tokens, need ~${need} GiB, avail ${avail} GiB)"
mkdir -p ops/logs/s1
ops/s1/run_pass.sh l3op > ops/logs/s1/pass_l3op.log 2>&1 < /dev/null
rc=$?
say "run_pass rc=$rc ($(grep ' l3op ' $W/s1/STATUS | tail -1))"
exit $rc
