#!/bin/bash
# 1214 SHIP gpu_chain line (CPU only): retire the S1 pass -> split the 14-bucket bank -> position-protect on the 1214
# routing (ops/drift_guard.py) -> solver K=312 (S5_NO_A192=1, 1017 quant-error proxy constants) -> $W/1214/s5/alloc_U312.json.
# Each step is skipped when its output exists. Gates SG1/SG2/SG3/SG5 must be true.
# S5_ERR_JSON: the 1017 s07 alloc.json (a copy is in docs/r1214/inputs/s07_alloc_1017.json).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env1214.sh"
cd $R; exec >> $R/ops/logs/1214_solve.log 2>&1
say "start"; mark r1214_solve started=NOW note='"running"'
cpu() { systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env CUDA_VISIBLE_DEVICES= "$@"; }
grep -q "x1214 s03_rc=0 validation_rc=0" $W14/s1/STATUS 2>/dev/null || { say "FAIL: S1 pass not validated"; mark r1214_solve note='"FAIL: S1 not validated"'; exit 2; }
if [ ! -s $W14/s1/bank_x1214/merged.json ] && [ ! -e $W14/s1/RETIRED_x1214 ]; then
  cpu $PY -I ops/s1/retire_pass.py x1214 || { say "FAIL retire"; exit 3; }; touch $W14/s1/RETIRED_x1214
fi
[ -s $W14/s1/bank/merged.json ] || cpu $PY -I ops/r1214/split_bank.py || { say "FAIL split"; exit 3; }
mkdir -p $W14/s03 $W14/s04 $W14/s5
[ -e $W14/s03/routing ] || ln -s $W14/s1/s03_x1214/routing $W14/s03/routing
[ -s $W14/s04/position_protect.json ] || cpu env DRIFT_ROWS=$W14/s1/corpus_x1214/rows.jsonl $PY -I ops/drift_guard.py protect \
  --out $W14/s04/position_protect.json || { say "FAIL drift protect"; exit 3; }
if [ ! -s $W14/s5/alloc_U312.json ]; then
  cpu env S5_NO_A192=1 S5_ERR_JSON=${S5_ERR_JSON:-$W/s07/alloc.json} $PY -I ops/s5/solver.py sweep --out-dir $W14/s5/sweep --ks 312 || { say "FAIL solver"; exit 4; }
  ok=$(python3 -c "
import json; g=json.load(open('$W14/s5/sweep/alloc_U312.json'))['gates']
t=json.load(open('$W14/s5/sweep/sweep.json'))['tab']['312']
g=dict(g); g['SG6_rerun_same']=t['SG6_rerun_same']   # SG6 is recorded in sweep.json tab, not in alloc gates
print(all(g.get(k) is True for k in ('SG1_bytes','SG2_guards','SG3_caps','SG5_gap','SG6_rerun_same')))")
  [ "$ok" = True ] || { say "FAIL solver gates"; mark r1214_solve note='"FAIL solver gates (do not hand-edit)"'; act "solver gates FAIL"; exit 5; }
  cp $W14/s5/sweep/alloc_U312.json $W14/s5/alloc_U312.json
fi
[ -s $W14/s1/routing_freq_x1214.npz ] || cpu $PY -I ops/r1214/routing_freq.py || say "WARN routing_freq failed (not blocking)"
[ -s $W14/s5/demote_check.json ] || cpu $PY -I ops/r1214/demote_check.py || say "WARN demote_check failed (not blocking)"
sum=$(python3 -c "
import json; d=json.load(open('$W14/s5/alloc_U312.json')); print('bytes', d['bytes'], 'obj %.4f'%d['obj'], 'k', set(d['k_per_layer']), d['level_counts'], 'sha', d['sha256'][:16])")
say "alloc: $sum"; act "solver K=312 done: $sum"
mark r1214_solve done=NOW frac=1.0 note="\"alloc $(echo $sum | cut -c1-120 | tr -d '\"{}')\""
