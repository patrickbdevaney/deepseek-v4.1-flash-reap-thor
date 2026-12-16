#!/bin/bash
# 1214 SHIP gpu_chain line: the KU312 build sweep (ops/r1214/build_sweep.sh) once the solver has written
# $W/1214/s5/alloc_U312.json (q_solve.sh). Resumable end to end: re-queue this line after any failure.
#   1. wait for the allocation (and the S1 banks split_bank.py writes: s03/bank + s1/bank, read by quant.importance)
#   2. lever-1 calibration (CPU): 6 x 8192-token held-in text rows (general agentic code multilingual math science, as
#      1017) of the S1 corpus x1214 copied into their own S1-layout corpus l1x1214 (ops/r1214/l1_subcorpus.py), its own
#      s03 hash + Engram gathers from $W/1214/engram_rows (retire_pass.py hole-punches x1214's held-in gathers, so the
#      S1 pass's cannot be used), asserted non-zero; lever-1 prep on it, held-out-disjoint vs every $W/1214/s1 corpus
#   3. build_sweep.sh, all 40 layers + finish (hard timeouts per GPU step inside; 40 h overall here)
# Progress: ops/progress/state/r1214_build.json (mark), log ops/logs/1214_build.log (+ 1214_sweep.log).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env1214.sh"
cd $R
LOG=$R/ops/logs/1214_build.log
exec >> $LOG 2>&1
export V41_S1=l1x1214 V41_LEVER1_ROOT=$W14/lever1 V41_LEVER1_HELDOUT_GLOB=1
OUT=$W14/thor/KU312
say "start"; mark r1214_build started=NOW note='"waiting for alloc_U312.json"'
ready() { [ -s $W14/s5/alloc_U312.json ] && [ -s $W14/s03/bank/L39.npz ] && [ -s $W14/s1/bank/L39.npz ] \
          && [ -e $OK/rows_L1 ] && [ -e $OK/rows_L14 ] && [ -s $W14/s1/corpus_x1214/manifest.json ]; }
waitfor 48 ready || { say "FAIL: alloc/banks not ready after 48 h"; mark r1214_build note='"FAIL inputs not ready"'; act "build FAIL: inputs"; exit 2; }
cpu() { systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env CUDA_VISIBLE_DEVICES= "$@"; }
fail() { say "FAIL $*"; mark r1214_build note="\"FAIL $*\""; act "build FAIL: $*"; exit 1; }
if [ ! -s $V41_LEVER1_ROOT/config.json ]; then
  cpu $PY -I ops/r1214/l1_subcorpus.py --src $W14/s1/corpus_x1214 --dst $W14/s1/corpus_$V41_S1 || fail "l1 subcorpus"
  cpu $PY -I ops/s03_saliency.py unit hash --taps none --kernels torch || fail "l1 s03 hash"
  for L in 1 14; do cpu $PY -I ops/s03_saliency.py unit engram --layer $L --taps none --kernels torch --engram-dir /nonexistent || fail "l1 engram L$L"; done
  cpu $PY -I ops/r1214/l1_subcorpus.py --check-engram $W14/s1/s03_$V41_S1 || fail "l1 engram gathers zero"
  cpu $PY -I ops/levers/l1_gptq_overlay.py prep || fail "lever-1 prep"
fi
act "KU312 build sweep starting"; mark r1214_build note='"sweep running"'
( while sleep 600; do n=$(ls $OUT.sweep/done 2>/dev/null | wc -l); mark r1214_build frac=$(python3 -c "print(round($n/41,3))") note="\"$n/40 layers\""; done ) &
prog=$!
timeout 40h ops/r1214/build_sweep.sh
rc=$?; kill $prog 2>/dev/null
say "sweep rc=$rc"
if [ $rc -ne 0 ]; then mark r1214_build note="\"FAIL sweep rc=$rc (resumable: re-queue q_build)\""; act "build FAIL rc=$rc"; exit $rc; fi
mark r1214_build done=NOW frac=1.0 note='"PASS: KU312 + overlays + build_1214.json"'; act "KU312 1214 build DONE"
say "done"
