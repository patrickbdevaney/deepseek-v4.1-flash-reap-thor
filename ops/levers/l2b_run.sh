#!/usr/bin/env bash
# Lever 2b gate run (docs/levers/LEVER2_PLAN.md "Arm 2b: REGISTERED", 2026-12-06 05:58, before data). Needs
# "[l2b-build] ... done" in ops/logs/l2b_build.log. G1 data: U2b (KU312_2b + GPTQ overlay) on every S10 L1 held-out row,
# written beside lever 2's U312g control rows in $W/lever2/ab/<panel> (same engine binary md5 ef6c59cd975d, same overlay
# and argv; s5_g3 provenance.json aborts on any mismatch, finished control rows skip). Then 8k AR speed of 2b, then the
# coverage re-score of U2b (score.sh's loop, no report) for C1/C3. The gate report is a separate CPU step.
#   systemd-run --user --unit=v41-l2b-run --working-directory=$HOME/deepseek-v4.1-flash-reap-thor bash -c "exec ops/levers/l2b_run.sh < /dev/null"
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; V=/home/patrickd/v41-s5; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/l2b_run.log
PY="$R/.venv/bin/python -I"
export GPUQ_MIN_GIB=108 V41_BIN=$V/cuda/build/v41_decode V41_SRC=$W/fa/src_mirror
log() { echo "[l2b-run] $(date -Is) $*" >> $LOG; }
dropc() { echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true; }
OV=$W/thor/overlay_nvfp4_gptq; B=$W/lever2/b/KU312_2b
cd $R
grep -q "^\[l2b-build\] [^ ]* done$" ops/logs/l2b_build.log || { log "STOP: 2b build not done"; exit 1; }
md5=$(md5sum $V41_BIN | cut -c1-12); [ "$md5" = ef6c59cd975d ] || { log "STOP: bin md5 $md5 != lever-2 control ef6c59cd975d"; exit 1; }
log "start (bin md5 $md5)"
for p in dsml50k old_confirm full_a full_b full_d full_e; do
  rows=$($PY $V/ops/s5/s10_l1.py rows $p 2>/dev/null); [ -n "$rows" ] || continue
  for arm in "U312g $W/thor/KU312" "U2b $B"; do
    set -- $arm
    log "kl $1 $p"
    dropc; V41_G3_OVERLAY=$OV V41_G3_PANEL=$p V41_G3_OUT=$W/lever2/ab/$p V41_G3_ROWS=$rows ops/zenith/gpuq.sh l2b-$1-$p \
      $PY $V/ops/s5/s5_g3.py kl $1 $2 $2/keepset.json >> $LOG 2>&1 || { log "STOP kl $1 $p"; exit 1; }
  done
done
I8=ops/logs/s0/ids/ids_8192.txt
if [ ! -f ops/logs/fa/bench/KU312L2b_c8k_ar.json ]; then
  log "speed KU312L2b_c8k_ar"
  dropc; FA_TIMEOUT=10h ops/zenith/gpuq.sh l2b-speed ops/fa/fa_arm.sh KU312L2b_c8k_ar $B $B/keepset.json 524288 $I8 256 3 "V41_SFX=0 DSV4_NVFP4_OVERLAY=$OV" "" >> $LOG 2>&1 || { log "STOP speed"; exit 1; }
fi
# coverage re-score of U2b: score.sh's loop WITHOUT its report step (report.py report would overwrite the shipped
# $W/coverage/results.json + docs/COVERAGE_RESULT.md); C1/C3 are computed by ops/levers/l2b_report.py.
for p in $($PY -c "import json; print(' '.join(c['tag'] for c in json.load(open('$W/coverage/panel_report.json'))['chunks']))"); do
  grep -q " $p s03_rc=0 validation_rc=0" $W/s1/STATUS || { log "STOP: coverage teacher $p not validated"; exit 1; }
  rows=$($PY ops/coverage/report.py rows $p) || { log "STOP rows $p"; exit 1; }
  log "cov kl U2b $p"
  dropc; V41_G3_OVERLAY=$OV V41_G3_PANEL=$p V41_G3_OUT=$W/coverage/score/$p V41_G3_ROWS=$rows ops/zenith/gpuq.sh l2b-cov-$p \
    $PY $V/ops/s5/s5_g3.py kl U2b $B $B/keepset.json >> $LOG 2>&1 || { log "STOP cov kl U2b $p"; exit 1; }
done
log "done"
