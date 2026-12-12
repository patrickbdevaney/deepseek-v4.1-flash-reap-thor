#!/usr/bin/env bash
# Standard lever SCREEN (harness registered SPRINT_LOG 2026-12-07 "SCREEN harness"; statistic in ops/levers/screen.py).
#   screen.sh ARM CKPT [KEEPSET]
# env:
#   SCREEN_REG      REQUIRED: a substring of docs/SPRINT_LOG.md that is the arm's own screen registration (register
#                   before data: the script refuses to run without it)
#   SCREEN_RULE     standard (default) | l3-1207
#   SCREEN_LOOP     1 = the arm declares loop_target=1: also run the Rust loop part (150 items, control argv replayed)
#   SCREEN_OVERLAY  NVFP4 dense overlay the engine loads (default $W/thor/overlay_nvfp4_gptq = U312g's)
#   SCREEN_NOOP     optional noop build dir: P1 plumbing (noop scores bit-identically to U312g on full_a rows)
#   SCREEN_LOG      default ops/logs/screen_<ARM>.log
# GPU steps, each ONE gpuq job (GPUQ_MIN_GIB=108): kl on the 12 rows (s5_g3.py kl, all 6 panels in one job);
# [P1 noop]; [loop: P3 server equivalence once per v41_server md5 (10 Rust items of U312g vs U312g.l2) -> on FAIL a
# control re-run U312gS on the current server (once per md5) -> candidate 150 items]. Then the CPU report.
# Resumable: finished kl rows / complete eval files are skipped.
# GPU time (estimate from measured lever-2b per-row walls and the U312g.l2 Rust wall, `screen.py estimate`):
#   kl 12 rows ~1.55 h; loop part +1.23 h (+0.16 h P3 the first time per server md5; +1.23 h if P3 fails).
set -uo pipefail
ARM=$1 CKPT=$2 KEEP=${3:-$2/keepset.json}
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; V=/home/patrickd/v41-s5; W=/home/patrickd/models/v41-work
PY="$R/.venv/bin/python -I"
export SCREEN_LOG=${SCREEN_LOG:-$R/ops/logs/screen_$ARM.log}
LOG=$SCREEN_LOG; RULE=${SCREEN_RULE:-standard}; OV=${SCREEN_OVERLAY:-$W/thor/overlay_nvfp4_gptq}
export GPUQ_MIN_GIB=108 V41_BIN=$V/cuda/build/v41_decode V41_SRC=$W/fa/src_mirror PATH=/usr/local/cuda/bin:$PATH
S=$W/screens/$ARM; C=$W/screens/_control
log() { echo "[screen] $(date -Is) $*" | tee -a $LOG; }
cd $R
[ -n "${SCREEN_REG:-}" ] && grep -qF -- "$SCREEN_REG" docs/SPRINT_LOG.md || { log "STOP $ARM: SCREEN_REG not found in SPRINT_LOG (register before data)"; exit 2; }
[ -f $CKPT/thor.json ] && [ -f $KEEP ] && [ -d $OV ] || { log "STOP $ARM: missing ckpt/keepset/overlay ($CKPT $KEEP $OV)"; exit 2; }
ctrl_sha=$(python3 -I -c "import json; print(json.load(open('$W/lever2/ab/full_a/U312g/provenance.json'))['bin_sha256'])")
[ "$(sha256sum $V41_BIN | cut -d' ' -f1)" = "$ctrl_sha" ] || { log "STOP $ARM: v41_decode differs from the U312g control engine"; exit 2; }
mkdir -p $S $C
log "start $ARM ckpt $CKPT rule $RULE loop ${SCREEN_LOOP:-0} reg '$SCREEN_REG'"

# ---- kl on the 12 rows (one gpuq job, all panels)
cat > $S/kl_job.sh <<EOS
set -euo pipefail
cd $R
for p in dsml50k full_a full_b full_d full_e old_confirm; do
  rows=\$($PY ops/levers/screen.py panel-rows \$p)
  V41_G3_OVERLAY=$OV V41_G3_PANEL=\$p V41_G3_OUT=$S/kl/\$p V41_G3_ROWS=\$rows $PY $V/ops/s5/s5_g3.py kl $ARM $CKPT $KEEP
done
EOS
ops/zenith/gpuq.sh scr-$ARM-kl bash $S/kl_job.sh >> $LOG 2>&1 || { log "STOP kl"; exit 1; }

# ---- optional P1 noop plumbing (full_a rows of the 12)
NOOPARG=""
if [ -n "${SCREEN_NOOP:-}" ]; then
  rows=$($PY ops/levers/screen.py panel-rows full_a)
  V41_G3_OVERLAY=$OV V41_G3_PANEL=full_a V41_G3_OUT=$S/p1/full_a V41_G3_ROWS=$rows ops/zenith/gpuq.sh scr-$ARM-noop \
    $PY $V/ops/s5/s5_g3.py kl ${ARM}noop $SCREEN_NOOP $SCREEN_NOOP/keepset.json >> $LOG 2>&1 || { log "STOP noop"; exit 1; }
  NOOPARG="--noop ${ARM}noop"
fi

# ---- optional loop part
LOOPARG=""
if [ "${SCREEN_LOOP:-0}" = 1 ]; then
  SUITE=gamedev.humanevalpack_rust; KU=$W/thor/KU312
  smd5=$(md5sum $V/cuda/build/v41_server | cut -c1-12)
  P3=$C/p3_rust_$smd5.json
  if [ ! -s $P3 ]; then
    rm -rf $W/eval_results/U312gP3R$smd5.scr
    ops/zenith/gpuq.sh scr-p3-$smd5 env SCREEN_OVERLAY=$W/thor/overlay_nvfp4_gptq ops/levers/screen_l2_arm.sh U312gP3R$smd5 $KU $KU/keepset.json U312g.l2 10 \
      >> $LOG 2>&1 || { log "STOP P3 run"; exit 1; }
    $PY ops/levers/screen.py p3 $W/eval_results/U312gP3R$smd5.scr/$SUITE.jsonl $W/eval_results/U312g.l2/$SUITE.jsonl 10 > $P3
  fi
  if python3 -I -c "import json,sys; sys.exit(0 if json.load(open('$P3'))['pass'] else 1)"; then
    CT=U312g.l2; log "P3 PASS (server $smd5 reproduces U312g.l2 on 10 Rust items): control = cached U312g.l2"
  else
    CT=U312gS$smd5.scr; log "P3 FAIL $(cat $P3): control re-run on the current server as $CT"
    ops/zenith/gpuq.sh scr-ctrl-$smd5 env SCREEN_OVERLAY=$W/thor/overlay_nvfp4_gptq ops/levers/screen_l2_arm.sh U312gS$smd5 $KU $KU/keepset.json U312g.l2 \
      >> $LOG 2>&1 || { log "STOP control re-run"; exit 1; }
  fi
  ops/zenith/gpuq.sh scr-$ARM-l2 env SCREEN_OVERLAY=$OV ops/levers/screen_l2_arm.sh $ARM $CKPT $KEEP U312g.l2 >> $LOG 2>&1 || { log "STOP candidate loop run"; exit 1; }
  LOOPARG="--loop $CT"
fi

systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/levers/screen.py report $ARM --rule $RULE $LOOPARG $NOOPARG >> $LOG 2>&1 \
  || { log "STOP report"; exit 1; }
log "done $ARM: $(python3 -I -c "import json; print(json.load(open('$S/screen.json'))['verdict'])") -> $S/screen.json, docs/screens/$ARM.md"
