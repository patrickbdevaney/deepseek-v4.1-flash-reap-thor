# sourced by the GPTQ-IQ1M / gsq_pilot drivers (wave B3; registrations in docs/SPRINT_LOG.md 2026-12-07)
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; V=/home/patrickd/v41-s5
LOG=$R/ops/logs/gptq_iq1m.log; PY="$R/.venv/bin/python -I"
L=${GPTQ1M_LAYER:-17}; D=$W/gptq_iq1m/pilot/L$(printf %02d $L)
OV=$W/thor/overlay_nvfp4_gptq; KU=$W/thor/KU312
export V41_BIN=$V/cuda/build/v41_decode V41_SRC=$W/fa/src_mirror
log() { echo "[gptq-iq1m] $(date -Is) $*" >> $LOG; }
# one GPU step through the lane (the chain does NOT wrap drivers in gpuq; GPUQ_HELD=1 only if a caller already holds it)
gq() { local tag=$1; shift; if [ "${GPUQ_HELD:-0}" = 1 ]; then "$@"; else GPUQ_MIN_GIB=108 $R/ops/zenith/gpuq.sh "$tag" "$@"; fi; }
need_selftest() { CUDA_VISIBLE_DEVICES= $PY -c "import json,sys; sys.exit(0 if json.load(open('$W/gptq_iq1m/selftest.json')).get('pass') else 1)" 2>/dev/null \
  || { log "STOP: $W/gptq_iq1m/selftest.json missing or not pass (run: $PY ops/levers/gptq_iq1m.py selftest)"; exit 1; }; }
need_bin() { local m; m=$(md5sum $V41_BIN | cut -c1-12); [ "$m" = ef6c59cd975d ] \
  || { log "STOP: engine md5 $m != the U312g control rows' ef6c59cd975d"; exit 1; }; }
# engine kl32 of ARM (build BUILD) on "panel:row" items -> OUTROOT/<panel>/ARM/metrics (s5_g3, as lever 2 / 2b)
engine_kl() { local arm=$1 build=$2 outroot=$3; shift 3; local it p r
  for it in "$@"; do p=${it%%:*}; r=${it##*:}
    [ -f $outroot/$p/$arm/metrics/r$(printf %05d $r).npz ] && continue
    log "kl $arm $p:$r"
    V41_G3_OVERLAY=$OV V41_G3_PANEL=$p V41_G3_OUT=$outroot/$p V41_G3_ROWS=$r gq gptq1m-kl-$arm-$p-$r \
      $PY $V/ops/s5/s5_g3.py kl $arm $build $KU/keepset.json >> $LOG 2>&1 || { log "STOP: kl $arm $p:$r"; exit 1; }
  done; }
