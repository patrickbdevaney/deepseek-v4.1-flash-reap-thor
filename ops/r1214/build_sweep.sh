#!/usr/bin/env bash
# 1214 SHIP build sweep: the shipped U312g recipe (s5_build KU312 + RTN NVFP4 overlay + lever-1 GPTQ overlay) on
# deepseek-ai/DeepSeek-V4.1-Flash-1214, one decoder layer at a time, so ONE download of shard L+3 serves every step:
#   per layer L (in order; resumable at any point, each step recorded in $OUT.sweep/steps.json):
#     wait for shard L+3 (the prefetch ring, ops/r1214/ring.py, keeps up to $AHEAD shards ahead, sha-verified)
#     vision   CPU  s07_quant.py vision-part: 1214 stores vision block L in shard L+3 (staged for `globals`)
#     s5       GPU  s5_build.py write --only L (dense + 384 gate rows from the shard, S5_DENSE_FROM=src; D2 IQ2 search on cuda)
#     check    CPU  s5_build.py check --layers L --partial --sample $SAMPLE (loader mirror + dense/gate == shard +
#                   sampled slots vs the teacher; needs the shard, so it runs here, not at the end)
#     rtn      CPU  s07_quant.py overlay --layers L (RTN NVFP4 dense overlay -> $OUT/overlay_nvfp4)
#     gptq     GPU  l1_gptq_overlay.py layer L (teacher replay through layer L, GPTQ codes, scales from the RTN file;
#                   sequential: needs layer L-1's teacher stream) -> $OUT/overlay_nvfp4_gptq
#     done     marker $OUT.sweep/done/L<L>; the ring then deletes the shard
#   finish (FINISH=1, all 40 layers done): globals (shards 1,2,43-46 + staged vision parts) -> s5 finalize (D2 tables,
#   globals hardlinked, tokenizer, complete) -> check --sample 0 --no-master -> overlay.json (RTN) -> lever-1 finish ->
#   build_1214.json (source_revision = the 1214 revision).
# One sweep is enough: the GPTQ step replays the TEACHER (all 384 MXFP4 experts from the shard, FP8 dense), not the
# student build, so it does not need the finished build.
#
# GPU steps go through ops/zenith/gpuq.sh (GPUQ_MIN_GIB=108), each under a hard timeout. Launch detached:
#   systemd-run --user --unit=v41-1214-sweep --working-directory=$V41_REPO \
#       bash -c "exec ops/r1214/build_sweep.sh < /dev/null"
# Settings (environment): ALLOC PLAN OUT LAYERS FINISH WORKERS SAMPLE AHEAD RING RING_NO_DELETE S5_TIMEOUT L1_TIMEOUT
#   SHARD_WAIT TAG LOG, and the V41_* / S5_* variables below (all have 1214 defaults).
set -uo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); W=${V41_WORK_ROOT:-$HOME/models/v41-work}
cd $R
PY="$R/.venv/bin/python -I"
export V41_SRC=${V41_SRC:-$HOME/models/DeepSeek-V4.1-Flash-1214}
export V41_WORK=${V41_WORK:-$W/1214}
export V41_REV=${V41_REV:-1589ebaad349c28fa53ee02584ff0b48c1728522}
export V41_BASE_REPO=${V41_BASE_REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1214}
export V41_TREE=${V41_TREE:-v41_1214_tree.json}
export V41_D2_MASTER=$V41_SRC S5_DENSE_FROM=src S5_NO_POOL=1
ALLOC=${ALLOC:-$V41_WORK/s5/alloc_U312.json}
PLAN=${PLAN:-$V41_WORK/s5/plan_U312.json}
OUT=${OUT:-$V41_WORK/thor/KU312}
SW=$OUT.sweep
export S5_GLOBALS_DIR=${S5_GLOBALS_DIR:-$V41_WORK/thor/globals}
export V41_VISION_PARTS=${V41_VISION_PARTS:-$SW/vision_parts}
export V41_OVERLAY_OUT=${V41_OVERLAY_OUT:-$OUT/overlay_nvfp4}
export V41_OVERLAY_LEDGER=${V41_OVERLAY_LEDGER:-$SW/overlay_ledger.json}
export V41_LEVER1_ROOT=${V41_LEVER1_ROOT:-$V41_WORK/lever1}
export V41_LEVER1_RTN=$V41_OVERLAY_OUT
export V41_LEVER1_OUT=${V41_LEVER1_OUT:-$OUT/overlay_nvfp4_gptq}
export S5_IMP_WORK=${S5_IMP_WORK:-$V41_WORK}
export GPUQ_MIN_GIB=${GPUQ_MIN_GIB:-108}
LAYERS=${LAYERS:-0-39}; FINISH=${FINISH:-1}; WORKERS=${WORKERS:-12}; SAMPLE=${SAMPLE:-2}; AHEAD=${AHEAD:-3}
RING=${RING:-1}; RING_NO_DELETE=${RING_NO_DELETE:-0}; S5_TIMEOUT=${S5_TIMEOUT:-5400}; L1_TIMEOUT=${L1_TIMEOUT:-3600}
SHARD_WAIT=${SHARD_WAIT:-10800}; TAG=${TAG:-1214}; LOG=${LOG:-$R/ops/logs/1214_sweep.log}
# tail384 (coordinator amendment 2): the 72 pruned experts per layer, IQ1_M (S5 quantizer, D2 importance), written as
# ops/c2/tail_nvme.py .v41tail records straight to NVMe while shard L+3 is present. Runs in the BACKGROUND beside the
# check/rtn/gptq steps (CPU scope, nice 19; 123 s/layer at 4 workers on dry L0) and NEVER fails the layer or the build:
# a failure is logged + recorded in $SW/tail_failed/ and the sweep goes on. TAIL=0 skips it (the default when
# ops/c2/tail_nvme.py is absent: it ships with the 384E release); TAIL_ONLY=1 is the deferred
# tail-only re-sweep (own done dir + ring tag, refetches shards, needs the finished build for keepset/slot_of).
TAIL=${TAIL:-$([ -f $R/ops/c2/tail_nvme.py ] && echo 1 || echo 0)}; TAIL_ONLY=${TAIL_ONLY:-0}; TAIL_WORKERS=${TAIL_WORKERS:-8}; TAIL_TIMEOUT=${TAIL_TIMEOUT:-1800}
export V41_TAIL_OUT=${V41_TAIL_OUT:-$V41_WORK/tail384} V41_TAIL_BUILD=$OUT
DONE=$SW/done; [ "$TAIL_ONLY" = 1 ] && { DONE=$SW/tail_done; TAG=${TAG}tail; TAIL=1; }
OK=${V41_OK_DIR:-$HOME/models/v41_1214_ok}
mkdir -p $DONE $SW/tail_failed $(dirname $LOG)
log() { echo "[sweep] $(date -Is) $*" | tee -a $LOG; }
die() { log "STOP: $*"; exit 1; }
dropc() { echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true; }
cpu() { systemd-run --user --scope -q -p MemoryMax=${CPU_MEM:-6G} nice -n 19 env CUDA_VISIBLE_DEVICES= "$@"; }
expand() { $PY -c "import sys; sys.path.insert(0,'ops/r1214'); import ring; print(' '.join(map(str, ring.parse_layers(sys.argv[1]))))" "$1"; }
step() {  # step L NAME CMD...: run unless recorded, record secs
  local L=$1 s=$2; shift 2
  $PY ops/r1214/sweep.py step-done --out $OUT --layer $L --step $s && return 0
  local t0=$(date +%s)
  log "L$L $s: $*"
  "$@" >> $LOG 2>&1 || die "L$L $s rc=$? (see $LOG)"
  $PY ops/r1214/sweep.py mark --out $OUT --layer $L --step $s --secs $(( $(date +%s) - t0 )) || die "mark L$L $s"
  log "L$L $s done in $(( $(date +%s) - t0 )) s; free $(df -BG --output=avail / | tail -1 | tr -d ' ')"
}
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 60 ] || die "NVMe below the 60 GiB floor"
if [ ! -s $PLAN ]; then
  [ -s $ALLOC ] || die "no plan $PLAN and no solver allocation $ALLOC"
  cpu $PY ops/s5/s5_build.py plan --alloc $ALLOC --out $PLAN >> $LOG 2>&1 || die "plan"
fi
L_LIST=$(expand "$LAYERS")
log "start: plan $PLAN out $OUT layers [$L_LIST] finish $FINISH src $V41_SRC rev $V41_REV work $V41_WORK imp $S5_IMP_WORK"
[ "$TAIL_ONLY" = 1 ] || cpu $PY ops/r1214/sweep.py preflight --plan $PLAN --out $OUT --layers $L_LIST >> $LOG 2>&1 || die "preflight (see $LOG)"
if [ "$RING" = 1 ] && ! systemctl --user is-active -q v41-$TAG-ring; then
  systemctl --user reset-failed v41-$TAG-ring 2>/dev/null
  nd=; [ "$RING_NO_DELETE" = 1 ] && nd=--no-delete
  systemd-run --user --unit=v41-$TAG-ring -p MemoryMax=6G -p Nice=19 -E CUDA_VISIBLE_DEVICES= -E V41_SRC=$V41_SRC \
      -E V41_REV=$V41_REV -E V41_BASE_REPO=$V41_BASE_REPO -E V41_TREE=$V41_TREE --working-directory=$R \
      bash -c "exec $PY ops/r1214/ring.py --layers '$LAYERS' --ahead $AHEAD --done-dir $DONE $nd >> $R/ops/logs/${TAG}_ring.log 2>&1" \
      || die "ring unit"
  log "ring started (v41-$TAG-ring, ahead $AHEAD, no-delete $RING_NO_DELETE)"
fi
S5W="$PY ops/s5/s5_build.py write --plan $PLAN --out $OUT --emit d2 --iq2 cuda --workers $WORKERS"
tail_start() {  # background tail job for layer $1 -> sets TAILPID; never fatal
  TAILPID=; [ "$TAIL" = 1 ] || return 0
  rm -f $SW/tail_failed/L$1
  ( t0=$(date +%s)
    cpu timeout -k 60 $TAIL_TIMEOUT $PY ops/c2/tail_nvme.py quant --layers $1 --workers $TAIL_WORKERS >> $SW/tail.log 2>&1
    rc=$?; echo "$rc $(( $(date +%s) - t0 ))" > $SW/tail_rc.L$1 ) &
  TAILPID=$!
}
tail_wait() {  # wait for layer $1's tail job, record its time, log (never die)
  [ -n "${TAILPID:-}" ] || return 0
  local w0=$(date +%s); wait $TAILPID; TAILPID=
  read trc tsec < $SW/tail_rc.L$1 2>/dev/null || { trc=99; tsec=0; }
  rm -f $SW/tail_rc.L$1
  if [ "$trc" = 0 ]; then
    $PY ops/r1214/sweep.py mark --out $OUT --layer $1 --step tail --secs $tsec >/dev/null 2>&1
    log "L$1 tail done in $tsec s (waited $(( $(date +%s) - w0 )) s after the layer)"
  else
    touch $SW/tail_failed/L$1; log "L$1 tail FAILED rc=$trc (non-fatal; $SW/tail.log; re-run with TAIL_ONLY=1)"
  fi
}
trap '[ -n "${TAILPID:-}" ] && wait $TAILPID' EXIT   # a STOP lets the tail job finish (bounded by TAIL_TIMEOUT): no orphan racing a resume
for L in $L_LIST; do
  [ -e $DONE/L$L ] && continue
  f=$(printf 'model-%05d-of-00048.safetensors' $((L + 3)))
  t0=$(date +%s)
  until [ -e $OK/$f ] && [ -e $V41_SRC/$f ]; do
    [ $(( $(date +%s) - t0 )) -gt $SHARD_WAIT ] && die "L$L: $f not present after $SHARD_WAIT s (ring: ops/logs/${TAG}_ring.log)"
    sleep 20
  done
  [ $(( $(date +%s) - t0 )) -gt 5 ] && $PY ops/r1214/sweep.py mark --out $OUT --layer $L --step wait_shard --secs $(( $(date +%s) - t0 ))
  # a layer adds ~2.6 GiB build + 0.18 GiB overlays: keep the 60 GiB NVMe floor with margin (resumable stop, not a wait)
  [ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge $((60 + ${LAYER_MARGIN_GIB:-4})) ] || die "L$L: NVMe below 60 GiB floor + margin"
  if [ "$TAIL_ONLY" = 1 ]; then tail_start $L; tail_wait $L; touch $DONE/L$L; continue; fi
  step $L vision cpu $PY ops/s07_quant.py vision-part --layers $L
  dropc
  step $L s5 ops/zenith/gpuq.sh $TAG-s5w-L$L systemd-run --user --scope -q -p MemoryMax=40G \
      timeout -k 60 $S5_TIMEOUT $S5W --only $L
  tail_start $L
  step $L check cpu $PY ops/s5/s5_build.py check --build $OUT --keepset $OUT/keepset.json --layers $L --partial --sample $SAMPLE
  step $L rtn cpu $PY ops/s07_quant.py overlay --layers $L
  dropc
  step $L gptq ops/zenith/gpuq.sh $TAG-l1-L$L timeout -k 60 $L1_TIMEOUT $PY ops/levers/l1_gptq_overlay.py layer $L
  $PY ops/r1214/sweep.py layer-ok --out $OUT --layer $L >> $LOG 2>&1 || die "L$L: layer-ok failed"
  tail_wait $L   # before done/L$L: the ring deletes shard L+3 once it is marked
  touch $DONE/L$L
  log "L$L DONE: build $(du -BM --apparent-size $OUT/layer-$(printf %02d $L).safetensors | cut -f1), rtn+gptq $(du -cBM --apparent-size $V41_OVERLAY_OUT/L$(printf %02d $L).safetensors $V41_LEVER1_OUT/L$(printf %02d $L).safetensors | tail -1 | cut -f1)"
done
tailcheck() {  # result -> $V41_TAIL_OUT/check.json; never fatal
  [ "$TAIL" = 1 ] || return 0
  cpu $PY ops/c2/tail_nvme.py check --out $V41_TAIL_OUT --json $V41_TAIL_OUT/check.json >> $SW/tail.log 2>&1 \
    && log "tail384 check PASS ($V41_TAIL_OUT/check.json)" \
    || log "tail384 check FAIL (non-fatal; failed layers: $(ls $SW/tail_failed | tr '\n' ' '); $V41_TAIL_OUT/check.json)"
}
[ "$TAIL_ONLY" = 1 ] && { log "tail-only layers [$L_LIST] done"; tailcheck; exit 0; }
[ "$FINISH" = 1 ] || { log "layers [$L_LIST] done (FINISH=0)"; exit 0; }
for L in $(seq 0 39); do [ -e $DONE/L$L ] || die "finish: layer $L not done"; done
step 99 globals cpu $PY ops/s07_quant.py globals --out $S5_GLOBALS_DIR --parts $V41_VISION_PARTS
step 99 s5final cpu $S5W
step 99 check cpu $PY ops/s5/s5_build.py check --build $OUT --keepset $OUT/keepset.json --sample 0 --no-master
step 99 rtnfinish cpu $PY ops/s07_quant.py overlay
step 99 gptqfinish cpu $PY ops/levers/l1_gptq_overlay.py finish
step 99 reapkeep cp $OUT/keepset.json $OUT/reap_keepset.json   # name cuda/start.sh looks for; byte-identical
step 99 meta cpu $PY ops/r1214/sweep.py meta --plan $PLAN --out $OUT
tailcheck
log "FINISHED $OUT ($(du -sh --apparent-size $OUT | cut -f1))"
