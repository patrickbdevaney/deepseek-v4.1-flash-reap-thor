#!/usr/bin/env bash
# TempQuant (A5) server check; registered SPRINT_LOG 2026-12-09 tick 224. GPU-chain item. Log ops/logs/tempquant_check.log.
set -uo pipefail
cd /home/patrickd/deepseek-v4.1-flash-reap-thor
exec >>ops/logs/tempquant_check.log 2>&1
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
W=$HOME/models/v41-work; OUT=$W/engine_batch; ND=$HOME/v41-s5-tq; REF=$HOME/v41-s5/cuda/build/v41_server
CK=$W/thor/KU312; REGC=c2d42b8; PY=.venv/bin/python; CL=ops/engine/tempquant_client.py
say() { echo "[tq] $(date -Is) $*"; }
[ "$(git -C $ND rev-parse --short=7 HEAD)" = $REGC ] && [ -z "$(git -C $ND status --porcelain --untracked-files=no)" ] || { say "STOP: worktree not clean at $REGC"; exit 1; }
pgrep -x v41_server >/dev/null && { say "STOP: a v41_server is already running"; exit 1; }
ops/zenith/gpuq.sh tq-build bash -c "cd $ND/cuda && bash scripts/build_v41.sh v41_server" || { say "STOP: build failed"; exit 1; }
sess() { ops/zenith/gpuq.sh tq-$1 env DSV4_NVFP4_OVERLAY=$W/thor/overlay_nvfp4_gptq V41_SFX=0 $3 timeout 2h $PY -I $CL session --arm $1 --bin $2 \
  --out $OUT/tq_$1.json --log ops/logs/tq_$1.server.log --server-args "--ckpt $CK --keepset $CK/keepset.json --engram $W/engram_rows --seqmax 65536"; say "$1 rc=$?"; }
rm -f $OUT/tq_*.json
sess ref $REF ""
sess tq $ND/cuda/build/v41_server ""
sess off $ND/cuda/build/v41_server "V41_TEMPQUANT=1"
$PY -I $CL verdict --dir $OUT --out $OUT/tempquant_check.json
say done
