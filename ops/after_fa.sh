#!/usr/bin/env bash
# F-A L1 is DONE with verdict FAIL, so A192 stays the spine and FA206 is the build to park (S2-lite fa_fq reads its
# weights through the links, from the Seagate). After the running g0b-rerun turn: park FA206 -> release S1 HOLD
# (full_c..e). HOLD is released only if all 40 FA206 layer files are symlinks (copied and verified).
set -uo pipefail
R=$HOME/deepseek-v4.1-flash-reap-thor; W=$HOME/models/v41-work
cd $R
log() { echo "[after_fa] $(date -Is) $*"; }
grep -q 'FA206 DONE: verdict FAIL' $W/fa/STATUS || { log "STOP: no FA206 FAIL verdict"; exit 1; }
export GPUQ_MIN_GIB=100
ops/zenith/gpuq.sh park-fa206 bash $R/ops/park_build.sh FA206 > $R/ops/logs/park_FA206.run.log 2>&1; rc=$?
D=$W/thor/FA206
left=$(find $D -maxdepth 1 -type f -name 'layer-*.safetensors' | wc -l)
links=$(find $D -maxdepth 1 -type l -name 'layer-*.safetensors' | wc -l)
log "park rc=$rc, $links linked, $left not parked"
if [ $rc = 0 ] && [ $left = 0 ] && [ $links = 40 ]; then rm $W/s1/HOLD && log "HOLD released"; else log "STOP: HOLD kept"; exit 1; fi
