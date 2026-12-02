#!/usr/bin/env bash
# After the S5 build passes its CPU check (ops/logs/after_s2.log "S5 check PASS"): G3 as registered (SPRINT_LOG
# 2026-11-26 ~12:0x): 4 speed arms via ops/fa/fa_arm.sh (same arguments as the FA206 G3), engine kl32 of the build and
# of A192 (control) via ~/v41-s5/ops/s5/s5_g3.py, then the report. One gpuq job each. Stops on any failure.
set -uo pipefail
R=$HOME/deepseek-v4.1-flash-reap-thor; V=$HOME/v41-s5; W=$HOME/models/v41-work
PICK=${PICK:-U312}; B=$W/thor/K$PICK; TAG=K$PICK
export V41_BIN=$V/cuda/build/v41_decode   # D2-capable engine (s5-build)
PY=$R/.venv/bin/python; GPUQ=$R/ops/zenith/gpuq.sh; export GPUQ_MIN_GIB=108
log() { echo "[after_s5] $(date -Is) $*"; }
log "waiting for the S5 check"
until grep -q 'S5 check PASS' $R/ops/logs/after_s2.log; do
  grep -q 'STOP' <(grep -A99 'registered pick: \[' $R/ops/logs/after_s2.log | tail -n +2) && { log "STOP: after_s2 stopped"; exit 1; }
  systemctl --user is-active -q v41-after-s2 || grep -q 'S5 check PASS' $R/ops/logs/after_s2.log || { log "STOP: after_s2 ended without a PASS"; exit 1; }
  sleep 60
done
cd $R
I8=ops/logs/s0/ids/ids_8192.txt; I200=ops/logs/s0/ids/ids_200000.txt
for a in "c8k_ar $I8 V41_SFX=0 -" "c8k_spec $I8 - --spec 3" "c200k_ar $I200 V41_SFX=0 -" "c200k_spec $I200 - --spec 3"; do
  set -- $a; t=$1; ids=$2; envs=$3; shift 3; extra="$*"; [ "$envs" = - ] && envs=""; [ "$extra" = - ] && extra=""
  log "G3 speed ${TAG}_$t"
  $GPUQ g3-${TAG}_$t ops/fa/fa_arm.sh ${TAG}_$t $B $B/keepset.json 524288 $ids 256 3 "$envs" "$extra" || { log "STOP: speed arm $t failed (ops/logs/fa/bench/${TAG}_$t.log)"; exit 1; }
done
# no MemoryMax scope here: the engine child holds the ~107 GiB model and would be killed by a small cgroup cap (fa_arm.sh runs uncapped too)
for arm in "build $B $B/keepset.json" "a192 $W/thor/A192 $W/s04/keepset.json"; do
  set -- $arm
  log "G3 kl $1"
  $GPUQ g3-kl-$1 env V41_SRC=$W/fa/src_mirror $PY -I $V/ops/s5/s5_g3.py kl $1 $2 $3 >> $R/ops/logs/s5_g3.log 2>&1 \
    || { log "STOP: kl $1 failed (ops/logs/s5_g3.log)"; exit 1; }
done
systemd-run --user --scope -q -p MemoryMax=6G env V41_SRC=$W/fa/src_mirror nice -n 19 $PY -I $V/ops/s5/s5_g3.py report $PICK $TAG >> $R/ops/logs/s5_g3.log 2>&1 || { log "STOP: report failed"; exit 1; }
log "G3 verdict: $($PY -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["verdict"])' $W/s5/g3/results.json)"
