#!/usr/bin/env bash
# F-A detached driver (docs/FA_RESULTS.md, docs/SPRINT_SCHEDULE.md milestone 1). Launch detached, e.g.
#   systemd-run --user --unit=v41-fa -p KillMode=process ops/fa/run_fa.sh      (log: ops/logs/fa/run_fa.log)
# 0. Waits until every pass in fa_config.json "wait_for_s1" is retired ($W/s1/s03_<p>/retired.json) AND merged into the
#    S1 bank ($W/s1/bank/merged.json). The config is re-read every poll, so it can be changed while this waits.
#    $W/fa/HOLD pauses before every step. This script never touches $W/s1/HOLD (the coordinator removes it after F-A).
# 1. CPU, MemoryMax=6G nice 19: select (worst-bucket K-set, S1 + old bank), alloc (Q2_K/Q3_K, A192 byte cap, bytes.json).
# 2. GPU lane, exclusive, MemoryMax=40G: build = cut layers from POOL384 + s07 two-phase GPTQ for the rest + finish.
# 3. GPU lane: G3 = F-A AR + spec-3 at 8k and 200k (seqmax 524288, 256 tokens, 3 runs) + A192 8k AR/spec controls.
# 4. GPU lane: L1 panels (lib/replay, F-A vs A192 on identical held-out rows), one gpuq job per panel.
# 5. CPU: report -> $W/fa/<name>/results.json + docs/FA_RESULTS.md results section. Every step resumes from its markers.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
W=${V41_WORK:-$HOME/models/v41-work}
PY=.venv/bin/python
CFG=${FA_CONFIG:-ops/fa/fa_config.json}
MIR=$W/fa/src_mirror
L=ops/logs/fa
mkdir -p $L $W/fa
export GPUQ_MIN_GIB=108
log() { echo "[fa] $(date -Is) $*"; }
cfgv() { $PY -c "import json;print(json.load(open('$CFG'))$1)"; }
cpu() { systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env V41_SRC=$MIR "$@"; }
q() { ops/zenith/gpuq.sh "$@"; }
hold() { local n=0; while [ -e $W/fa/HOLD ]; do [ $((n % 12)) -eq 0 ] && log "HOLD ($W/fa/HOLD) before $1"; n=$((n+1)); sleep 300; done; }
stop() { log "STOP: $*"; echo "$(date -Is) STOP: $*" >> $W/fa/STATUS; exit 1; }

log "start (pid $$)"
n=0
while :; do
    why=$($PY - <<EOF
import json, os
c = json.load(open("$CFG"))
need = c["wait_for_s1"] if c["use_s1_bank"] else []
mj = "$W/s1/bank/merged.json"
merged = json.load(open(mj))["passes"] if os.path.exists(mj) else []
miss = [p for p in need if not os.path.exists(f"$W/s1/s03_{p}/retired.json") or p not in merged]
print(",".join(miss))
EOF
)
    [ -z "$why" ] && break
    [ $((n % 6)) -eq 0 ] && log "waiting for S1 passes retired+merged: $why (S1 STATUS: $(tail -1 $W/s1/STATUS 2>/dev/null))"
    n=$((n + 1)); sleep 600
done
NAME=$(cfgv "['name']")
D=$W/fa/$NAME
mkdir -p $D
log "S1 condition met; building $NAME (k $(cfgv "['k']")), config sha $(sha256sum $CFG | cut -c1-12)"
cp $CFG $D/fa_config.used.json
[ -e $MIR/model-00047-of-00048.safetensors ] || cpu $PY ops/fa/fa.py mirror || stop "mirror failed"

hold select
if [ ! -e $D/keepset.json ]; then
    cpu $PY ops/fa/fa.py select --verbose > $L/select_$NAME.log 2>&1 || stop "select failed ($L/select_$NAME.log)"
fi
log "select: $(grep -m1 '^keep-set' $L/select_$NAME.log)"
hold alloc
if [ ! -e $D/alloc.json ]; then
    cpu $PY ops/fa/fa.py alloc > $L/alloc_$NAME.log 2>&1 || stop "alloc failed ($L/alloc_$NAME.log)"
fi
log "alloc: $(grep -m1 '^alloc' $L/alloc_$NAME.log)"

hold build
# the build path was smoke-tested on the lane first (fa-smoke: cut + GPTQ L0/L1 + L1 replay L0/L1); never start a
# multi-hour build on a failed or unfinished smoke
until grep -q -e "SMOKE OK" -e "SMOKE FAIL" $L/smoke.log 2>/dev/null; do sleep 300; done
grep -q "SMOKE OK" $L/smoke.log || stop "fa-smoke failed ($L/smoke.log): fix before building"
B=$W/thor/$NAME
done_build() { $PY -c "import json,sys;sys.exit(0 if json.load(open('$B/thor.json')).get('complete') else 1)" 2>/dev/null; }
if ! done_build; then
    q fa-build-$NAME systemd-run --user --scope -q -p MemoryMax=$(cfgv "['build_mem_max']") env V41_SRC=$MIR \
        $PY ops/fa/fa.py build > $L/build_$NAME.log 2>&1 || stop "build failed ($L/build_$NAME.log)"
    done_build || stop "build finished without complete=true"
fi
log "build complete: $(du -sh --apparent-size $B | cut -f1)"

I=ops/logs/s0/ids
SM=$(cfgv "['bench']['seqmax']"); BN=$(cfgv "['bench']['n']"); BR=$(cfgv "['bench']['repeat']"); SK=$(cfgv "['bench']['spec']")
arm() {   # tag ckpt keep ids envs extra
    [ -s $L/bench/$1.json ] && return 0
    hold "g3 $1"
    q fa-g3-$1 ops/fa/fa_arm.sh $1 $2 $3 $SM $4 $BN $BR "$5" "$6" || stop "G3 arm $1 failed ($L/bench/$1.log)"
}
KF=$D/keepset.json; KA=$W/s04/keepset.json; A=$W/thor/A192
arm ${NAME}_c8k_ar     $B $KF $I/ids_8192.txt   "V41_SFX=0" ""
arm ${NAME}_c8k_spec   $B $KF $I/ids_8192.txt   ""          "--spec $SK"
arm A192_c8k_ar        $A $KA $I/ids_8192.txt   "V41_SFX=0" ""
arm A192_c8k_spec      $A $KA $I/ids_8192.txt   ""          "--spec $SK"
arm ${NAME}_c200k_ar   $B $KF $I/ids_200000.txt "V41_SFX=0" ""
arm ${NAME}_c200k_spec $B $KF $I/ids_200000.txt ""          "--spec $SK"
cpu $PY ops/fa/fa.py report > $L/report_$NAME.log 2>&1 || log "report after G3 failed (see $L/report_$NAME.log)"
log "G3 done: $(tail -1 $L/report_$NAME.log)"

for p in $(cfgv "['l1_panels']" | tr -d "[]',"); do
    [ -e $D/l1/$p/DONE ] && continue
    hold "l1 $p"
    s1=$p; [ $p = old_confirm ] && s1=
    q fa-l1-$p systemd-run --user --scope -q -p MemoryMax=$(cfgv "['build_mem_max']") env V41_SRC=$MIR V41_S1=$s1 \
        $PY ops/fa/fa.py l1 $p > $L/l1_${NAME}_$p.log 2>&1 || stop "L1 panel $p failed ($L/l1_${NAME}_$p.log)"
    log "L1 $p done"
done
cpu $PY ops/fa/fa.py report > $L/report_$NAME.log 2>&1 || stop "report failed ($L/report_$NAME.log)"
v=$(tail -1 $L/report_$NAME.log)
echo "$(date -Is) $NAME DONE: $v (docs/FA_RESULTS.md)" >> $W/fa/STATUS
log "DONE: $v"
