#!/usr/bin/env bash
# After S2-lite (run_s2lite.sh ends with `s2lite.py report`): read the registered pick, add the report-only A192
# table, free the scored streams (metrics kept), then the S5 K-D2 build of the pick: plan -> write (gpuq lane job,
# --emit d2 --iq2 cuda, the same IQ2 backend as S2-lite) -> check (CPU). G3 is queued separately once it is wired.
# No pick (no arm met the caps, or the harness validity check failed): A192 stays the spine (11-25 16:5x log entry); stop.
set -uo pipefail
R=$HOME/deepseek-v4.1-flash-reap-thor; V=$HOME/v41-s5; W=$HOME/models/v41-work; S2=$W/s2lite
PY=$R/.venv/bin/python; GPUQ=$R/ops/zenith/gpuq.sh
log() { echo "[after_s2] $(date -Is) $*"; }
log "waiting for S2-lite (unit v41-s2lite2) to end"
while systemctl --user is-active -q v41-s2lite2; do sleep 60; done
[ -f $S2/results.json ] && [ $S2/results.json -nt $S2/config.json ] || { log "STOP: no S2-lite results.json (see ops/logs/s2lite.log)"; exit 1; }
pick=$($PY -I -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["pick"] or "")' $S2/results.json) || { log "STOP: results.json unreadable"; exit 1; }
log "registered pick: [${pick:-none}] ($(grep -m1 'Pick:' $R/docs/S2LITE_RESULTS.md 2>/dev/null | cut -c1-300))"
cd $V
systemd-run --user --scope -q -p MemoryMax=6G env V41_SRC=$W/fa/src_mirror nice -n 19 $PY -I ops/s5/s2_vs_a192.py > $S2/vs_a192.log 2>&1 \
  && log "vs-A192 table written (docs/S2LITE_VS_A192.md, reporting only)" || log "WARN: s2_vs_a192.py failed ($S2/vs_a192.log); not a gate, continuing"
[ -n "$pick" ] || { log "STOP: no pick -> A192 stays the spine (runbook fail rule). No S5 build."; exit 0; }
# free the scored streams of every arm (metrics/ are kept, so report and the A192 table can be re-run)
for d in $S2/run/*/*/; do rm -f "$d/h.npy" "$d/pre_mix.npy"; rm -rf "$d/state" "$d/journal" "$d/cache"; done
log "streams freed; NVMe avail $(df -BG --output=avail $W | tail -1 | tr -d ' ')"
alloc=$V/work-s5/sweep_abcde/alloc_$pick.json; plan=$W/s5/plan_$pick.json; out=$W/thor/K$pick
mkdir -p $W/s5
$PY -I ops/s5/s5_build.py plan --alloc $alloc --out $plan || { log "STOP: plan failed"; exit 1; }
need=$((107 + 60)); avail=$(df -BG --output=avail $W | tail -1 | tr -dc 0-9)
[ "$avail" -ge "$need" ] || { log "STOP: NVMe avail ${avail} GiB < ${need} (build ~107 + 60 floor)"; exit 1; }
export GPUQ_MIN_GIB=108
log "S5 write start -> $out"
$GPUQ s5-write-$pick systemd-run --user --scope -p MemoryMax=40G env V41_SRC=$W/fa/src_mirror $PY $V/ops/s5/s5_build.py write \
  --plan $plan --out $out --emit d2 --iq2 cuda --workers 12 > $R/ops/logs/s5_write.log 2>&1 || { log "STOP: S5 write failed (ops/logs/s5_write.log)"; exit 1; }
log "S5 write done; check"
systemd-run --user --scope -q -p MemoryMax=6G env V41_SRC=$W/fa/src_mirror nice -n 19 $PY -I ops/s5/s5_build.py check --build $out --keepset $out/keepset.json --sample 2 \
  > $R/ops/logs/s5_check.log 2>&1 || { log "STOP: S5 check failed (ops/logs/s5_check.log)"; exit 1; }
log "S5 check PASS; next: G3 (queued separately)"
