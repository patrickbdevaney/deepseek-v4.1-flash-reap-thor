#!/usr/bin/env bash
# S1 gated chain (docs/S1_DATA.md). Run detached:
#   setsid nohup ops/s1/chain_full.sh > ops/logs/s1/chain_full.log 2>&1 < /dev/null &
# 1. Waits for the 50k DSML slice pass (ops/s1/run_pass.sh dsml50k) to finish. Continues ONLY if its s03 run AND its
#    validation (ops/s1/validate_pass.py: logit sanity, DSML present, stop-token log-probs, routing per expert, bank
#    shapes, pre-registered gates) both returned 0. Then retires the slice's stream.
# 2. Runs the full passes full_a .. full_e one at a time. Before each: no $S/HOLD file (touch it to pause the chain
#    between passes), the Engram restore no longer running (it shares the Seagate and is still growing on the NVMe),
#    and NVMe avail - (pass tokens x 56 KB x 1.1) >= 60 GiB. After each: retire (stream deleted, bank merged into
#    $S/bank, held-out Engram rows kept). Any failure stops the chain and is written to $S/STATUS.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
W=${V41_WORK:-$HOME/models/v41-work}
S=$W/s1
PY=.venv/bin/python
FLOOR=60
log() { echo "[chain] $(date -Is) $*"; }
stop() { log "STOP: $*"; echo "$(date -Is) chain STOP: $*" >> $S/STATUS; exit 1; }
cpu() { systemd-run --user --scope -p MemoryMax=6G nice -n 19 "$@"; }

log "waiting for the dsml50k slice pass"
until grep -q ' dsml50k s03_rc=' $S/STATUS 2>/dev/null; do sleep 300; done
grep -q ' dsml50k s03_rc=0 validation_rc=0' $S/STATUS || stop "dsml50k slice pass or validation failed; full pass NOT started"
[ -e $S/s03_dsml50k/retired.json ] || cpu $PY -I ops/s1/retire_pass.py dsml50k || stop "retire dsml50k failed"
log "slice validated and retired"

for t in a b c d e; do
    tag=full_$t
    [ -e $S/s03_$tag/retired.json ] && { log "$tag already retired"; continue; }
    while [ -e $S/HOLD ]; do sleep 300; done
    tok=$($PY -c "import json;print(json.load(open('$S/corpus_$tag/manifest.json'))['tokens_total'])")
    need=$(( tok * 56000 * 11 / 10 / 1073741824 + 1 ))
    n=0
    while :; do
        avail=$(df --output=avail -B1G / | tail -1 | tr -d ' ')
        if pgrep -f 'ops/restore_engram_rows\.sh' >/dev/null; then why="Engram restore still running"
        elif [ $((avail - need)) -lt $FLOOR ]; then why="NVMe avail ${avail} GiB - ${need} GiB < ${FLOOR} GiB"
        else break; fi
        [ $((n % 12)) -eq 0 ] && log "$tag waiting: $why"
        n=$((n + 1)); sleep 300
    done
    log "$tag start ($tok tokens, ~${need} GiB scratch, avail ${avail} GiB)"
    ops/s1/run_pass.sh $tag > ops/logs/s1/pass_$tag.log 2>&1 || stop "$tag pass failed (ops/logs/s1/pass_$tag.log)"
    cpu $PY -I ops/s1/retire_pass.py $tag || stop "retire $tag failed"
    log "$tag done and retired"
done
echo "$(date -Is) chain DONE: full_a..full_e passed validation; merged bank in $S/bank" >> $S/STATUS
log "all passes done"
