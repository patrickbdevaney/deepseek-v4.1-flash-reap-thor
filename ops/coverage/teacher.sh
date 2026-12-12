#!/usr/bin/env bash
# Queue item a (coverage) step 3: teacher passes over the coverage panel chunks, back to back. Gate registered in
# docs/SPRINT_LOG.md 2026-12-04 12:18 (before any data). Mirrors ops/s10_l1b_teacher.sh, with two differences:
#   - the chunks live in $W/coverage/corpus_cov_<x>; each is symlinked as $W/s1/corpus_cov_<x> because s03
#     (V41_S1=<tag>) reads $W/s1/corpus_<tag> (never a copy, never overwritten);
#   - routing/ is KEPT (top-6 ids + weights per layer, ~4 B x 6 x 40 per token, ~0.3 GB per chunk): it is the
#     dropped-set mass measurement. Only the Engram gathers are deleted after retire.
# Start ONLY after the lever 2 report (one GPU job at a time; gpuq lane, GPUQ_MIN_GIB=108 inside run_pass.sh):
#   systemd-run --user --unit=v41-cov-teacher --working-directory=$PWD bash -c \
#       "exec ops/coverage/teacher.sh > ops/logs/cov_teacher.log 2>&1 < /dev/null"
# Resumable: a chunk with "cov_<x> s03_rc=0 validation_rc=0" in $W/s1/STATUS is skipped.
# Stops with "[cov] STOP ..." on any failure, "[cov] done ..." at the end.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH
PY=.venv/bin/python
W=${V41_WORK:-$HOME/models/v41-work}
S=$W/s1
FLOOR=60; KB_PER_TOK=62
log() { echo "[cov] $(date -Is) $*"; }
stop() { log "STOP: $*"; exit 1; }
cpu() { systemd-run --user --scope -p MemoryMax=6G nice -n 19 "$@"; }
mkdir -p ops/logs/s1
if systemctl --user is-active -q v41-lever2; then stop "v41-lever2 still active (lever 2 report first)"; fi
tags=$($PY -I -c "import json; print(' '.join(c['tag']+':'+str(c['tokens']) for c in json.load(open('$W/coverage/panel_report.json'))['chunks']))")
[ -n "$tags" ] || stop "no chunks in panel_report.json"
for tt in $tags; do
    tag=${tt%%:*}; tok=${tt##*:}
    if grep -q " $tag s03_rc=0 validation_rc=0" $S/STATUS 2>/dev/null; then log "$tag already done"; continue; fi
    src=$W/coverage/corpus_$tag
    [ -f $src/manifest.json ] || stop "$tag: $src/manifest.json missing"
    if [ -e $S/corpus_$tag ] || [ -L $S/corpus_$tag ]; then
        [ "$(readlink -f $S/corpus_$tag)" = "$(readlink -f $src)" ] || stop "$tag: $S/corpus_$tag exists and is not our link"
    else
        ln -s $src $S/corpus_$tag
    fi
    avail=$(df --output=avail -B1G / | tail -1)
    need=$(( (tok * KB_PER_TOK + 1048575) / 1048576 ))
    [ $((avail - need)) -ge $FLOOR ] || stop "$tag: NVMe avail ${avail} GiB - need ${need} GiB < ${FLOOR} GiB"
    log "$tag start ($tok tokens, need ~${need} GiB, avail ${avail} GiB)"
    ops/s1/run_pass.sh $tag > ops/logs/s1/pass_$tag.log 2>&1 < /dev/null
    rc=$?
    [ $rc -eq 0 ] || stop "$tag: run_pass rc=$rc (ops/logs/s1/pass_$tag.log)"
    grep -q " $tag s03_rc=0 validation_rc=0" $S/STATUS || stop "$tag: no passing STATUS line"
    cpu $PY -I ops/s1/retire_pass.py $tag || stop "$tag: retire failed"
    D=$S/s03_$tag
    [ -f $D/routing/L39_idx.npy ] || stop "$tag: routing/L39_idx.npy missing after retire"
    b=$(du -sb $D | cut -f1)
    rm -f $D/engram/L*_vals.npy $D/engram/L*_scales.npy
    a=$(du -sb $D | cut -f1)
    log "$tag finished; retired; dropped Engram gathers ($(( (b - a) / 1048576 )) MiB); kept $(( a / 1048576 )) MiB incl. routing"
done
log "done: every coverage chunk finished"
