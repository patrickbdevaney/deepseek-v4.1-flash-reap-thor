#!/usr/bin/env bash
# S10 L1b step 3: teacher passes over the held-out tool-call panel chunks, back to back (registered in SPRINT_LOG
# 2026-11-30 10:14, amended 10:30 and 11:17 before any teacher data). Run as a systemd user unit:
#   systemd-run --user --unit=v41-s10-l1b-teacher --working-directory=$PWD bash -c \
#       "exec ops/s10_l1b_teacher.sh > ops/logs/s10_l1b_teacher.log 2>&1 < /dev/null"
# Per chunk corpus_l1b_<x> (ops/logs/s10_l1b_panel.json order):
#   - skip if s1/STATUS already has "l1b_<x> s03_rc=0 validation_rc=0" (restart resumes);
#   - start ONLY if cumulative teacher GPU wall + next-chunk estimate <= 24 h (estimate 2.5 h until one chunk is
#     measured, then 1.1 x the longest measured chunk), and NVMe avail - need >= 60 GiB, need = tokens x 62 KB
#     (the S1 chain's 56 KB/token x 1.1: residual stream ~41 KB + unpunched Engram gathers ~12.7 KB + routing);
#   - ops/s1/run_pass.sh l1b_<x> (GPU part through gpuq, GPUQ_MIN_GIB=108; validation);
#   - retire (ops/s1/retire_pass.py: stream, journal, state deleted; an all-held-out pass is never merged), then
#     delete the Engram gathers and routing of this pass: the L1b scorer reads only teacher/ (ops/lib/metrics.teacher).
# Stops with "[l1b] STOP ..." on any failure, "[l1b] done ..." when the cap or the panel ends.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH
PY=.venv/bin/python
W=${V41_WORK:-$HOME/models/v41-work}
S=$W/s1
CAP=$((24 * 3600)); FLOOR=60; KB_PER_TOK=62
log() { echo "[l1b] $(date -Is) $*"; }
stop() { log "STOP: $*"; exit 1; }
cpu() { systemd-run --user --scope -p MemoryMax=6G nice -n 19 "$@"; }
mkdir -p ops/logs/s1
tags=$($PY -I -c "import json; print(' '.join(c['tag']+':'+str(c['tokens']) for c in json.load(open('ops/logs/s10_l1b_panel.json'))['chunks']))")
gpu_wall() {   # summed and max wall (s) of finished l1b gpuq receipts
    awk -F'\t' '$2 ~ /^s1-l1b_/ && $4 == 0 {s += $5; if ($5 > m) m = $5} END {print s + 0, m + 0}' ops/logs/gpuq/receipts.tsv
}
for tt in $tags; do
    tag=${tt%%:*}; tok=${tt##*:}
    if grep -q " $tag s03_rc=0 validation_rc=0" $S/STATUS 2>/dev/null; then log "$tag already done"; continue; fi
    read -r used mx < <(gpu_wall)
    est=$(( mx > 0 ? mx * 11 / 10 : 9000 ))
    if [ $((used + est)) -gt $CAP ]; then
        log "done: cap reached before $tag (teacher GPU wall ${used} s + est ${est} s > ${CAP} s)"; exit 0
    fi
    avail=$(df --output=avail -B1G / | tail -1)
    need=$(( (tok * KB_PER_TOK + 1048575) / 1048576 ))
    [ $((avail - need)) -ge $FLOOR ] || stop "$tag: NVMe avail ${avail} GiB - need ${need} GiB < ${FLOOR} GiB"
    log "$tag start ($tok tokens, need ~${need} GiB, avail ${avail} GiB, GPU wall so far ${used} s, est ${est} s)"
    ops/s1/run_pass.sh $tag > ops/logs/s1/pass_$tag.log 2>&1 < /dev/null
    rc=$?
    [ $rc -eq 0 ] || stop "$tag: run_pass rc=$rc (ops/logs/s1/pass_$tag.log)"
    grep -q " $tag s03_rc=0 validation_rc=0" $S/STATUS || stop "$tag: no passing STATUS line"
    cpu $PY -I ops/s1/retire_pass.py $tag || stop "$tag: retire failed"
    D=$S/s03_$tag
    b=$(du -sb $D | cut -f1)
    rm -f $D/engram/L*_vals.npy $D/engram/L*_scales.npy
    rm -rf $D/routing
    a=$(du -sb $D | cut -f1)
    log "$tag finished; retired; dropped Engram gathers + routing ($(( (b - a) / 1048576 )) MiB); kept $(( a / 1048576 )) MiB"
done
read -r used mx < <(gpu_wall)
log "done: every chunk finished (teacher GPU wall ${used} s)"
