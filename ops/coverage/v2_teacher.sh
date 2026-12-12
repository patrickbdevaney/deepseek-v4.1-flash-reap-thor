#!/usr/bin/env bash
# Coverage panel v2 teacher pass driver (REGISTERED in docs/SPRINT_LOG.md before any v2 teacher data: "Coverage panel
# v2"). Queued as one line of $W/gpu_chain/queue.txt (the chain runs `bash <this file>`). Same teacher path as v1
# (ops/coverage/teacher.sh): s03 hash/engram/run per chunk, ops/s1/validate_pass.py (cov_* amendments apply: tags are
# cov_2x), ops/s1/retire_pass.py (all rows held out -> never merged into the S1 bank), routing/ + teacher/ kept, Engram
# gathers dropped. Differences, both from the 12-07 15:00 incident rule: every CUDA-touching step (hash, engram, s03 run)
# is ONE gpuq job per chunk (ops/coverage/v2_pass_gpu.sh), and every CPU step runs with CUDA_VISIBLE_DEVICES=.
#   PILOT FIRST: the first unfinished chunk (cov_2a on a fresh start) is timed; the driver writes
#   $W/coverage/v2/pilot.json (measured gpuq seconds, extrapolated total for the remaining chunks) and STOPs (rc 3)
#   if pilot + extrapolation > V2_TEACHER_CAP_H (default 24 GPU-h). A STOP is not a drop: relaunch with a larger cap
#   after a decision. NVMe: refuses a chunk (rc 2) if free - 62 KB/token < 60 GiB.
# After the last chunk: the CPU m report (ops/coverage/v2_report.py m -> $W/coverage/v2/m.json).
# VOID chunks (2026-12-09 tick 228): a chunk whose validation gates fail is VOID per the registration ("reported as VOID,
# never dropped or imputed"), so it is logged, kept unretired (never scored: v2_report/v2_score read STATUS) and the
# driver goes on to the next chunk; it is not rerun. A validator CRASH (no fresh validation.json with hard_failures)
# still STOPs. The pilot timing is taken from a VOID pilot too (it measures wall time, not data).
# Resumable: chunks with "<tag> s03_rc=0 validation_rc=0" in $W/s1/STATUS are skipped. Log ops/logs/cov2_teacher.log.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor
W=${V41_WORK:-$HOME/models/v41-work}
S=$W/s1; V2=$W/coverage/v2; LOG=${V2_LOG:-$R/ops/logs/cov2_teacher.log}
PY="$R/.venv/bin/python -I"
REG_SHA=8114b7aa0726b3011dc574adccb79fd1ccca4be985408957c99b344eec78f55c
CAP_H=${V2_TEACHER_CAP_H:-24}
FLOOR=60; KB_PER_TOK=62
B_SEC_PER_TOK=0.0219   # per-token slope, least-squares fit over 19 S1/L1b/coverage passes (docs/COVERAGE_PLAN_V2.md)
export PATH=/usr/local/cuda/bin:$PATH
cd $R; mkdir -p ops/logs/s1
log() { echo "[cov2] $(date -Is) $*" >> $LOG; }
stop() { log "STOP: $1"; exit ${2:-1}; }
cpu() { systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env CUDA_VISIBLE_DEVICES= "$@"; }

[ -f $V2/panel_report.json ] && [ -f $V2/panel_manifest.json ] || stop "panel v2 not built"
got=$(sha256sum $V2/panel_manifest.json | cut -c1-64)
[ "$got" = "$REG_SHA" ] || stop "manifest sha256 $got != registered $REG_SHA"
tags=$(env CUDA_VISIBLE_DEVICES= $PY -c "import json; print(' '.join(c['tag']+':'+str(c['tokens']) for c in json.load(open('$V2/panel_report.json'))['chunks']))")
[ -n "$tags" ] || stop "no chunks"
log "start: manifest $REG_SHA, chunks $tags, cap ${CAP_H} h"
pilot_done=$([ -f $V2/pilot.json ] && echo 1 || echo 0)
pilot_check() {  # uses $tag $tok; STOPs rc 3 over the cap
    if [ "$pilot_done" = 0 ]; then
        sec=$(awk -F'\t' -v t="s1-$tag" '$2==t && $4==0 {s=$5} END {print s+0}' ops/logs/gpuq/receipts.tsv)
        env CUDA_VISIBLE_DEVICES= $PY - "$V2" "$tag" "$tok" "$sec" "$B_SEC_PER_TOK" "$CAP_H" <<'EOP' >> $LOG 2>&1
import json, sys, time
v2, tag, tok, sec, b, cap = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
P = json.load(open(f"{v2}/panel_report.json"))
rest = [c for c in P["chunks"] if c["tag"] > tag]
F = max(sec - b * tok, 0.0)                       # pilot-calibrated per-chunk fixed cost
est = sum(F + b * c["tokens"] for c in rest)
out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "pilot": tag, "pilot_tokens": tok, "pilot_gpuq_s": sec,
       "b_s_per_tok": b, "F_s_per_chunk": F, "rest_chunks": len(rest), "rest_tokens": sum(c["tokens"] for c in rest),
       "rest_est_s": est, "total_est_h": (sec + est) / 3600, "cap_h": cap, "within_cap": (sec + est) / 3600 <= cap}
json.dump(out, open(f"{v2}/pilot.json", "w"), indent=1)
print(f"[cov2] pilot {tag}: {sec:.0f} s for {tok} tokens (F {F:.0f} s/chunk, b {b*1000:.1f} ms/tok); "
      f"rest {len(rest)} chunks est {est/3600:.1f} h; total {out['total_est_h']:.1f} h vs cap {cap} h")
sys.exit(0 if out["within_cap"] else 3)
EOP
        prc=$?
        pilot_done=1
        [ $prc -eq 0 ] || stop "pilot extrapolation exceeds the ${CAP_H} h cap ($V2/pilot.json); decision needed, relaunch with V2_TEACHER_CAP_H=<h>" 3
    fi
}
for tt in $tags; do
    tag=${tt%%:*}; tok=${tt##*:}
    if grep -q " $tag s03_rc=0 validation_rc=0" $S/STATUS 2>/dev/null; then log "$tag already done"; continue; fi
    if grep -q " $tag s03_rc=0 validation_rc=1" $S/STATUS 2>/dev/null; then
        log "$tag VOID (validation failed earlier; not rerun)"; pilot_check; continue
    fi
    src=$W/coverage/corpus_$tag
    [ -f $src/manifest.json ] || stop "$tag: $src/manifest.json missing"
    if [ -e $S/corpus_$tag ] || [ -L $S/corpus_$tag ]; then
        [ "$(readlink -f $S/corpus_$tag)" = "$(readlink -f $src)" ] || stop "$tag: $S/corpus_$tag exists and is not our link"
    else
        ln -s $src $S/corpus_$tag
    fi
    avail=$(df --output=avail -B1G / | tail -1)
    need=$(( (tok * KB_PER_TOK + 1048575) / 1048576 ))
    [ $((avail - need)) -ge $FLOOR ] || stop "$tag: NVMe avail ${avail} GiB - need ${need} GiB < ${FLOOR} GiB (free NVMe, then relaunch)" 2
    log "$tag start ($tok tokens, need ~${need} GiB, avail ${avail} GiB)"
    GPUQ_INSIDE=1 GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh s1-$tag bash ops/coverage/v2_pass_gpu.sh $tag \
        > ops/logs/s1/pass_$tag.log 2>&1 < /dev/null
    rc=$?
    [ $rc -eq 0 ] || stop "$tag: gpu pass rc=$rc (ops/logs/s1/pass_$tag.log)"
    D=$S/s03_$tag
    cpu $PY ops/s1/validate_pass.py $tag > $D/validation.out 2>&1; vrc=$?
    echo "$(date -Is) $tag s03_rc=0 validation_rc=$vrc" >> $S/STATUS
    if [ $vrc -ne 0 ]; then
        { [ -n "$(find $D/validation.json -newer ops/logs/s1/pass_$tag.log 2>/dev/null)" ] && \
          env CUDA_VISIBLE_DEVICES= $PY -c "import json,sys; sys.exit(0 if json.load(open('$D/validation.json'))['hard_failures'] else 1)"; } \
            || stop "$tag: validator crashed rc=$vrc ($D/validation.out)"
        log "$tag VOID: validation gates failed ($D/validation.json); kept unretired"
        pilot_check; continue
    fi
    cpu $PY ops/s1/retire_pass.py $tag || stop "$tag: retire failed"
    [ -f $D/routing/L39_idx.npy ] || stop "$tag: routing/L39_idx.npy missing after retire"
    b=$(du -sb $D | cut -f1); rm -f $D/engram/L*_vals.npy $D/engram/L*_scales.npy; a=$(du -sb $D | cut -f1)
    log "$tag finished; retired; dropped Engram gathers ($(( (b - a) / 1048576 )) MiB); kept $(( a / 1048576 )) MiB"
    pilot_check
done
cpu $PY ops/coverage/v2_report.py m >> $LOG 2>&1 || stop "m report failed"
log "done: every v2 chunk finished; m report $V2/m.json"
