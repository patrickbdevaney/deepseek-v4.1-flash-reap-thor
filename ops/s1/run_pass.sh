#!/usr/bin/env bash
# S1 teacher pass for one corpus $V41_WORK/s1/corpus_<tag> (docs/S1_DATA.md). Run it detached:
#   setsid nohup ops/s1/run_pass.sh <tag> > ops/logs/s1/pass_<tag>.log 2>&1 < /dev/null &
# 1. CPU/IO units OUTSIDE the GPU lane, under a 6 GiB memory scope: Engram hashes, then the two Engram row gathers
#    (each a sequential sweep of a ~94 GB table on the Seagate; reading only). They never touch the GPU, so they do not
#    hold the lane that other jobs need.
# 2. The GPU units (embed, 40 layers, head) through the lane: GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh s1-<tag> ...
#    s03 `run` skips the units the ledger already has.
# 3. Validation (CPU): ops/s1/validate_pass.py -> $V41_WORK/s1/s03_<tag>/validation.json, and a status line.
set -uo pipefail
tag=$1
cd ~/deepseek-v4.1-flash-reap-thor
PY=.venv/bin/python
W=${V41_WORK:-$HOME/models/v41-work}
D=$W/s1/s03_$tag
cpu() { systemd-run --user --scope -p MemoryMax=6G nice -n 19 env V41_S1=$tag "$@"; }
echo "[s1] $tag start $(date -Is)"
avail=$(df --output=avail -B1G / | tail -1)
echo "[s1] NVMe avail ${avail} GiB"
cpu $PY ops/s03_saliency.py unit hash --taps none --kernels torch || { echo "[s1] hash failed"; exit 1; }
for L in 1 14; do
    cpu $PY ops/s03_saliency.py unit engram --layer $L --taps none --kernels torch || { echo "[s1] engram L$L failed"; exit 1; }
    echo "[s1] engram L$L done $(date -Is)"
done
cpu $PY -c "
import json,sys; d=json.load(open('$D/s03_ledger.json'))
need=['hash','engram/L1/vals','engram/L1/scales','engram/L14/vals','engram/L14/scales']
miss=[k for k in need if not d.get(k,{}).get('done')]
sys.exit('ledger missing '+str(miss) if miss else 0)" || exit 1
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh s1-$tag env V41_S1=$tag $PY ops/s03_saliency.py run --taps none --min-avail-gib 100
rc=$?
echo "[s1] s03 run rc=$rc $(date -Is)"
[ $rc -eq 0 ] || exit $rc
cpu $PY -I ops/s1/validate_pass.py $tag > $D/validation.out 2>&1
vrc=$?
echo "[s1] validation rc=$vrc (see $D/validation.json)"
tail -5 $D/validation.out
echo "$(date -Is) $tag s03_rc=$rc validation_rc=$vrc" >> $W/s1/STATUS
exit $vrc
