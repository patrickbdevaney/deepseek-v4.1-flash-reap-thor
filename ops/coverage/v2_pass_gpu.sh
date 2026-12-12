#!/usr/bin/env bash
# Coverage panel v2: the s03 teacher pass of ONE chunk, run ENTIRELY inside the GPU lane (incident 12-07 15:00: the
# s03 `unit engram` opened a CUDA context outside gpuq and killed lever 3 training). The steps are exactly
# ops/s1/run_pass.sh's (hash -> engram L1, L14 -> ledger check -> s03 run), minus its own gpuq call, because the caller
# (ops/coverage/v2_teacher.sh) wraps THIS script in `GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh`. Never run it directly.
#   ops/zenith/gpuq.sh s1-<tag> bash ops/coverage/v2_pass_gpu.sh <tag>
set -uo pipefail
tag=$1
cd ~/deepseek-v4.1-flash-reap-thor
PY=.venv/bin/python
W=${V41_WORK:-$HOME/models/v41-work}
D=$W/s1/s03_$tag
[ -n "${GPUQ_INSIDE:-}" ] || { echo "[cov2-pass] refusing: not inside gpuq (set by v2_teacher.sh)"; exit 9; }
scope() { systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env V41_S1=$tag "$@"; }
echo "[cov2-pass] $tag start $(date -Is)"
scope $PY ops/s03_saliency.py unit hash --taps none --kernels torch || { echo "[cov2-pass] hash failed"; exit 1; }
for L in 1 14; do
    scope $PY ops/s03_saliency.py unit engram --layer $L --taps none --kernels torch || { echo "[cov2-pass] engram L$L failed"; exit 1; }
    echo "[cov2-pass] engram L$L done $(date -Is)"
done
scope $PY -c "
import json,sys; d=json.load(open('$D/s03_ledger.json'))
need=['hash','engram/L1/vals','engram/L1/scales','engram/L14/vals','engram/L14/scales']
miss=[k for k in need if not d.get(k,{}).get('done')]
sys.exit('ledger missing '+str(miss) if miss else 0)" || exit 1
t0=$(date +%s)
env V41_S1=$tag $PY ops/s03_saliency.py run --taps none --min-avail-gib 100
rc=$?
echo "[cov2-pass] s03 run rc=$rc $(( $(date +%s) - t0 )) s $(date -Is)"
exit $rc
