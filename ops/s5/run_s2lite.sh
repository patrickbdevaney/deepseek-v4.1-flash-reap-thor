#!/usr/bin/env bash
# S2-lite driver (coordinator-started, setsid-detached, AFTER F-A L1): one gpuq job per step, resumable.
#   prep first:  .venv/bin/python ops/s5/s2lite.py prep --arm U256=... --arm U288=... --arm U312=...
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
PY=$HOME/deepseek-v4.1-flash-reap-thor/.venv/bin/python
GPUQ=$HOME/deepseek-v4.1-flash-reap-thor/ops/zenith/gpuq.sh
S2=${S2_ROOT:-$HOME/models/v41-work/s2lite}
export GPUQ_MIN_GIB=108
job() { local t=$1; shift; $GPUQ "$t" systemd-run --user --scope -p MemoryMax=40G env V41_SRC=$HOME/models/v41-work/fa/src_mirror $PY "$PWD/ops/s5/s2lite.py" "$@" || { echo "[s2lite] $t failed"; exit 1; }; }
job s2-embed embed
for L in $(seq 0 39); do
    [ -f "$S2/HOLD" ] && { echo "[s2lite] HOLD before layer $L"; exit 0; }
    job s2-L$L layer $L
done
job s2-head head
$PY ops/s5/s2lite.py report
