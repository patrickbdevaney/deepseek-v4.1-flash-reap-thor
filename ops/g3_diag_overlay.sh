#!/usr/bin/env bash
# G3 diagnosis 1: does the NVFP4 dense overlay account for engine(U312) - fq(U312) = +0.099? Rows 2 and 7 (short), both arms, overlay off.
set -uo pipefail
export GPUQ_MIN_GIB=108 V41_BIN=/home/patrickd/v41-s5/cuda/build/v41_decode V41_G3_NO_OVERLAY=1 V41_G3_ROWS=2,7 V41_SRC=/home/patrickd/models/v41-work/fa/src_mirror
cd /home/patrickd/deepseek-v4.1-flash-reap-thor
for a in "build_noov /home/patrickd/models/v41-work/thor/KU312 /home/patrickd/models/v41-work/thor/KU312/keepset.json" "a192_noov /home/patrickd/models/v41-work/thor/A192 /home/patrickd/models/v41-work/s04/keepset.json"; do
  set -- $a
  ops/zenith/gpuq.sh g3d-$1 /home/patrickd/deepseek-v4.1-flash-reap-thor/.venv/bin/python -I /home/patrickd/v41-s5/ops/s5/s5_g3.py kl $1 $2 $3 >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s5_g3_diag.log 2>&1 || { echo "[diag] $1 failed" >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s5_g3_diag.log; exit 1; }
done
echo "[diag] done $(date -Is)" >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s5_g3_diag.log
