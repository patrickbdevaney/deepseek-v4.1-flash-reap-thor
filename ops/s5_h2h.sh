#!/usr/bin/env bash
# S5 H2H (registered SPRINT_LOG 2026-11-26 19:2x, before data): production U312 (full NVFP4 overlay) vs production A192
# (full overlay) on the engine, panels full_a, full_b, old_confirm (16 rows); dsml50k reuses the G3 engine rows
# (build, a192: same binary, same overlay). One gpuq job per (panel, arm). Report: ops/s5/s5_h2h.py.
set -uo pipefail
export GPUQ_MIN_GIB=108 V41_BIN=/home/patrickd/v41-s5/cuda/build/v41_decode V41_SRC=/home/patrickd/models/v41-work/fa/src_mirror
cd /home/patrickd/deepseek-v4.1-flash-reap-thor
for p in full_a full_b old_confirm; do
  for a in "U312 /home/patrickd/models/v41-work/thor/KU312 /home/patrickd/models/v41-work/thor/KU312/keepset.json" "A192 /home/patrickd/models/v41-work/thor/A192 /home/patrickd/models/v41-work/s04/keepset.json"; do
    set -- $a
    V41_G3_PANEL=$p V41_G3_OUT=/home/patrickd/models/v41-work/s5/h2h/$p ops/zenith/gpuq.sh h2h-$p-$1 /home/patrickd/deepseek-v4.1-flash-reap-thor/.venv/bin/python -I /home/patrickd/v41-s5/ops/s5/s5_g3.py kl $1 $2 $3 >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s5_h2h.log 2>&1       || { echo "[h2h] STOP $p $1 failed" >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s5_h2h.log; exit 1; }
  done
done
mkdir -p /home/patrickd/models/v41-work/s5/h2h/dsml50k; ln -sfn /home/patrickd/models/v41-work/s5/g3/build /home/patrickd/models/v41-work/s5/h2h/dsml50k/U312; ln -sfn /home/patrickd/models/v41-work/s5/g3/a192 /home/patrickd/models/v41-work/s5/h2h/dsml50k/A192
echo "[h2h] scoring done $(date -Is)" >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s5_h2h.log
