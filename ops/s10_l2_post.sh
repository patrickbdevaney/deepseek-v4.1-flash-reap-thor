#!/usr/bin/env bash
# S10 L2 post-processing (supervisor tick 38, 2026-11-30): waits for v41-s10-l2 to finish cleanly, then with the
# server down rescores KernelBench for both arms (heavy verifier, one gpuq job), then writes the L2 stats + loop tables
# (CPU only, 6G scope). The L2 report itself (docs/S10_L2.md) is written by the supervisor from these outputs.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/s10_l2_post.log
log() { echo "[l2post] $(date -Is) $*" >> $LOG; }
cd $R
while systemctl --user is-active -q v41-s10-l2; do sleep 60; done
tail -3 ops/logs/s10_l2.log | grep -q '\[l2\].*done' || { log "STOP: v41-s10-l2 did not finish cleanly"; exit 1; }
if pgrep -x v41_server >/dev/null; then log "STOP: v41_server still running"; exit 1; fi
echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
export GPUQ_MIN_GIB=108
ops/zenith/gpuq.sh s10-l2-rescore bash -c "for A in U312 FA206; do .venv/bin/python ops/eval/run.py rescore $W/eval_results/\$A.l2/mlsys.kernelbench_l1.jsonl || exit 1; done" >> $LOG 2>&1 \
  || { log "STOP: rescore failed"; exit 1; }
for A in U312 FA206; do grep -q '"n_pending": 0' $W/eval_results/$A.l2/mlsys.kernelbench_l1.rescored.jsonl \
  || { log "STOP: $A kernelbench still has pending rows after rescore"; exit 1; }; done
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 .venv/bin/python ops/eval/l2_stats.py --out docs/S10_L2_STATS.md >> $LOG 2>&1 \
  || { log "STOP: l2_stats failed"; exit 1; }
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 .venv/bin/python ops/eval/l2_loops.py --out docs/S10_L2_LOOPS.md >> $LOG 2>&1 \
  || { log "STOP: l2_loops failed"; exit 1; }
log "done"
