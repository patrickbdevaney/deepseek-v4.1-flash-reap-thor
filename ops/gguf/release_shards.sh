#!/usr/bin/env bash
# U312 GGUF release packaging + PRIVATE upload (GPU-chain item after gate0; owns the Seagate, reads only; no GPU).
# Registered SPRINT_LOG 2026-12-09 tick 211. Log ops/logs/gguf_release.log; result $W/gguf/release_shards/release.json.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; LOG=$R/ops/logs/gguf_release.log
cd $R
echo "[gguf-release] $(date -Is) start; NVMe free $(df -BG --output=avail /home | tail -1)" >> $LOG
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $R/.venv/bin/python -I ops/gguf/release_shards.py >> $LOG 2>&1
rc=$?
echo "[gguf-release] $(date -Is) done rc=$rc" >> $LOG
exit 0   # never stop the chain; the supervisor reads rc from the log
