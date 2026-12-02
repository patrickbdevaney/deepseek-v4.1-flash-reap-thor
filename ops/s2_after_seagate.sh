#!/usr/bin/env bash
# Relaunch S2-lite only when the Seagate is quiet: no incoming rsync writing to it and < 1 GiB dirty page cache,
# both true for 10 min in a row. (2026-11-25: an external rsync to the Seagate from 18:28 left 19 GiB dirty; gpuq's
# sync blocked, and the s2-L0 CUDA fault at 18:42 overlapped it while S2-lite read master shards/FA206 from that drive.)
set -uo pipefail
R=$HOME/deepseek-v4.1-flash-reap-thor
log() { echo "[seagate-wait] $(date -Is) $*"; }
quiet() { [ -e "/media/patrickd/Seagate Portable Drive/v41_staging/backbone/model-00003-of-00048.safetensors" ] && [ -e "$(readlink -f $HOME/models/v41-work/thor/FA206/layer-00.safetensors)" ] && ! pgrep -f '^rsync --server .*/media/patrickd/Seagate' >/dev/null && [ "$(awk '/^Dirty:/{print $2}' /proc/meminfo)" -lt 1048576 ]; }
log "waiting for the Seagate to be mounted and quiet (no rsync --server to it, Dirty < 1 GiB, 10 min)"
ok=0
while [ $ok -lt 30 ]; do
  if quiet; then ok=$((ok + 1)); else ok=0; fi
  sleep 20
done
log "quiet; relaunching run_s2lite.sh"
cd $HOME/v41-s5 && exec $HOME/v41-s5/ops/s5/run_s2lite.sh
