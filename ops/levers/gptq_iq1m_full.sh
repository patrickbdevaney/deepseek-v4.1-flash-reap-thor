#!/usr/bin/env bash
# GPTQ-IQ1M full run (only after the pilot verdict PASS): sequential GPTQ-IQ1M of every layer's IQ1_M pool (per layer the
# pilot's dump + quant + replay units, stream = the re-rounded layers), build $W/gptq_iq1m/full/KU312g1m, then the
# REGISTERED standard screen vs U312g on the 12 gguf_validate rows (ops/levers/screen.sh -> $W/screens/G1M).
# Disk: gptq_iq1m.py exits 5 before a layer would breach the 60 GiB floor; finished layer files are then stashed on the
# Seagate under the gpuq lane lock and the run resumes. Launch: bash <this file> (a GPU-chain line; calls gpuq itself).
set -uo pipefail
source "$(dirname "$0")/gptq_iq1m_common.sh"
cd $R
$PY -c "import json,sys; sys.exit(0 if json.load(open('$D/pilot_verdict.json'))['verdict']=='PASS' else 1)" \
  || { log "STOP: pilot verdict is not PASS (registered: full write only after a PASS)"; exit 1; }
need_selftest; need_bin
B=$W/gptq_iq1m/full/KU312g1m
n_done() { ls $W/gptq_iq1m/full/L*/layer.json 2>/dev/null | wc -l; }
prev=-1
for seg in 1 2 3 4 5 6; do
  gq gptq1m-full $PY ops/levers/gptq_iq1m.py full >> $LOG 2>&1; rc=$?
  [ $rc -eq 0 ] && break
  [ $rc -eq 5 ] || { log "STOP: full failed rc=$rc (resumable: rerun)"; exit 1; }
  [ "$(n_done)" -gt "$prev" ] || { log "STOP: disk: no progress since the last stash (free NVMe space, rerun)"; exit 1; }
  prev=$(n_done)
  log "full: stashing finished layers ($prev) on the Seagate, lane held"
  flock $R/ops/logs/gpuq/lane.lock $PY ops/levers/gptq_iq1m_stash.py stash >> $LOG 2>&1 || { log "STOP: stash failed"; exit 1; }
done
[ "$(n_done)" -eq 40 ] || { log "STOP: $(n_done)/40 layers"; exit 1; }
[ -d $W/gptq_iq1m/full/replay ] && rm -rf $W/gptq_iq1m/full/replay     # this run's own stream, dead once every layer is written
flock $R/ops/logs/gpuq/lane.lock $PY ops/levers/gptq_iq1m_stash.py unstash 64 >> $LOG 2>&1 || { log "STOP: unstash failed"; exit 1; }
systemd-run --user --scope -q -p MemoryMax=6G env CUDA_VISIBLE_DEVICES= V41_SRC=$W/fa/src_mirror nice -n 19 $PY $V/ops/s5/s5_build.py check \
  --build $B --keepset $KU/keepset.json --sample 2 >> $LOG 2>&1 || { log "STOP: loader check failed"; exit 1; }
# the standard screen harness (ops/levers/screen.sh: 12 rows, paired kl32, seed 1207, upper CI < 0, top-1 >= -0.005)
SCREEN_REG="B3 GPTQ-IQ1M full-run SCREEN" bash ops/levers/screen.sh G1M $B $KU/keepset.json || { log "STOP: screen failed"; exit 1; }
log "full screen done (verdict in \$W/screens/G1M, ops/logs/screen_G1M.log)"
