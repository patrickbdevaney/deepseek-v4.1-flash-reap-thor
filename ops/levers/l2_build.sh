#!/bin/bash
# Lever 2 arm 2a build (patch): plan_2a.json (registered greedy rule over l2_rank.py) written with
# `s5_build.py write --reuse-from KU312` (unchanged-level expert parts copied byte for byte; changed experts
# re-quantized with the U312 build's own settings: --emit d2 --iq2 cuda). Output on the Seagate (NVMe has no room
# for a second ~91 GiB build) via the symlink $W/lever2/KU312_2a; KU312 untouched. Then the CPU loader check and the
# byte assertion (expert bytes <= U312's 97,564,262,400). Launch detached:
#   systemd-run --user --unit=v41-l2-build --working-directory=$PWD bash -c "exec ops/levers/l2_build.sh < /dev/null"
set -u
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; V=/home/patrickd/v41-s5
LOG=$R/ops/logs/l2_build.log; PY=$R/.venv/bin/python; OUT=$W/lever2/KU312_2a
export GPUQ_MIN_GIB=108
log() { echo "[l2-build] $(date -Is) $*" >> $LOG; }
cd $V
log "start plan $(sha256sum $W/lever2/plan_2a.json | cut -c1-16) out $OUT"
$R/ops/zenith/gpuq.sh l2-build systemd-run --user --scope -p MemoryMax=40G env V41_SRC=$W/fa/src_mirror $PY $V/ops/s5/s5_build.py write \
  --plan $W/lever2/plan_2a.json --out $OUT --emit d2 --iq2 cuda --workers 12 --reuse-from $W/thor/KU312 >> $LOG 2>&1 \
  || { log "STOP: write failed"; exit 1; }
log "write done; check"
systemd-run --user --scope -q -p MemoryMax=6G env V41_SRC=$W/fa/src_mirror nice -n 19 $PY -I ops/s5/s5_build.py check \
  --build $OUT --keepset $OUT/keepset.json --sample 2 >> $LOG 2>&1 || { log "STOP: check failed"; exit 1; }
$PY -I - $OUT $W/thor/KU312 >> $LOG 2>&1 <<'PYEOF' || { log "STOP: byte/table assertion failed"; exit 1; }
import json, sys
o, k = (json.load(open(p + "/thor.json")) for p in sys.argv[1:3])
print("expert_bytes 2a", o["expert_bytes"], "U312", k["expert_bytes"], "bpw", o["expert_bpw"])
assert o["expert_bytes"] <= 97564262400, "2a expert bytes exceed U312"
assert o["files"]["d2-tables.safetensors"]["sha256"] == k["files"]["d2-tables.safetensors"]["sha256"], "d2 tables differ"
assert o["keepset_sha256"] == k["keepset_sha256"], "keep set differs"
print("byte/table/keepset assertions OK; alloc", {L: v["levels"] for L, v in o["alloc"].items() if v["levels"] != k["alloc"][L]["levels"]})
PYEOF
log done
