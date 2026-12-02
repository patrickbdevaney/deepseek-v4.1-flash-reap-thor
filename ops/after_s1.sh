#!/usr/bin/env bash
# After S1 full_c..e (chain DONE in s1/STATUS): regenerate the U256/U288/U312 allocations from the full a..e bank (CPU),
# require the a..e bank, the SG6 selftest and every
# registered solver gate (SG1-SG6; SG6 rerun flag lives in sweep.json, not the alloc files), run s2lite prep (CPU, config frozen), then start
# run_s2lite.sh (one gpuq job per layer). Stops and says so on any failure; a chain STOP in STATUS ends this script.
set -uo pipefail
R=$HOME/deepseek-v4.1-flash-reap-thor; W=$HOME/models/v41-work; V=$HOME/v41-s5
OUT=$V/work-s5/sweep_abcde
log() { echo "[after_s1] $(date -Is) $*"; }
log "waiting for the S1 chain"
n0=$(wc -l < $W/s1/STATUS)
until tail -n +$((n0 + 1)) $W/s1/STATUS | grep -q 'chain DONE'; do
  tail -n +$((n0 + 1)) $W/s1/STATUS | grep -q 'chain STOP' && { log "STOP: S1 chain stopped"; exit 1; }
  pgrep -f '[c]hain_full\.sh' >/dev/null || tail -n +$((n0 + 1)) $W/s1/STATUS | grep -q 'chain DONE' || { log "STOP: chain process gone without DONE"; exit 1; }
  sleep 120
done
log "S1 done; solver sweep"
cd $V
PY=$R/.venv/bin/python
want="full_a full_b full_c full_d full_e"
got=$($PY -I -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["passes"]))' $W/s1/bank/merged.json) || { log "STOP: merged.json unreadable"; exit 1; }
[ "$got" = "$want" ] || { log "STOP: bank holds [$got], want [$want]"; exit 1; }
nice -n 19 $PY -m ops.s5.solver selftest > $OUT.selftest.log 2>&1 || { log "STOP: SG6 selftest failed ($OUT.selftest.log)"; exit 1; }
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY -m ops.s5.solver sweep --out-dir $OUT > $OUT.log 2>&1 || { log "STOP: sweep failed ($OUT.log)"; exit 1; }
bad=$($PY -I - $OUT <<'P'
import json,sys
tab=json.load(open(f"{sys.argv[1]}/sweep.json"))["tab"]; bad=[]
need={"SG1_bytes","SG2_guards","SG3_caps","SG5_gap","SG6_rerun_same"}
for k in ("256","288","312"):
    g=tab.get(k,{}); a=json.load(open(f"{sys.argv[1]}/alloc_U{k}.json"))["gates"]
    bad+=[f"U{k}:{n}" for n in sorted(need) if g.get(n) is not True]
    bad+=[f"U{k}:{n}" for d in (g,a) for n,v in d.items() if n.startswith("SG") and n not in need and v is not True]
if not any("SG4_dominance" in tab.get(k,{}) for k in tab): bad.append("SG4_dominance:absent")
print(" ".join(bad))
P
) || { log "STOP: gates unreadable"; exit 1; }
[ -z "$bad" ] || { log "STOP: solver gates failed: $bad"; exit 1; }
log "sweep PASS: $(grep 'lowest obj' $OUT.log)"
log "prep"
systemd-run --user --scope -q -p MemoryMax=6G env V41_SRC=$W/fa/src_mirror nice -n 19 $PY -I ops/s5/s2lite.py prep --arm U256=$OUT/alloc_U256.json --arm U288=$OUT/alloc_U288.json --arm U312=$OUT/alloc_U312.json > $OUT.prep.log 2>&1 || { log "STOP: prep failed ($OUT.prep.log)"; exit 1; }
grep -q 'OK above the 60 GiB floor' $OUT.prep.log || { log "STOP: not enough disk ($(tail -2 $OUT.prep.log))"; exit 1; }
log "s2lite start"
ops/s5/run_s2lite.sh > $R/ops/logs/s2lite.log 2>&1; log "s2lite rc=$?"
