#!/usr/bin/env bash
# S6b gate (docs/S6_PLAN.md, registered 2026-11-27 before data): waits for v41-s6b-fit, then kl on the 23 H2H text rows
# with the it3 sidecar, 8k speed (AR + spec), then H2H S6B vs U312.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/s6.log
export GPUQ_MIN_GIB=108 V41_BIN=/home/patrickd/v41-s5/cuda/build/v41_decode V41_SRC=$W/fa/src_mirror V41_S6_SIDECAR=$W/s6/it3
B=$W/thor/KU312; K=$B/keepset.json; I8=ops/logs/s0/ids/ids_8192.txt
log() { echo "[s6g] $(date -Is) $*" >> $LOG; }
cd $R
while systemctl --user is-active -q v41-s6b-fit; do sleep 30; done
grep -q "fit done" $LOG && [ -s $W/s6/it3/s6.json ] || { log "STOP: fit did not finish"; exit 1; }
for p in dsml50k full_a full_b old_confirm; do
  log "kl $p"; V41_G3_PANEL=$p V41_G3_OUT=$W/s5/h2h/$p ops/zenith/gpuq.sh s6-kl-$p $R/.venv/bin/python -I /home/patrickd/v41-s5/ops/s5/s5_g3.py kl S6B $B $K >> $LOG 2>&1 || { log "STOP kl $p"; exit 1; }
done
for a in "c8k_ar V41_SFX=0 -" "c8k_spec - --spec 3"; do
  set -- $a; t=$1; envs=$2; shift 2; extra="$*"; [ "$envs" = - ] && envs=""; [ "$extra" = - ] && extra=""
  log "speed $t"; ops/zenith/gpuq.sh s6-$t ops/fa/fa_arm.sh KU312S6B_$t $B $K 524288 $I8 256 3 "$envs V41_S6_SIDECAR=$W/s6/it3" "$extra" >> $LOG 2>&1 || { log "STOP speed $t"; exit 1; }
done
$R/.venv/bin/python -I - >> $LOG 2>&1 <<'PY'
import json, hashlib
b = lambda t: json.load(open(f"ops/logs/fa/bench/KU312S6B_{t}.json"))
m = lambda d: hashlib.md5(json.dumps(d["ids"]).encode()).hexdigest()
g = {"ar8k_ge_24": b("c8k_ar")["decode_tok_s"] >= 24, "spec_eq_ar_8k": m(b("c8k_spec")) == m(b("c8k_ar")),
     "deterministic": all(b(t)["deterministic"] for t in ("c8k_ar", "c8k_spec"))}
print("[s6g] speed", json.dumps({**g, "tok_s": {t: round(b(t)["decode_tok_s"], 2) for t in ("c8k_ar", "c8k_spec")}}))
print("[s6g] SPEED", "PASS" if all(g.values()) else "FAIL")
PY
cd /home/patrickd/v41-s5 && H2H_ARMS=S6B,U312 H2H_TAG=s6b systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $R/.venv/bin/python -I ops/s5/s5_h2h.py >> $LOG 2>&1
log "done"
