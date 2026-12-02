#!/usr/bin/env bash
# S7 gate (registered SPRINT_LOG 2026-11-26 23:4x; config picked 00:2x = attention FP8 in all layers, shared experts NVFP4).
set -uo pipefail
export GPUQ_MIN_GIB=108 V41_BIN=/home/patrickd/v41-s5/cuda/build/v41_decode V41_SRC=/home/patrickd/models/v41-work/fa/src_mirror V41_OVERLAY_SKIP=attn.
B=/home/patrickd/models/v41-work/thor/KU312; K=$B/keepset.json; I8=ops/logs/s0/ids/ids_8192.txt; I200=ops/logs/s0/ids/ids_200000.txt
log() { echo "[s7g] $(date -Is) $*" >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s7_gate.log; }
cd /home/patrickd/deepseek-v4.1-flash-reap-thor
for a in "c8k_ar $I8 V41_SFX=0 -" "c8k_spec $I8 - --spec 3" "c200k_ar $I200 V41_SFX=0 -" "c200k_spec $I200 - --spec 3"; do
  set -- $a; t=$1; ids=$2; envs=$3; shift 3; extra="$*"; [ "$envs" = - ] && envs=""; [ "$extra" = - ] && extra=""
  log "speed $t"; ops/zenith/gpuq.sh s7-$t ops/fa/fa_arm.sh KU312S7_$t $B $K 524288 $ids 256 3 "$envs V41_OVERLAY_SKIP=attn." "$extra" >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s7_gate.log 2>&1 || { log "STOP speed $t"; exit 1; }
done
for p in dsml50k full_a full_b old_confirm; do
  log "kl $p"; V41_G3_PANEL=$p V41_G3_OUT=/home/patrickd/models/v41-work/s5/h2h/$p ops/zenith/gpuq.sh s7-kl-$p /home/patrickd/deepseek-v4.1-flash-reap-thor/.venv/bin/python -I /home/patrickd/v41-s5/ops/s5/s5_g3.py kl U312_S7 $B $K >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s7_gate.log 2>&1 || { log "STOP kl $p"; exit 1; }
done
/home/patrickd/deepseek-v4.1-flash-reap-thor/.venv/bin/python -I - >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s7_gate.log 2>&1 <<'PY'
import json, hashlib, re
b = lambda t: json.load(open(f"ops/logs/fa/bench/KU312S7_{t}.json"))
m = lambda d: hashlib.md5(json.dumps(d["ids"]).encode()).hexdigest()
mem = float(re.findall(r"min MemAvailable ([0-9.]+) GiB", open("ops/logs/fa/bench/KU312S7_c200k_spec.log").read())[-1])
g = {"ar8k_ge_24": b("c8k_ar")["decode_tok_s"] >= 24, "ar200k_ge_15": b("c200k_ar")["decode_tok_s"] >= 15,
     "spec_eq_ar_8k": m(b("c8k_spec")) == m(b("c8k_ar")), "spec_eq_ar_200k": m(b("c200k_spec")) == m(b("c200k_ar")),
     "deterministic": all(b(t)["deterministic"] for t in ("c8k_ar", "c8k_spec", "c200k_ar", "c200k_spec")), "mem200k_spec_ge_2": mem >= 2.0}
print("[s7g] speed", json.dumps({**g, "tok_s": {t: round(b(t)["decode_tok_s"], 2) for t in ("c8k_ar", "c8k_spec", "c200k_ar", "c200k_spec")}, "min_mem_200k_spec": mem}))
print("[s7g] SPEED", "PASS" if all(g.values()) else "FAIL")
PY
cd /home/patrickd/v41-s5 && H2H_ARMS=U312_S7,U312 H2H_TAG=s7 systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 /home/patrickd/deepseek-v4.1-flash-reap-thor/.venv/bin/python -I ops/s5/s5_h2h.py >> /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/s7_gate.log 2>&1
log "done"
