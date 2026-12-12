#!/usr/bin/env bash
# engine_batch §7.8a M=4 forward timing microbench (B-1 pre-check). Queued in $W/gpu_chain/queue.txt, run by v41-gpu-chain.
# Rule registered in SPRINT_LOG (tick 182, 2026-12-07) before data. Design: ~/v41-s5-batch docs/engine/ENGINE_BATCH_DESIGN.md §7.8a.
#   build   v41_decode in ~/v41-s5-m4/cuda (branch engine-batch-m4, registered commit checked below), inside the gpuq lane
#   arms    one process per arm, KU312 + GPTQ overlay, seqmax 524288, 8k bench prompt, --no-graph, V41_SFX=0,
#           --fwd-bench M (reject-all-verify-shaped eager forwards, 20 warm + 200 timed):
#             m1a (M=1), m4s0 (M=4, natural routing), m4sp (M=4, V41_ROUTE_SPREAD=-4 = n_slots/4), m1b (M=1, control repeat)
#   verdict see SPRINT_LOG registration; -> $W/engine_batch/m4_bench.json
# Log: ops/logs/m4_bench.log.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
exec >>ops/logs/m4_bench.log 2>&1
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
W=$HOME/models/v41-work; OUT=$W/engine_batch; mkdir -p $OUT
REG=e777c14                                # registered commit (SPRINT_LOG tick 182)
SRC=$HOME/v41-s5-m4; NEW=$SRC/cuda/build/v41_decode
CK=$W/thor/KU312; KS=$CK/keepset.json; OV=$W/thor/overlay_nvfp4_gptq; I8=ops/logs/s0/ids/ids_8192.txt
PY=.venv/bin/python
say() { echo "[m4-bench] $(date -Is) $*"; }

[ "$(git -C $SRC rev-parse --abbrev-ref HEAD)" = engine-batch-m4 ] || { say "STOP: $SRC not on engine-batch-m4"; exit 1; }
NC=$(git -C $SRC rev-parse --short=7 HEAD); say "commit $NC (registered $REG)"
git -C $SRC diff --quiet $REG HEAD -- cuda || { say "STOP: cuda/ at $NC differs from registered $REG"; exit 1; }
[ -z "$(git -C $SRC status --porcelain --untracked-files=no)" ] || { say "STOP: worktree dirty"; exit 1; }
for f in $CK/thor.json $KS $OV $I8 ops/fa/fa_arm.sh ops/zenith/gpuq.sh; do [ -e $f ] || { say "STOP: missing $f"; exit 1; }; done

ops/zenith/gpuq.sh m4-build bash -c "cd $SRC/cuda && mkdir -p build/obj && bash scripts/build_v41.sh v41_decode" \
  || { say "STOP: build failed"; exit 1; }
say "build done: md5 $(md5sum $NEW | cut -c1-12)"

run() { # tag M envs
  [ -f ops/logs/fa/bench/$1.json ] && { say "$1 exists, skip"; return 0; }
  V41_BIN=$NEW FA_TIMEOUT=1h ops/zenith/gpuq.sh $1 ops/fa/fa_arm.sh $1 $CK $KS 524288 $I8 1 1 \
    "DSV4_NVFP4_OVERLAY=$OV V41_SFX=0 $3" "--no-graph --fwd-bench $2 --fwd-rounds 200 --fwd-warm 20"
  say "$1 rc=$?"
}
run m4_m1a  1 ""
run m4_m4s0 4 ""
run m4_m4sp 4 "V41_ROUTE_SPREAD=-4"
run m4_m1b  1 ""

$PY -I - <<'PYEOF'
import json, os
B = "ops/logs/fa/bench"; out = os.path.expanduser("~/models/v41-work/engine_batch/m4_bench.json")
def j(t):
    try: return json.load(open(f"{B}/{t}.json"))
    except Exception: return None
a = {t: j(t) for t in ("m4_m1a", "m4_m4s0", "m4_m4sp", "m4_m1b")}
res = {"arms": {t: (None if v is None else {k: v[k] for k in ("M", "spread", "rounds", "median_ms", "mean_ms")}) for t, v in a.items()},
       "threshold": 4 / 1.4}
if any(v is None or v.get("rounds", 0) < 200 for v in a.values()):
    res["verdict"] = "INVALID"; res["why"] = "missing arm or < 200 timed rounds"
else:
    m1a, m1b = a["m4_m1a"]["median_ms"], a["m4_m1b"]["median_ms"]
    res["M1_ms"] = (m1a + m1b) / 2; res["control_drift"] = abs(m1b / m1a - 1)
    res["M4_s0_ms"] = a["m4_m4s0"]["median_ms"]; res["M4_spread_ms"] = a["m4_m4sp"]["median_ms"]
    res["ratio"] = res["M4_spread_ms"] / res["M1_ms"]; res["ratio_s0"] = res["M4_s0_ms"] / res["M1_ms"]
    res["implied_aggregate_x"] = 4 / res["ratio"]
    if res["control_drift"] > 0.03: res["verdict"] = "INVALID"; res["why"] = "M=1 control drift > 3%"
    else: res["verdict"] = "PASS" if res["ratio"] <= res["threshold"] else "FAIL"
json.dump(res, open(out, "w"), indent=1)
print("[m4-bench] verdict", res["verdict"], json.dumps(res))
PYEOF
say "done"
