#!/usr/bin/env bash
# engine_batch step-3 no-op check (queued in $W/gpu_chain/queue.txt, run by v41-gpu-chain). Rule registered in SPRINT_LOG (tick 180)
# before data: step 3 (host per-slot SeqState, commit 6dfda2d) must be a no-op at 1 slot.
#   build   v41_decode + v41_server in ~/v41-s5-batch/cuda (first compile, inside the gpuq lane, alone)
#   arms    8k bench prompt (ops/logs/s0/ids/ids_8192.txt), KU312 + GPTQ overlay, seqmax 524288, n 256, repeat 1:
#           ar (V41_SFX=0), spec (--spec 3), samp (--temp 1.0 --top-p 0.95 --seed 1, V41_SFX=0), each with the
#           REF binary (~/v41-s5/cuda/build/v41_decode, same decode source as db7558d) and the NEW binary;
#           plus nograph (NEW, --no-graph, AR) vs ref ar.
#   verdict PASS iff ids identical in ar/spec/samp/nograph AND prompt_ids identical AND |min MemAvailable new-ref|
#           <= 0.5 GiB in the ar arm. -> $W/engine_batch/s3check.json
# Log: ops/logs/batch_s3check.log (unit stdout).
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
exec >>ops/logs/batch_s3check.log 2>&1
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
W=$HOME/models/v41-work; OUT=$W/engine_batch; mkdir -p $OUT
NEWD=$HOME/v41-s5-batch/cuda; REF=$HOME/v41-s5/cuda/build/v41_decode; NEW=$NEWD/build/v41_decode
CK=$W/thor/KU312; KS=$CK/keepset.json; OV=$W/thor/overlay_nvfp4_gptq; I8=ops/logs/s0/ids/ids_8192.txt
PY=.venv/bin/python
say() { echo "[batch-s3] $(date -Is) $*"; }

[ "$(git -C $HOME/v41-s5-batch rev-parse --abbrev-ref HEAD)" = engine-batch ] || { say "STOP: worktree not on engine-batch"; exit 1; }
NC=$(git -C $HOME/v41-s5-batch rev-parse --short=7 HEAD); say "new commit $NC"
# registered commit 6dfda2d: HEAD may be a later commit only if cuda/ is byte-identical to 6dfda2d (tick 182: c12ee0a is docs-only)
git -C $HOME/v41-s5-batch diff --quiet 6dfda2d HEAD -- cuda || { say "STOP: cuda/ at $NC differs from registered 6dfda2d"; exit 1; }
[ -z "$(git -C $HOME/v41-s5-batch status --porcelain --untracked-files=no)" ] || { say "STOP: worktree dirty"; exit 1; }
for f in $REF $CK/thor.json $KS $OV $I8 ops/fa/fa_arm.sh ops/zenith/gpuq.sh; do [ -e $f ] || { say "STOP: missing $f"; exit 1; }; done

ops/zenith/gpuq.sh bs3-build bash -c "cd $NEWD && mkdir -p build/obj && bash scripts/build_v41.sh v41_decode && bash scripts/build_v41.sh v41_server" \
  || { say "STOP: build failed"; exit 1; }
say "build done: new md5 $(md5sum $NEW | cut -c1-12), ref md5 $(md5sum $REF | cut -c1-12)"

run() { # tag bin envs extra
  [ -f ops/logs/fa/bench/$1.json ] && { say "$1 exists, skip"; return 0; }
  V41_BIN=$2 FA_TIMEOUT=1h ops/zenith/gpuq.sh $1 ops/fa/fa_arm.sh $1 $CK $KS 524288 $I8 256 1 "DSV4_NVFP4_OVERLAY=$OV $3" "$4"
  say "$1 rc=$?"
}
run bs3_ref_ar   $REF "V41_SFX=0" ""
run bs3_new_ar   $NEW "V41_SFX=0" ""
run bs3_ref_spec $REF "" "--spec 3"
run bs3_new_spec $NEW "" "--spec 3"
run bs3_ref_samp $REF "V41_SFX=0" "--temp 1.0 --top-p 0.95 --seed 1"
run bs3_new_samp $NEW "V41_SFX=0" "--temp 1.0 --top-p 0.95 --seed 1"
run bs3_new_nograph $NEW "V41_SFX=0" "--no-graph"

$PY -I - <<'PYEOF'
import json, os
B = "ops/logs/fa/bench"; out = os.path.expanduser("~/models/v41-work/engine_batch/s3check.json")
def j(t):
    try: return json.load(open(f"{B}/{t}.json"))
    except Exception as e: return None
def minmem(t):
    try: return min(int(l.split()[1]) for l in open(f"{B}/{t}.mem")) / 1048576
    except Exception: return None
res = {}
for arm, a, b in [("ar","bs3_ref_ar","bs3_new_ar"), ("spec","bs3_ref_spec","bs3_new_spec"),
                  ("samp","bs3_ref_samp","bs3_new_samp"), ("nograph","bs3_ref_ar","bs3_new_nograph")]:
    x, y = j(a), j(b)
    if not x or not y: res[arm] = {"ok": False, "why": "missing json"}; continue
    d = next((i for i, (p, q) in enumerate(zip(x["ids"], y["ids"])) if p != q), None)
    res[arm] = {"ok": x["ids"] == y["ids"] and x["prompt_ids"] == y["prompt_ids"], "first_diff": d,
                "n": [len(x["ids"]), len(y["ids"])], "tok_s": [x.get("decode_tok_s"), y.get("decode_tok_s")]}
mr, mn = minmem("bs3_ref_ar"), minmem("bs3_new_ar")
res["mem"] = {"ref_min_gib": mr, "new_min_gib": mn, "ok": mr is not None and mn is not None and abs(mn - mr) <= 0.5}
res["verdict"] = "PASS" if all(v["ok"] for v in res.values()) else "FAIL"
json.dump(res, open(out, "w"), indent=1)
print("[batch-s3] verdict", res["verdict"], json.dumps(res))
PYEOF
say "done"
