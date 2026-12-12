#!/usr/bin/env bash
# engine_batch step-4 check (queued in $W/gpu_chain/queue.txt, run by v41-gpu-chain). Rule registered in SPRINT_LOG
# (tick 203, 2026-12-08) before data. Registered commit 35c0dae (branch engine-batch-s4, ~/v41-s5-batch).
#   build   v41_decode + v41_server in ~/v41-s5-batch/cuda, inside the gpuq lane, alone
#   P1 n=1 no-op: 8k bench prompt, KU312 + GPTQ overlay, seqmax 524288, n 256: NEW ar (V41_SFX=0), spec (--spec 3),
#           samp (--temp 1.0 --top-p 0.95 --seed 1, V41_SFX=0) vs the tick-180 REF arms bs3_ref_{ar,spec,samp}
#           (reused only if the REF binary md5 is still ef6c59cd975d; else REF re-run as bs4_ref_*).
#   P2 B-2 offline: v41_decode --batch-check ops/engine/batch_s4_prompts.txt (4 heldout chat prompts: chat00,
#           code06, math12, agentic18), seqmax 65536, n 256, V41_SFX=0, default heads (V41_HEAD2 / _SAMPLE on):
#           bc_greedy; bc_samp (--temp 1.0 --top-p 0.95 --seed 1, CPU sampler); bc_gumbel (--temp 0.7 --seed 2,
#           top_p 1 = GPU Gumbel path). Each: serial generate() per prompt vs one batched run, 4 slots.
#   verdict PASS iff P1 ids + prompt_ids identical in ar/spec/samp AND every P2 arm VERDICT PASS (all 4 rows'
#           ids equal). -> $W/engine_batch/s4check.json. FAIL = report first_diff per row; no gate weakening.
# Log: ops/logs/batch_s4check.log (unit stdout).
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
exec >>ops/logs/batch_s4check.log 2>&1
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
W=$HOME/models/v41-work; OUT=$W/engine_batch; mkdir -p $OUT
NEWD=$HOME/v41-s5-batch/cuda; REF=$HOME/v41-s5/cuda/build/v41_decode; NEW=$NEWD/build/v41_decode
CK=$W/thor/KU312; KS=$CK/keepset.json; OV=$W/thor/overlay_nvfp4_gptq; I8=ops/logs/s0/ids/ids_8192.txt
BP=ops/engine/batch_s4_prompts.txt; PY=.venv/bin/python
say() { echo "[batch-s4] $(date -Is) $*"; }

[ "$(git -C $HOME/v41-s5-batch rev-parse --abbrev-ref HEAD)" = engine-batch-s4 ] || { say "STOP: worktree not on engine-batch-s4"; exit 1; }
NC=$(git -C $HOME/v41-s5-batch rev-parse --short=7 HEAD); say "new commit $NC"
git -C $HOME/v41-s5-batch diff --quiet 35c0dae HEAD -- cuda || { say "STOP: cuda/ at $NC differs from registered 35c0dae"; exit 1; }
[ -z "$(git -C $HOME/v41-s5-batch status --porcelain --untracked-files=no)" ] || { say "STOP: worktree dirty"; exit 1; }
for f in $REF $CK/thor.json $KS $OV $I8 $BP ops/fa/fa_arm.sh ops/zenith/gpuq.sh; do [ -e $f ] || { say "STOP: missing $f"; exit 1; }; done

ops/zenith/gpuq.sh bs4-build bash -c "cd $NEWD && mkdir -p build/obj && bash scripts/build_v41.sh v41_decode && bash scripts/build_v41.sh v41_server" \
  || { say "STOP: build failed"; exit 1; }
RM=$(md5sum $REF | cut -c1-12)
say "build done: new md5 $(md5sum $NEW | cut -c1-12), ref md5 $RM"

run() { # tag bin envs extra [seqmax] [ids]
  [ -f ops/logs/fa/bench/$1.json ] && { say "$1 exists, skip"; return 0; }
  V41_BIN=$2 FA_TIMEOUT=2h ops/zenith/gpuq.sh $1 ops/fa/fa_arm.sh $1 $CK $KS ${5:-524288} ${6:-$I8} 256 1 "DSV4_NVFP4_OVERLAY=$OV $3" "$4"
  say "$1 rc=$?"
}
if [ "$RM" = ef6c59cd975d ]; then RA=bs3_ref_ar RS=bs3_ref_spec RP=bs3_ref_samp; say "REF unchanged: reusing bs3_ref_* arms"
else RA=bs4_ref_ar RS=bs4_ref_spec RP=bs4_ref_samp
  run bs4_ref_ar   $REF "V41_SFX=0" ""
  run bs4_ref_spec $REF "" "--spec 3"
  run bs4_ref_samp $REF "V41_SFX=0" "--temp 1.0 --top-p 0.95 --seed 1"
fi
run bs4_new_ar   $NEW "V41_SFX=0" ""
run bs4_new_spec $NEW "" "--spec 3"
run bs4_new_samp $NEW "V41_SFX=0" "--temp 1.0 --top-p 0.95 --seed 1"
run bs4_bc_greedy $NEW "V41_SFX=0" "--batch-check $BP" 65536
run bs4_bc_samp   $NEW "V41_SFX=0" "--batch-check $BP --temp 1.0 --top-p 0.95 --seed 1" 65536
run bs4_bc_gumbel $NEW "V41_SFX=0" "--batch-check $BP --temp 0.7 --seed 2" 65536

RA=$RA RS=$RS RP=$RP $PY -I - <<'PYEOF'
import json, os
B = "ops/logs/fa/bench"; out = os.path.expanduser("~/models/v41-work/engine_batch/s4check.json")
def j(t):
    try: return json.load(open(f"{B}/{t}.json"))
    except Exception: return None
res = {}
for arm, a, b in [("ar", os.environ["RA"], "bs4_new_ar"), ("spec", os.environ["RS"], "bs4_new_spec"),
                  ("samp", os.environ["RP"], "bs4_new_samp")]:
    x, y = j(a), j(b)
    if not x or not y: res[arm] = {"ok": False, "why": "missing json", "ref": a}; continue
    d = next((i for i, (p, q) in enumerate(zip(x["ids"], y["ids"])) if p != q), None)
    res[arm] = {"ok": x["ids"] == y["ids"] and x["prompt_ids"] == y["prompt_ids"], "first_diff": d, "ref": a,
                "n": [len(x["ids"]), len(y["ids"])], "tok_s": [x.get("decode_tok_s"), y.get("decode_tok_s")]}
for arm in ["bc_greedy", "bc_samp", "bc_gumbel"]:
    x = j("bs4_" + arm)
    if not x: res[arm] = {"ok": False, "why": "missing json"}; continue
    res[arm] = {"ok": x.get("verdict") == "PASS", "rows": [{k: r[k] for k in ("row", "equal", "first_diff", "prompt_tokens")}
                                                          | {"n": [len(r["serial"]), len(r["batched"])]} for r in x["rows"]]}
res["verdict"] = "PASS" if all(v["ok"] for v in res.values()) else "FAIL"
json.dump(res, open(out, "w"), indent=1)
print("[batch-s4] verdict", res["verdict"], json.dumps(res))
PYEOF
say "done"
