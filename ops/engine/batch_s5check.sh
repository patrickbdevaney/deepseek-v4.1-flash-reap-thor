#!/usr/bin/env bash
# engine_batch step-5 check (queued in $W/gpu_chain/queue.txt, run by v41-gpu-chain). Rule registered in SPRINT_LOG
# (tick 209, 2026-12-09) before data. Registered commit ddf09c3 (branch engine-batch-s5, ~/v41-s5-batch).
#   build   v41_decode + v41_server in ~/v41-s5-batch/cuda, inside the gpuq lane, alone
#   P1 n=1 no-op: as s4 (NEW ar/spec/samp vs REF bs3_ref_* iff REF md5 ef6c59cd975d, else bs5_ref_*): ids + prompt_ids.
#   P2 graphs: --batch-check ops/engine/batch_s4_prompts.txt, seqmax 65536, n 256, V41_SFX=0, graphs ON (default):
#           bs5_bc_greedy / bs5_bc_samp (T1.0 top_p 0.95 seed 1) / bs5_bc_gumbel (T0.7 seed 2): VERDICT PASS (batched
#           == serial on all 4 rows) AND batch_graph_replays > 0 (graphs really used; 0 replays = VOID, not PASS).
#   P3 graph == eager: bs5_bc_greedy_ng / bs5_bc_samp_ng (same args + --no-graph): batched ids identical to the
#           graph arm's batched ids on all 4 rows.
#   verdict PASS iff P1, P2 and P3 all hold. -> $W/engine_batch/s5check.json. Reported, not gated: batch_tok_s graph
#           vs eager. FAIL = first_diff per row reported; no gate weakening.
# Log: ops/logs/batch_s5check.log (unit stdout).
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
exec >>ops/logs/batch_s5check.log 2>&1
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
W=$HOME/models/v41-work; OUT=$W/engine_batch; mkdir -p $OUT
NEWD=$HOME/v41-s5-batch/cuda; REF=$HOME/v41-s5/cuda/build/v41_decode; NEW=$NEWD/build/v41_decode
CK=$W/thor/KU312; KS=$CK/keepset.json; OV=$W/thor/overlay_nvfp4_gptq; I8=ops/logs/s0/ids/ids_8192.txt
BP=ops/engine/batch_s4_prompts.txt; PY=.venv/bin/python
say() { echo "[batch-s5] $(date -Is) $*"; }

[ "$(git -C $HOME/v41-s5-batch rev-parse --abbrev-ref HEAD)" = engine-batch-s5 ] || { say "STOP: worktree not on engine-batch-s5"; exit 1; }
NC=$(git -C $HOME/v41-s5-batch rev-parse --short=7 HEAD); say "new commit $NC"
git -C $HOME/v41-s5-batch diff --quiet ddf09c3 HEAD -- cuda || { say "STOP: cuda/ at $NC differs from registered ddf09c3"; exit 1; }
[ -z "$(git -C $HOME/v41-s5-batch status --porcelain --untracked-files=no)" ] || { say "STOP: worktree dirty"; exit 1; }
for f in $REF $CK/thor.json $KS $OV $I8 $BP ops/fa/fa_arm.sh ops/zenith/gpuq.sh; do [ -e $f ] || { say "STOP: missing $f"; exit 1; }; done

ops/zenith/gpuq.sh bs5-build bash -c "cd $NEWD && mkdir -p build/obj && bash scripts/build_v41.sh v41_decode && bash scripts/build_v41.sh v41_server" \
  || { say "STOP: build failed"; exit 1; }
RM=$(md5sum $REF | cut -c1-12)
say "build done: new md5 $(md5sum $NEW | cut -c1-12), ref md5 $RM"

run() { # tag bin envs extra [seqmax] [ids]
  [ -f ops/logs/fa/bench/$1.json ] && { say "$1 exists, skip"; return 0; }
  V41_BIN=$2 FA_TIMEOUT=2h ops/zenith/gpuq.sh $1 ops/fa/fa_arm.sh $1 $CK $KS ${5:-524288} ${6:-$I8} 256 1 "DSV4_NVFP4_OVERLAY=$OV $3" "$4"
  say "$1 rc=$?"
}
if [ "$RM" = ef6c59cd975d ]; then RA=bs3_ref_ar RS=bs3_ref_spec RP=bs3_ref_samp; say "REF unchanged: reusing bs3_ref_* arms"
else RA=bs5_ref_ar RS=bs5_ref_spec RP=bs5_ref_samp
  run bs5_ref_ar   $REF "V41_SFX=0" ""
  run bs5_ref_spec $REF "" "--spec 3"
  run bs5_ref_samp $REF "V41_SFX=0" "--temp 1.0 --top-p 0.95 --seed 1"
fi
run bs5_new_ar   $NEW "V41_SFX=0" ""
run bs5_new_spec $NEW "" "--spec 3"
run bs5_new_samp $NEW "V41_SFX=0" "--temp 1.0 --top-p 0.95 --seed 1"
run bs5_bc_greedy    $NEW "V41_SFX=0" "--batch-check $BP" 65536
run bs5_bc_samp      $NEW "V41_SFX=0" "--batch-check $BP --temp 1.0 --top-p 0.95 --seed 1" 65536
run bs5_bc_gumbel    $NEW "V41_SFX=0" "--batch-check $BP --temp 0.7 --seed 2" 65536
run bs5_bc_greedy_ng $NEW "V41_SFX=0" "--batch-check $BP --no-graph" 65536
run bs5_bc_samp_ng   $NEW "V41_SFX=0" "--batch-check $BP --temp 1.0 --top-p 0.95 --seed 1 --no-graph" 65536

RA=$RA RS=$RS RP=$RP $PY -I - <<'PYEOF'
import json, os
B = "ops/logs/fa/bench"; out = os.path.expanduser("~/models/v41-work/engine_batch/s5check.json")
def j(t):
    try: return json.load(open(f"{B}/{t}.json"))
    except Exception: return None
res = {}
for arm, a, b in [("ar", os.environ["RA"], "bs5_new_ar"), ("spec", os.environ["RS"], "bs5_new_spec"),
                  ("samp", os.environ["RP"], "bs5_new_samp")]:
    x, y = j(a), j(b)
    if not x or not y: res[arm] = {"ok": False, "why": "missing json", "ref": a}; continue
    d = next((i for i, (p, q) in enumerate(zip(x["ids"], y["ids"])) if p != q), None)
    res[arm] = {"ok": x["ids"] == y["ids"] and x["prompt_ids"] == y["prompt_ids"], "first_diff": d, "ref": a,
                "n": [len(x["ids"]), len(y["ids"])], "tok_s": [x.get("decode_tok_s"), y.get("decode_tok_s")]}
for arm in ["bc_greedy", "bc_samp", "bc_gumbel"]:
    x = j("bs5_" + arm)
    if not x: res[arm] = {"ok": False, "why": "missing json"}; continue
    rep = x.get("batch_graph_replays", 0) or 0
    res[arm] = {"ok": x.get("verdict") == "PASS" and rep > 0, "void_no_graph": rep <= 0,
                "graph_captures": x.get("batch_graph_captures"), "graph_replays": rep, "batch_tok_s": x.get("batch_tok_s"),
                "rows": [{k: r[k] for k in ("row", "equal", "first_diff", "prompt_tokens")}
                         | {"n": [len(r["serial"]), len(r["batched"])]} for r in x["rows"]]}
for arm in ["bc_greedy", "bc_samp"]:
    g, e = j("bs5_" + arm), j("bs5_" + arm + "_ng")
    if not g or not e: res[arm + "_ng"] = {"ok": False, "why": "missing json"}; continue
    rows = []
    for rg, re_ in zip(g["rows"], e["rows"]):
        d = next((i for i, (p, q) in enumerate(zip(rg["batched"], re_["batched"])) if p != q), None)
        rows.append({"row": rg["row"], "equal": rg["batched"] == re_["batched"], "first_diff": d})
    res[arm + "_ng"] = {"ok": len(g["rows"]) == len(e["rows"]) and all(r["equal"] for r in rows), "rows": rows,
                        "eager_verdict": e.get("verdict"), "batch_tok_s_graph_vs_eager": [g.get("batch_tok_s"), e.get("batch_tok_s")]}
res["verdict"] = "PASS" if all(v["ok"] for v in res.values()) else "FAIL"
json.dump(res, open(out, "w"), indent=1)
print("[batch-s5] verdict", res["verdict"], json.dumps(res))
PYEOF
say "done"
