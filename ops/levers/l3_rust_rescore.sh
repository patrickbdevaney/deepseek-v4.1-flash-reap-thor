#!/usr/bin/env bash
# Lever 3 screen addendum (tick 200, REPORTED, not a gate; the L3c verdict FAIL stands on kl alone).
# The L3c loop run left 66/150 Rust items pending (light verifier refused at MemAvailable ~2 GiB while v41_server was
# up), so screen.json loop.pass1 counts them as fails. Rescore them with no model process up (inside the gpuq lane),
# then recompute paired pass@1 vs the fully scored control U312g.l2 -> $W/screens/L3c/pass1_rescored.json.
# Log: ops/logs/l3_rust_rescore.log. Queued in $W/gpu_chain/queue.txt.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
exec >>ops/logs/l3_rust_rescore.log 2>&1
export GPUQ_MIN_GIB=108
W=$HOME/models/v41-work; R=$W/eval_results; F=$R/L3c.scr/gamedev.humanevalpack_rust.jsonl
say() { echo "[l3-rescore] $(date -Is) $*"; }
say start
ops/zenith/gpuq.sh l3-rust-rescore .venv/bin/python ops/eval/run.py rescore $F || { say "STOP rescore"; exit 1; }
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 .venv/bin/python -I - $F ${F%.jsonl}.rescored.jsonl \
  $R/U312g.l2/gamedev.humanevalpack_rust.jsonl $W/screens/L3c/pass1_rescored.json <<'PY' || { say "STOP pass1"; exit 1; }
import json, math, sys
def items(p):
    d = {}
    for l in open(p):
        r = json.loads(l)
        if r.get("type") not in ("header", "summary") and "id" in r: d[r["id"]] = r
    return d
orig, a, b = items(sys.argv[1]), items(sys.argv[2]), items(sys.argv[3])
ids = sorted(b); assert set(a) == set(b) == set(orig), (len(a), len(b))
ok = lambda d: bool((d.get("result") or {}).get("pass"))
pend = lambda d: (d.get("result") or {}).get("pass") is None
pa, pb = [ok(a[i]) for i in ids], [ok(b[i]) for i in ids]
c1 = sum(x and not y for x, y in zip(pa, pb)); c2 = sum(y and not x for x, y in zip(pa, pb)); n = c1 + c2
p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(c1, c2) + 1)) / 2 ** n)
out = {"n": len(ids), "pending_before": sum(pend(orig[i]) for i in ids), "pending_after": sum(pend(a[i]) for i in ids),
       "pass1": {"cand": sum(pa) / len(ids), "ctrl": sum(pb) / len(ids), "cand_only": c1, "ctrl_only": c2, "p_exact_mcnemar": p},
       "note": "reported addendum to screens/L3c/screen.json (tick 200); not a gate"}
json.dump(out, open(sys.argv[4], "w"), indent=1); print(json.dumps(out))
PY
say done
