#!/usr/bin/env python3
"""1214 SHIP G-KL verdict (registered 12-14): the 1214 U312g build scored teacher-forced by the v1.1 engine
(ops/s5/s5_g3.py kl) on the ~16 held-out rows of $W/1214/gates/gkl_rows.json, against the 1214 teacher from the same
S1 pass. PASS iff token-mean kl32 <= 0.60 AND top-1 agreement >= 0.75 (ops/lib/metrics.load_arm, as l1_report).
  g_kl.py RUN_ROOT ARM -> $W/1214/gates/g_kl.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ops.lib import env, metrics  # noqa: E402
root, arm = Path(sys.argv[1]), sys.argv[2]
W14 = env.WORK
sel = json.load(open(W14 / "gates" / "gkl_rows.json"))
rows = [int(r["row"] if isinstance(r, dict) else r) for r in (sel["rows"] if isinstance(sel, dict) else sel)]
C = metrics.corpus(W14 / "s1" / "corpus_x1214"); T = metrics.teacher(W14 / "s1" / "s03_x1214")
a = metrics.load_arm(root, arm, rows, C, T)
kl, ag = float(np.mean(a["kl32"])), float(np.mean(a["agree"]))
per = {}
for r in rows:
    s = a["row"] == r
    per[str(r)] = {"tokens": int(s.sum()), "kl32": float(np.mean(a["kl32"][s])), "top1": float(np.mean(a["agree"][s]))}
# REPORTED (amendment 12-14, not gated): kl32 on DSML decision tokens = positions t whose predicted token t+1 carries
# flags bit 4|8|16 (tool name / parameter key / parameter value), as docs/S1_DATA.md 2.3 defines.
FL = np.load(W14 / "s1" / "corpus_x1214" / "flags.npy", mmap_mode="r")
off = np.array([C["rows"][int(r)]["offset"] for r in a["row"]])
nxt = np.minimum(off + a["pos"] + 1, len(FL) - 1)
dec = (np.asarray(FL[nxt]) & (4 | 8 | 16)) > 0
n_tool_rows = sum(1 for r in rows if str(C["rows"][r]["bucket"]).endswith("toolcall"))
v = "PASS" if kl <= 0.60 and ag >= 0.75 and n_tool_rows >= 4 else "FAIL"
out = {"gate": "G-KL", "verdict": v, "kl32": kl, "top1": ag, "tokens": int(a["kl32"].size), "rows": len(rows),
       "rule": "kl32 <= 0.60 AND top-1 >= 0.75 AND >= 4 tool-call rows", "toolcall_rows": n_tool_rows,
       "reported_dsml_decision": {"tokens": int(dec.sum()), "kl32": float(np.mean(a["kl32"][dec])) if dec.any() else None,
                                  "top1": float(np.mean(a["agree"][dec])) if dec.any() else None}, "ref_1017_U312g": {"kl32": 0.4730, "top1": 0.7984, "note": "69 S10 L1 rows, not the same rows"},
       "run_root": str(root), "arm": arm, "per_row": per, "ts": env.now()}
env.atomic_json(W14 / "gates" / "g_kl.json", out)
print(f"G-KL {v}: kl32 {kl:.4f} top-1 {ag:.4f} over {out['tokens']} tokens / {len(rows)} rows")
sys.exit(0 if v == "PASS" else 1)
