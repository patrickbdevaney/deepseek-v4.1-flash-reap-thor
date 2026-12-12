#!/usr/bin/env python3
"""H2H-COV metric m (registered SPRINT_LOG 2026-12-07, before data): per coverage subdomain, the share of the
unpruned teacher's top-6 routing weight landing on experts DROPPED by each arm (U312 keepset vs ISTA Coder
kept-experts.json), all 40 layers. CPU only. Reuses ops/coverage/report.py's exact accounting.
  python3 -I ops/h2h/m_ista.py KEPT_EXPERTS_JSON OUT_JSON
"""
import ast, json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "ops/coverage"))
import report as R
from ops.lib import metrics

d = json.load(open(sys.argv[1])); KI = d["kept_experts"]
KI = ast.literal_eval(KI) if isinstance(KI, str) else KI
K = json.load(open(R.W() / "thor" / "KU312" / "keepset.json")); assert K["sha256"] == R.KEEPSET_SHA
keeps = {"U312": [np.asarray(K["keep"][str(L)], np.int64) for L in range(R.N_LAYERS)],
         "ISTA": [np.asarray(KI[str(L)], np.int64) for L in range(R.N_LAYERS)]}
assert all(len(k) == 192 for k in keeps["ISTA"])
P = json.load(open(R.W() / "coverage" / "panel_report.json"))
acc = {s: {"family": v["family"], "label": v["label"], "docs": 0, "tokens": 0, **{a: [0.0, 0.0] for a in keeps}} for s, v in P["subdomains"].items()}
for ch in P["chunks"]:
    tag = ch["tag"]; C = metrics.corpus(R.corp(tag)); tok_doc, docs = R.doc_table(C)
    if not R.teacher_ok(tag): print("skip", tag); continue
    for a, kp in keeps.items():
        dw, tw = R.dropped_mass(tag, tok_doc, len(docs), kp)
        for i, dd in enumerate(docs):
            acc[dd["sub"]][a][0] += dw[i]; acc[dd["sub"]][a][1] += tw[i]
    for dd in docs: acc[dd["sub"]]["docs"] += 1; acc[dd["sub"]]["tokens"] += dd["n"]
out = {}
for s, v in acc.items():
    if v["U312"][1] > 0:
        out[s] = {"family": v["family"], "label": v["label"], "docs": v["docs"] // 1, "tokens": v["tokens"],
                  "m_U312": v["U312"][0] / v["U312"][1], "m_ISTA": v["ISTA"][0] / v["ISTA"][1]}
json.dump(out, open(sys.argv[2], "w"), indent=1)
mu = np.array([o["m_U312"] for o in out.values()]); mi = np.array([o["m_ISTA"] for o in out.values()])
print(f"subdomains {len(out)}  m median U312 {np.median(mu):.4f}  ISTA {np.median(mi):.4f}  ISTA>U312 in {(mi>mu).sum()}/{len(out)}")
for s in ("code:Rust", "hdl:Verilog", "hdl:VHDL"):
    if s in out: print(s, f"m U312 {out[s]['m_U312']:.4f}  ISTA {out[s]['m_ISTA']:.4f}")
fam = {}
for o in out.values(): fam.setdefault(o["family"], []).append((o["m_U312"], o["m_ISTA"]))
for f, v in sorted(fam.items()):
    a = np.array(v); print(f"  {f:22s} n={len(v):3d}  m U312 {a[:,0].mean():.4f}  ISTA {a[:,1].mean():.4f}")
lo = sorted(out.items(), key=lambda kv: -kv[1]["m_ISTA"])[:12]
print("highest ISTA m:", [(s, round(o["m_ISTA"], 3), round(o["m_U312"], 3)) for s, o in lo])
