#!/usr/bin/env python3
"""G1M plumbing diagnostic (registered SPRINT_LOG tick 267, 2026-12-11).

For each flagged (layer, slot): eps of the G1M bytes vs its own teacher, vs 4 other teachers of the same pool,
and eps of the U312 (RTN) bytes of the same slot vs its own teacher. Same eps definition as s5_build.check_build.
PASS per slot iff own < 0.5 and min(other) >= 2*own and own <= rtn + 0.10. CPU only.
"""
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402

from ops.lib import st_io  # noqa: E402
from ops.lib import thor_format as TF  # noqa: E402
from ops.s5 import quant as Q  # noqa: E402

W = Q.WORK
G1M = Path(os.environ.get("DIAG_BUILD", str(W / "gptq_iq1m" / "full" / "KU312g1m")))
U312 = W / "thor" / "KU312"
SLOTS = json.loads(os.environ["DIAG_SLOTS"]) if "DIAG_SLOTS" in os.environ else [(8, 308), (9, 132), (15, 254), (18, 224), (22, 205), (23, 200), (24, 119), (25, 266), (28, 207),
         (29, 159), (30, 127), (33, 178)]


def pool_of(build, L, slot):
    m = json.load(open(build / "thor.json"))
    for P in m["pools"][str(L)]["pools"]:
        if P["lo"] <= slot < P["hi"]:
            return P
    raise KeyError((L, slot))


def deq(build, P, j, proj, lv):
    rd = st_io.Reader(build / TF.layer_file(L_CUR))
    o, i = Q.SHAPE[proj]
    Wd = np.zeros((o, i), np.float32)
    for pr, part, qt, rows, cols, rsl, csl in Q.parts(lv):
        if pr != proj:
            continue
        k = proj + (".lo" if part == "lo" else "")
        arr = np.asarray(rd.get(P["src"][k]["t"])[int(P["src"][k].get("first", 0)) + j])
        Wd[rsl, csl] = Q.dequant_part(arr, qt, rows, cols, None)
    return Wd


def eps(Wd, L, e, proj, imp):
    Wm = Q.master_f32(L, e, proj).astype(np.float64)
    A = (imp["mid"][e] if proj == "w2" else imp["in"][e]).astype(np.float64)
    d = Wm - Wd
    return float((d * d * A).sum() / max(float((Wm ** 2 * A).sum()), 1e-30))


out = []
for L, slot in SLOTS:
    L_CUR = L
    imp = Q.importance(L)
    P = pool_of(G1M, L, slot)
    Pu = pool_of(U312, L, slot)
    j = slot - P["lo"]
    e = P["teacher"][j]
    assert Pu["teacher"][slot - Pu["lo"]] == e and P["level"] == "IQ1_M" == Pu["level"]
    rng = np.random.default_rng(1211 + L)
    others = [x for x in rng.choice(P["teacher"], 6, replace=False).tolist() if x != e][:4]
    own, rtn, oth = {}, {}, {}
    for proj in Q.PROJ:
        Wg = deq(G1M, P, j, proj, "IQ1_M")
        own[proj] = eps(Wg, L, e, proj, imp)
        rtn[proj] = eps(deq(U312, Pu, slot - Pu["lo"], proj, "IQ1_M"), L, e, proj, imp)
        oth[proj] = min(eps(Wg, L, x, proj, imp) for x in others)
    wo, wr, wx = max(own.values()), max(rtn.values()), min(oth.values())
    ok = wo < 0.5 and wx >= 2 * wo and wo <= wr + 0.10
    r = {"L": L, "slot": slot, "teacher": e, "own": own, "rtn": rtn, "other_min": oth, "others": others,
         "worst_own": wo, "worst_rtn": wr, "min_other": wx, "pass": ok}
    print(json.dumps(r), flush=True)
    out.append(r)
v = {"pass": all(r["pass"] for r in out), "n": len(out), "rows": out}
Path(os.environ.get("DIAG_OUT", str(W / "gptq_iq1m" / "full" / "slot_diag.json"))).write_text(json.dumps(v, indent=1))
print("VERDICT", "PASS" if v["pass"] else "FAIL")
