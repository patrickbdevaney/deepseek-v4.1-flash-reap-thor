#!/usr/bin/env python3
"""Lever 2b plan (CPU): plan_U312.json + the registered swaps in $W/lever2/b/selection.json -> $W/lever2/b/plan_2b.json
(s5-plan-1; each add at the selection's add level IQ1_M; keep 312 per layer). Also writes the full 2b keepset
fingerprint the assembled build must carry.   python3 ops/levers/l2b_plan.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/patrickd/v41-s5")
from ops.s5 import s5_build as S  # noqa: E402
from ops.lib import keepset  # noqa: E402

W = Path("/home/patrickd/models/v41-work")
plan = json.load(open(W / "s5/plan_U312.json"))
sel = json.load(open(W / "lever2/b/selection.json"))
assert sel["keepset_sha256"].startswith("3c866f2d"), sel["keepset_sha256"]
lay = {L: dict(v) for L, v in plan["layers"].items()}
changed = []
for L, v in sel["layers"].items():
    for d, a in zip(v["drops"], v["adds"]):
        assert lay[L].pop(str(d)) == "IQ1_M" and str(a) not in lay[L]
        lay[L][str(a)] = "IQ1_M"
        changed.append(int(L))
    assert len(lay[L]) == 312, (L, len(lay[L]))
out = {"format": "s5-plan-1", "from": "plan_U312 " + plan["sha256"][:16] + " + lever 2b swaps (selection.json)",
       "alloc_sha256": plan.get("alloc_sha256"), "layers": {L: dict(sorted(v.items(), key=lambda x: int(x[0]))) for L, v in lay.items()}}
out["sha256"] = S.plan_sha(out)
(W / "lever2/b/plan_2b.json").write_text(json.dumps(out, indent=1))
keep = {L: sorted(int(e) for e in v) for L, v in out["layers"].items()}
fp = keepset.fingerprint(keep)
info = {"plan_sha256": out["sha256"], "keepset_sha256": fp, "changed_layers": sorted(set(changed)),
        "u312_keepset_sha256": sel["keepset_sha256"]}
(W / "lever2/b/plan_2b.info.json").write_text(json.dumps(info, indent=1))
S.load_plan(W / "lever2/b/plan_2b.json")
print(info)
