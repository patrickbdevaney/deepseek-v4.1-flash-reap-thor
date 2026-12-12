#!/usr/bin/env python3
"""Lever 2b assembly (CPU): $W/lever2/b/KU312_2b = KU312 with layers 13/14/18 taken from the 3-layer patch write
$W/lever2/b/part (s5_build write --layers ... --reuse-from KU312). Unchanged files are symlinks to KU312 (NVMe has no
room for a second ~91 GiB build). thor.json = KU312's with the changed layers' tensors/files/pools/alloc/sources
replaced, keepset_sha256 = the full 2b keep set (must equal plan_2b.info.json), expert_bytes recomputed and asserted
<= U312's 97,564,262,400 B. Every manifest file is sha-verified. Idempotent: refuses if the output exists.
  python3 ops/levers/l2b_assemble.py
"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, "/home/patrickd/v41-s5")
from ops.lib import keepset, thor_format as TF  # noqa: E402

W = Path("/home/patrickd/models/v41-work")
KU, PART, OUT = W / "thor/KU312", W / "lever2/b/part", W / "lever2/b/KU312_2b"
info = json.load(open(W / "lever2/b/plan_2b.info.json"))
plan = json.load(open(W / "lever2/b/plan_2b.json"))
CH = [int(L) for L in info["changed_layers"]]
if OUT.exists():
    raise SystemExit(f"{OUT} exists (refusing; inspect it)")
km, pm = json.load(open(KU / "thor.json")), json.load(open(PART / "thor.json"))
assert km["complete"] and pm["complete"], "inputs not complete"
assert pm["s5"]["plan_sha256"] == info["plan_sha256"], "part was written from a different plan"
assert sorted(pm["s5"]["layers"]) == CH, pm["s5"]["layers"]
cf = {TF.layer_file(L) for L in CH}
assert pm["files"]["d2-tables.safetensors"]["sha256"] == km["files"]["d2-tables.safetensors"]["sha256"], "d2 tables differ"
OUT.mkdir(parents=True)
for f in sorted(os.listdir(KU)):
    if f in cf or f in ("thor.json", "keepset.json"):
        continue
    os.symlink(KU / f, OUT / f)
for f in sorted(cf):
    os.link(PART / f, OUT / f)            # same filesystem; part dir stays as the provenance copy
m = json.loads(json.dumps(km))
for n in [n for n, t in m["tensors"].items() if t["file"] in cf]:
    del m["tensors"][n]
for n, t in pm["tensors"].items():
    if t["file"] in cf:
        m["tensors"][n] = t
for f in cf:
    m["files"][f] = pm["files"][f]
for L in CH:
    s = str(L)
    m["pools"][s] = pm["pools"][s]; m["alloc"][s] = pm["alloc"][s]
    m["s5"].setdefault("sources", {})[s] = pm["s5"]["sources"][s]
keep = {L: sorted(int(e) for e in v) for L, v in plan["layers"].items()}
fp = keepset.save(OUT / "keepset.json", keep, source="lever 2b plan " + info["plan_sha256"][:16])
assert fp == info["keepset_sha256"], (fp, info["keepset_sha256"])
m["keepset_sha256"] = fp
m["s5"]["lever2b"] = {"plan": str(W / "lever2/b/plan_2b.json"), "plan_sha256": info["plan_sha256"],
                      "base": str(KU), "base_keepset_sha256": km["keepset_sha256"], "changed_layers": CH,
                      "part": str(PART)}
(OUT / "thor.json").write_text(json.dumps(m))
b = TF.Build(OUT)
b.m["expert_bytes"] = int(b.expert_bytes())
b.m["expert_bpw"] = b.m["expert_bytes"] * 8 / (312 * 40 * 35389440)      # 35,389,440 params per expert (budget.PARAMS_PER_EXPERT)
b.save()
bad = b.verify()
print("expert_bytes 2b", b.m["expert_bytes"], "U312", km["expert_bytes"], "bpw", round(b.m["expert_bpw"], 6), "bad", bad)
assert not bad, bad
assert b.m["expert_bytes"] <= 97564262400, "2b expert bytes exceed U312"
print("assembled", OUT, "keepset", fp[:16])
