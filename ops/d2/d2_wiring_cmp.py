#!/usr/bin/env python3
"""summarise ops/d2/d2_wiring.sh: md5 of the greedy ids per arm and spec K, arm 1 == arm 0, spec == AR, telemetry"""
import hashlib, json, struct, sys
from pathlib import Path

out = Path(sys.argv[1])
md5 = lambda ids: hashlib.md5(json.dumps(ids).encode()).hexdigest()[:12]
res, ok = {}, True
for tag in ("a0k", "a0", "a1", "a2", "a2r"):
    p = out / f"{tag}.json"
    if not p.exists():
        print(f"{tag}: MISSING"); ok = False; continue
    j = json.load(open(p)); res[tag] = j
    sp = j.get("spec")
    if sp:
        print(f"{tag}: nospec md5 {md5(sp['nospec']['ids'])} {sp['nospec']['tok_s']:.2f} tok/s")
        for k in sp["k"]:
            print(f"   K={k['k']} {k['tok_s']:.2f} tok/s, {k.get('tok_per_verify', 0):.2f} tok/verify, identical={k['identical']}"
                  f" {'' if k['identical'] else k.get('diff_class')}")
            ok &= bool(k["identical"])
    else:
        print(f"{tag}: ids md5 {md5(j.get('ids', []))}; " + ", ".join(f"{a}={j[a]}" for a in j if "consist" in a or "determin" in a or "repeat" in a))
if "a0k" in res and "a1" in res:
    a, b = res["a0k"]["spec"], res["a1"]["spec"]
    same = a["nospec"]["ids"] == b["nospec"]["ids"] and all(x["identical"] == y["identical"] for x, y in zip(a["k"], b["k"]))
    print(f"arm 1 vs arm 0k (pooled split + 384-row masked router vs the k_kqm control): {'md5-IDENTICAL' if same else 'DIFFER'}")
    ok &= same
t = out / "a2_tele.bin"
if t.exists():
    b = t.read_bytes(); o = 0; tot = miss = 0
    keep = json.load(open(Path.home() / "models/v41-work/s04/keepset.json"))["keep"]
    while o < len(b):
        L, cap, head = struct.unpack_from("<3i", b, o); o += 12
        ring = struct.unpack_from(f"<{cap * 6}i", b, o); o += cap * 24
        kl = set(int(x) for x in keep[str(L)]); v = [r for r in ring if r >= 0]
        tot += len(v); miss += sum(1 for r in v if r not in kl)
    print(f"telemetry: {tot // 6} token-layers, unmasked top-6 outside the resident 192: {miss / max(tot, 1):.3f} of picks")
print("PASS" if ok else "FAIL")
