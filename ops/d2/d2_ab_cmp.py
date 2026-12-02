#!/usr/bin/env python3
"""summarise ops/d2/d2_ab.sh: per-arm decode tok/s over a set of rounds (process = unit), paired per round vs a0k,
and the identity checks (a1 / a1p1 must emit a0k's ids: same kernels, pooled split + masked 384-row router)."""
import hashlib
import json
import math
import sys
from pathlib import Path

out = Path(sys.argv[1])
RND = tuple(int(x) for x in sys.argv[2:]) or (1, 2, 3)      # round sets are reported separately, never pooled
print(f"rounds {RND}" + ("  [CONFOUNDED: F-A alloc (nice 19 CPU + memory traffic) ran beside rounds 1-3; the S5 gate's 4 "
                         "quantizer workers also ran 11:46:44-11:48 during round 1 a0 and the start of a1]"
                         if set(RND) & {1, 2, 3} else "  [host state per arm: host.log]"))
ARMS = ("a0k", "a0", "a1", "a1p1", "a2")
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}   # keyed by degrees of freedom
md5 = lambda ids: hashlib.md5(json.dumps(ids).encode()).hexdigest()[:12]
R = {}
for a in ARMS:
    for r in RND:
        p = out / f"r{r}_{a}.json"
        if p.exists():
            j = json.load(open(p))
            R[(a, r)] = j


def ci(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, T95[n - 1] * sd / math.sqrt(n)


ok = True
print("| arm | n | tok/s per round (mean of 3 in-process repeats) | mean | 95% CI half | in-process min-max | ids md5 | deterministic |")
print("|---|---:|---|---:|---:|---|---|---|")
for a in ARMS:
    v = [R[(a, r)] for r in RND if (a, r) in R]
    if not v:
        print(f"| {a} | 0 | MISSING | | | | | |"); ok = False; continue
    xs = [x["decode_tok_s"] for x in v]
    m, h = ci(xs)
    mm = f"{min(x['decode_tok_s_min'] for x in v):.2f}-{max(x['decode_tok_s_max'] for x in v):.2f}"
    ids = {md5(x["ids"]) for x in v}
    print(f"| {a} | {len(v)} | {', '.join(f'{x:.2f}' for x in xs)} | {m:.2f} | {h:.2f} | {mm} | {','.join(sorted(ids))} | "
          f"{all(x.get('deterministic') for x in v)} |")
print()
print("paired per round vs a0k (same round, same lane job):")
for a in ARMS[1:]:
    d = [R[(a, r)]["decode_tok_s"] - R[("a0k", r)]["decode_tok_s"] for r in RND if (a, r) in R and ("a0k", r) in R]
    if not d:
        continue
    m, h = ci(d)
    base = sum(R[("a0k", r)]["decode_tok_s"] for r in RND if ("a0k", r) in R) / max(1, sum(("a0k", r) in R for r in RND))
    sig = "n/a" if math.isnan(h) else ("SLOWER beyond CI" if m + h < 0 else "FASTER beyond CI" if m - h > 0 else "within CI of 0")
    print(f"  {a} - a0k: {m:+.2f} tok/s [{m - h:+.2f}, {m + h:+.2f}] ({100 * m / base:+.1f}%), n={len(d)}: {sig}")
ref = {md5(R[("a0k", r)]["ids"]) for r in RND if ("a0k", r) in R}
for a in ("a1", "a1p1"):
    got = {md5(R[(a, r)]["ids"]) for r in RND if (a, r) in R}
    same = bool(got) and got == ref and len(ref) == 1
    print(f"identity {a} == a0k ids: {'md5-IDENTICAL' if same else 'DIFFER'} ({sorted(got)} vs {sorted(ref)})")
    ok &= same
ck = {R[k]["ckpt"] for k in R}
print(f"served checkpoint(s): {sorted(ck)}")
print("PASS (identity)" if ok else "FAIL (identity or missing runs)")
