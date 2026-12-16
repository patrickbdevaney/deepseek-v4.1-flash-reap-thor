#!/usr/bin/env python3
"""1214 SHIP x C2-384 (coordinator 12-14): no second weight download for a smaller resident set. For D = 0..24 least-
routed residents per layer (x1214 S1 calibration counts, the c384_mem_solve.py criterion), report how many sit in the
D2 IQ1_M pool of the U312 alloc: those records are bit-identical to tail records (tail_nvme quant verifies kept IQ1_M
bytes == build pool bytes per layer), so demoting them needs only the KU312 build, not the source shards. Experts at
other levels would need a requant from source -> listed, so the builder can add them to the tail pass while shards
stream. Out: $V41_WORK/s5/demote_check.json"""
import json, os
from pathlib import Path
import numpy as np
W = Path(os.environ["V41_WORK"])
al = json.load(open(W / "s5" / "alloc_U312.json"))
z = np.load(W / "s1" / "routing_freq_x1214.npz")
cnt = z["counts"].sum(1)                     # [L, E] calibration routing counts, all buckets
out = {"criterion": "least-routed residents (x1214 calib counts), c384_mem_solve.py", "per_D": {}, "non_iq1m": {}}
for D in (8, 16, 24):
    tot = iq = 0; bad = {}
    for L in range(cnt.shape[0]):
        a = al["alloc"][str(L)]; keep = np.array(a["keep"])
        low = keep[np.argsort(cnt[L, keep], kind="stable")[:D]]
        lv = [a["level"][str(int(e))] for e in low]
        tot += D; iq += sum(x == "IQ1_M" for x in lv)
        b = [int(e) for e, x in zip(low, lv) if x != "IQ1_M"]
        if b: bad[str(L)] = b
    out["per_D"][str(D)] = {"demoted": tot, "iq1m": iq, "need_source_requant": tot - iq}
    out["non_iq1m"][str(D)] = bad
json.dump(out, open(W / "s5" / "demote_check.json", "w"), indent=1)
print("demote_check", {k: v for k, v in out["per_D"].items()})
