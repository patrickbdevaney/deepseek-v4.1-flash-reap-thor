#!/usr/bin/env python3
"""1214 SHIP self-test (CPU, synthetic pass): validate_pass -> retire_pass -> split_bank on a 14-bucket corpus_x1214.

A mini corpus is cut from the real $V41_WORK/s1/corpus_x1214 (rows of every family, incl. vision rows with image spans
and pad, slice rows and parallel-call rows), a fake s03_x1214 pass is written next to it (teacher arrays that satisfy
the pre-registered gates, random routing, a 14-bucket bank), and the three post-pass tools run on it with V41_WORK
pointed at a scratch dir. Nothing under the real V41_WORK is written.

    V41_WORK=~/models/v41-work/1214 .venv/bin/python -I ops/r1214/corpus_selftest.py SCRATCH_DIR
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
REAL = Path(os.environ["V41_WORK"]) / "s1" / "corpus_x1214"
N_L, E, K = 40, 384, 6
SPECIAL = {"<｜end▁of▁sentence｜>": 1, "</think>": 128822, "<think>": 128821, "｜DSML｜": 128825, "<｜User｜>": 128803,
           "<｜System｜>": 128799, "<｜Assistant｜>": 128804, "</": 1718, "<": 30}


def main():
    S = Path(sys.argv[1])
    if S.exists():
        shutil.rmtree(S)
    C, D = S / "s1" / "corpus_x1214", S / "s1" / "s03_x1214"
    C.mkdir(parents=True)
    man = json.load(open(REAL / "manifest.json"))
    rows = [json.loads(l) for l in open(REAL / "rows.jsonl")]
    pick, seen = [], set()
    for r in rows:                                   # first row of each bucket + one slice row + one parallel row
        key = r["bucket"]
        if key not in seen or (r["slice"] and "slice" not in seen) or \
                (any(d.get("parallel") for d in r["docs"]) and "par" not in seen):
            if r["length"] > 20000:
                continue
            pick.append(r); seen.add(key)
            seen |= {"slice"} if r["slice"] else set()
            seen |= {"par"} if any(d.get("parallel") for d in r["docs"]) else set()
    arrs = {k: np.load(REAL / f"{k}.npy") for k in ("tokens", "flags", "types", "valid")}
    out = {k: [] for k in arrs}
    off = 0
    with open(C / "rows.jsonl", "w") as fh:
        for i, r in enumerate(pick):
            for k in arrs:
                out[k].append(arrs[k][r["offset"]:r["offset"] + r["length"]])
            fh.write(json.dumps({**r, "row": i, "offset": off}, ensure_ascii=False) + "\n")
            off += r["length"]
    T = off
    for k, v in out.items():
        np.save(C / f"{k}.npy", np.concatenate(v))
    (C / "manifest.json").write_text(json.dumps({**man, "rows": len(pick), "tokens_total": T}, ensure_ascii=False))
    tok = np.concatenate(out["tokens"]).astype(np.int64)
    rng = np.random.default_rng(0)
    # ---- fake pass: teacher top-1 = the true next token, P(next) = 0.6 everywhere, NaN NLL at row ends
    (D / "teacher").mkdir(parents=True)
    nxt = np.zeros(T, np.int64); nxt[:-1] = tok[1:]
    last = np.zeros(T, bool)
    for r in (json.loads(l) for l in open(C / "rows.jsonl")):
        last[r["offset"] + r["length"] - 1] = True
    p = np.full((T, 32), 0.35 / 31, np.float64); p[:, 0] = 0.6
    ti = rng.integers(2, 128000, (T, 32)).astype(np.int32); ti[:, 0] = nxt
    nll = np.full(T, -np.log(0.6), np.float32); nll[last] = np.nan
    sp = np.full((T, len(SPECIAL)), np.log(1e-4), np.float32)
    for j, (name, tid) in enumerate(SPECIAL.items()):
        sp[nxt == tid, j] = np.log(0.6)
    np.save(D / "teacher" / "top32_logprob.npy", np.log(p).astype(np.float32))
    np.save(D / "teacher" / "top32_ids.npy", ti)
    np.save(D / "teacher" / "lse.npy", np.zeros(T, np.float32))
    np.save(D / "teacher" / "nll_next.npy", nll)
    np.save(D / "teacher" / "special_logprob.npy", sp)
    np.save(D / "teacher" / "entropy.npy", np.full(T, 0.5, np.float32))
    (D / "teacher" / "special_ids.json").write_text(json.dumps(SPECIAL, ensure_ascii=False))
    (D / "routing").mkdir()
    (D / "bank").mkdir()
    B = len(man["buckets"])
    for L in range(N_L):
        np.save(D / "routing" / f"L{L}_idx.npy", rng.integers(0, E, (T, K)).astype(np.uint16))
        w = rng.random((T, K)) + 0.01
        np.save(D / "routing" / f"L{L}_w.npy", (1.5 * w / w.sum(1, keepdims=True)).astype(np.float16))
        bank = {k: rng.random((B, E)) for k in ("sum", "sq", "cnt", "nrm", "nsq", "gat", "gsq")}
        bank.update(x2g_in=rng.random((B, E, 8)), x2g_mid=rng.random((B, E, 4)), hist=rng.integers(0, 9, (E, 64)),
                    osum=rng.random((E, 8)), fmax=rng.random(E), gfmax=rng.random(E), amax_in=rng.random(E),
                    amax_mid=rng.random(E), x2_in=rng.random((E, 8)), x2_mid=rng.random((E, 4)), n_tok=rng.random(E),
                    amax_in_sh=rng.random(1), amax_mid_sh=rng.random(1), x2_in_sh=rng.random(8), x2_mid_sh=rng.random(4),
                    n_tok_sh=rng.random(1), F_sum=rng.random((E, E)), F_cnt=rng.random((E, E)),
                    buckets=np.array(man["buckets"]), rows=np.array(len(pick)), heldout_rows=np.array(3))
        np.savez(D / "bank" / f"L{L}.npz", **bank)
    (D / "s03_ledger.json").write_text(json.dumps({"head": {"done": True}}))
    env = {**os.environ, "V41_WORK": str(S), "CUDA_VISIBLE_DEVICES": ""}
    py = str(REPO / ".venv" / "bin" / "python")

    def run(*a):
        r = subprocess.run([py, "-I", *a], env=env, capture_output=True, text=True, cwd=REPO)
        return r.returncode, r.stdout, r.stderr
    rc, so, se = run("ops/s1/validate_pass.py", "x1214")
    val = json.load(open(D / "validation.json"))
    print("validate rc", rc, "hard_failures", val["hard_failures"], "buckets", sorted(val["by_bucket"]))
    assert rc == 0, se[-2000:]
    assert set(val["by_bucket"]) == set(r["bucket"] for r in pick)
    rc, so, se = run("ops/s1/retire_pass.py", "x1214")
    print("retire rc", rc, so.strip()[-300:])
    assert rc == 0, se[-2000:]
    assert (S / "s1" / "bank_x1214" / "L39.npz").exists() and not (S / "s1" / "bank" / "L0.npz").exists()
    assert (D / "routing" / "L39_idx.npy").exists(), "retire must keep per-token routing (drift_guard needs it)"
    rc, so, se = run("ops/r1214/split_bank.py")
    print("split rc", rc, so.strip()[-400:])
    assert rc == 0, se[-2000:]
    fam = man["families"]
    for L in (0, 39):
        z, a, b = (np.load(S / x / f"L{L}.npz") for x in ("s1/bank_x1214", "s03/bank", "s1/bank"))
        zb = [str(x) for x in z["buckets"]]
        assert [str(x) for x in a["buckets"]] == fam["old"]
        assert [str(x) for x in b["buckets"]] == [man["s1_bucket_names"][x] for x in fam["s1"]]
        for i, n in enumerate(fam["old"]):
            assert np.array_equal(a["sum"][i], z["sum"][zb.index(n)]) and np.array_equal(a["x2g_in"][i], z["x2g_in"][zb.index(n)])
        for i, n in enumerate(fam["s1"]):
            assert np.array_equal(b["sum"][i], z["sum"][zb.index(n)]) and np.array_equal(b["x2g_mid"][i], z["x2g_mid"][zb.index(n)])
        assert np.array_equal(a["fmax"], z["fmax"]) and np.array_equal(b["osum"], z["osum"])
    assert json.load(open(S / "s1" / "bank" / "merged.json"))["passes"] == ["x1214"]
    print("SELFTEST PASS")


if __name__ == "__main__":
    main()
