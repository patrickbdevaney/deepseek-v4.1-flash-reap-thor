#!/usr/bin/env python3
"""Lever 2b mass table + swap selection (CPU only), implementing the rule REGISTERED 2026-12-06 05:58 (tick 151) in
docs/levers/LEVER2_PLAN.md "Arm 2b: REGISTERED", steps 1-3 and the leftover-byte count of step 4.

share_{s,L}(e) = sum over the token set of subdomain s of the teacher top-6 weight on e / sum of all top-6 weight
(coverage teacher routing $W/s1/s03_cov_{a..d}/routing/L*_idx,_w; token sets = every position of the subdomain's docs,
exactly as ops/coverage/report.py builds them). Bank mass = $W/s03/bank/L*.npz `sq` summed over buckets.

  python3 ops/levers/l2b_mass.py run        -> $W/lever2/b/mass_L{L}.npz + $W/lever2/b/selection.json
  python3 ops/levers/l2b_mass.py selftest   (synthetic, no data)
Step 4's upgrade ranking needs eps (qerr_probe) and is a separate pass; this writes the leftover bytes and the
zul_Latn shares it will rank on.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.coverage import report as CR  # noqa: E402
from ops.isobyte import budget as BU  # noqa: E402
from ops.lib import metrics  # noqa: E402

CHUNKS = ["cov_a", "cov_b", "cov_c", "cov_d"]
N_LAYERS, TOPK, N_EXP = 40, 6, 384
DROP_FRAC, BANK_FRAC, SWAP_CAP = 0.25, 0.25, 8
ADD_LEVEL = "IQ1_M"


def out_dir() -> Path:
    return CR.W() / "lever2" / "b"


def code_sub(s: str) -> bool:
    return s.startswith("code:") or s.startswith("hdl:")


def select_layer(shares: np.ndarray, subs: list[str], bank: np.ndarray, levels: dict[int, str]) -> dict:
    """rule steps 1-3 for one layer. shares: (n_sub, N_EXP). levels: kept expert -> level."""
    kept = np.array(sorted(levels), np.int64)
    nonmx = np.array([e for e in kept if levels[e] != "MXFP4"], np.int64)
    dropped = np.setdiff1d(np.arange(N_EXP), kept)
    med = np.median(shares[:, kept], axis=1)                     # per subdomain, median kept share
    low_all = (shares[:, nonmx] < DROP_FRAC * med[:, None]).all(0)
    low_bank = bank[nonmx] < BANK_FRAC * np.median(bank[kept])
    D = nonmx[low_all & low_bank]
    ci = np.array([i for i, s in enumerate(subs) if code_sub(s)], np.int64)
    code = shares[ci].mean(0)
    code_med = float(np.median(code[kept]))
    A = [int(e) for e in dropped[np.argsort(-code[dropped], kind="stable")] if code[e] >= code_med]
    D_sorted = [int(e) for e in D[np.argsort(shares[:, D].max(0), kind="stable")]] if D.size else []
    n = min(len(D_sorted), len(A), SWAP_CAP)
    drops, adds = D_sorted[:n], A[:n]
    left = sum(BU.level_bytes(levels[e]) - BU.level_bytes(ADD_LEVEL) for e in drops)
    return {"n_D": len(D_sorted), "n_A": len(A), "n": n, "drops": drops, "adds": adds,
            "drop_levels": [levels[e] for e in drops], "leftover_bytes": int(left), "code_median": code_med,
            "add_code_share": [float(code[e]) for e in adds],
            "drop_max_share": [float(shares[:, e].max()) for e in drops]}


def load_chunks():
    """per chunk: tok_sub (token -> subdomain index or -1) and the subdomain list (shared across chunks)."""
    subs: list[str] = []
    out = {}
    for tag in CHUNKS:
        if not CR.teacher_ok(tag):
            raise SystemExit(f"{tag}: teacher routing not validated")
        C = metrics.corpus(CR.corp(tag))
        tok_doc, docs = CR.doc_table(C)
        for d in docs:
            if d["sub"] not in subs:
                subs.append(d["sub"])
        dsub = np.array([subs.index(d["sub"]) for d in docs], np.int64)
        out[tag] = np.where(tok_doc >= 0, dsub[np.maximum(tok_doc, 0)], -1)
    return out, subs


def run() -> None:
    ks = json.loads((CR.W() / "thor" / "KU312" / "keepset.json").read_text())
    if ks["sha256"] != CR.KEEPSET_SHA:
        raise SystemExit(f"keepset sha {ks['sha256']} != registered {CR.KEEPSET_SHA}")
    plan = json.loads((CR.W() / "s5" / "plan_U312.json").read_text())["layers"]
    tok_sub, subs = load_chunks()
    if len(subs) != 135:
        raise SystemExit(f"{len(subs)} subdomains, registered 135")
    od = out_dir(); od.mkdir(parents=True, exist_ok=True)
    zi = subs.index("lang:zul_Latn") if "lang:zul_Latn" in subs else None
    res = {"rule": "docs/levers/LEVER2_PLAN.md Arm 2b REGISTERED 2026-12-06 05:58", "subdomains": subs,
           "keepset_sha256": ks["sha256"], "layers": {}}
    for L in range(N_LAYERS):
        t0 = time.time()
        levels = {int(e): f for e, f in plan[str(L)].items()}
        if sorted(levels) != sorted(int(e) for e in ks["keep"][str(L)]):
            raise SystemExit(f"L{L}: plan kept set != keepset")
        num = np.zeros((len(subs), N_EXP)); den = np.zeros(len(subs))
        for tag in CHUNKS:
            r = CR.s03(tag) / "routing"
            idx = np.asarray(np.load(r / f"L{L}_idx.npy", mmap_mode="r"), np.int64)
            w = np.asarray(np.load(r / f"L{L}_w.npy", mmap_mode="r"), np.float64)
            ts = tok_sub[tag]
            if idx.shape != (ts.size, TOPK):
                raise SystemExit(f"{tag} L{L}: routing {idx.shape} vs {ts.size} tokens")
            sel = ts >= 0
            flat = (np.repeat(ts[sel], TOPK) * N_EXP + idx[sel].reshape(-1))
            num += np.bincount(flat, w[sel].reshape(-1), len(subs) * N_EXP).reshape(len(subs), N_EXP)
            den += np.bincount(ts[sel], w[sel].sum(1), len(subs))
        if (den <= 0).any():
            raise SystemExit(f"L{L}: empty subdomain {[subs[i] for i in np.where(den <= 0)[0]]}")
        shares = num / den[:, None]
        bank = np.load(BU.WORK / "s03" / "bank" / f"L{L}.npz")["sq"].sum(0)
        np.savez(od / f"mass_L{L}.npz", shares=shares, bank=bank)
        sel_L = select_layer(shares, subs, bank, levels)
        if zi is not None:
            sel_L["zul_top_kept"] = [int(e) for e in sorted(levels, key=lambda e: -shares[zi, e])[:16]]
        res["layers"][str(L)] = sel_L
        print(f"L{L}: D {sel_L['n_D']} A {sel_L['n_A']} swaps {sel_L['n']} leftover {sel_L['leftover_bytes']} B "
              f"({time.time() - t0:.1f} s)", flush=True)
    tot = sum(v["n"] for v in res["layers"].values())
    res["total_swaps"] = tot
    res["total_leftover_bytes"] = sum(v["leftover_bytes"] for v in res["layers"].values())
    res["verdict_step5"] = "no swap candidates: 2b NOT built" if tot == 0 else "build 2b"
    res["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (od / "selection.json").write_text(json.dumps(res, indent=1))
    print(f"total swaps {tot}, leftover {res['total_leftover_bytes']} B -> {res['verdict_step5']}")


def selftest() -> None:
    rng = np.random.default_rng(0)
    subs = ["code:CSS", "code:Python", "lang:zul_Latn", "fdc:500"]
    levels = {e: "IQ1_M" for e in range(312)}
    levels[0] = "MXFP4"; levels[5] = "IQ2_XS"
    sh = rng.uniform(0.5, 1.5, (4, N_EXP)) / N_EXP
    sh[:, [5, 7, 9]] = 1e-6                     # kept, near-zero everywhere -> drop candidates (5 is IQ2_XS)
    sh[:, 0] = 1e-6                             # MXFP4: must never be dropped
    sh[0, 320] = sh[1, 320] = 0.02              # dropped expert, strong on code -> first add
    sh[0, 330] = 0.01                           # second add (mean over 2 code subs 0.005+)
    bank = np.ones(N_EXP); bank[[0, 5, 7, 9]] = 0.0
    r = select_layer(sh, subs, bank, levels)
    assert 0 not in r["drops"], r
    assert set(r["drops"]) <= {5, 7, 9} and r["n"] == min(3, r["n_A"], SWAP_CAP), r
    assert r["adds"][:2] == [320, 330], r
    exp_left = (BU.level_bytes("IQ2_XS") - BU.level_bytes("IQ1_M")) if 5 in r["drops"] else 0
    assert r["leftover_bytes"] == exp_left, r
    bank[7] = 1.0                               # bank mass rescues expert 7
    assert 7 not in select_layer(sh, subs, bank, levels)["drops"]
    print("selftest PASS", {k: r[k] for k in ("n_D", "n_A", "n", "drops", "adds", "leftover_bytes")})


if __name__ == "__main__":
    {"run": run, "selftest": selftest}[sys.argv[1]]()
