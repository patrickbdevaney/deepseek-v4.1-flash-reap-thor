#!/usr/bin/env python3
"""S6b router-bias match (docs/S6_PLAN.md, registered 2026-11-27 before data).

  rows  OUT                 pick calibration rows (S1 full_c/d/e, text only, never in the S2/H2H panels) -> OUT/rows.json
  fit   ITER_DIR PREV OUT   read the engine's masked-pick telemetry for this iteration, compare each resident row's
                            selection frequency with its target, write OUT/s6.json = PREV deltas + update

Target for resident row r in layer L (AMENDED 2026-11-27 06:4x, before any evaluation: the first version took teacher
counts from the S1 bank, but routing frequencies differ by TV 0.4-0.66 between corpus passes, so a corpus-wide target
measures content mismatch, not pruning; that run was stopped after one fit round and discarded):
  u = the engine's UNMASKED picks (full 384-row gate, no sidecar) on the SAME calibration rows (tele_base/);
  t[r] = u[r] + sum over pruned p whose most similar resident (cosine of mean outputs, bank `osum`) is r of u[p],
normalised to the measured total picks. Update: db[r] += KAPPA * (log t[r] - log f[r]), clipped to +-CLIP per step.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import env, keepset, metrics  # noqa: E402

W = env.WORK
KAPPA, CLIP, E, TOPK = 0.02, 0.05, 384, 6
PASSES = [2, 3, 4]


def cmd_rows(out: Path):
    picks = []
    for p in ("full_c", "full_d", "full_e"):
        C = metrics.corpus(W / "s1" / f"corpus_{p}")
        n = 0
        for i, R in enumerate(C["rows"]):
            ty = np.asarray(C["types"][R["offset"]:R["offset"] + R["length"]])
            if R["length"] >= 8000 and not (ty >= 0).any():
                picks.append({"panel": p, "row": i, "offset": R["offset"], "length": R["length"]})
                n += 1
            if n == 3:
                break
    out.mkdir(parents=True, exist_ok=True)
    for k, q in enumerate(picks):
        C = metrics.corpus(W / "s1" / f"corpus_{q['panel']}")
        tok = np.asarray(C["tokens"][q["offset"]:q["offset"] + q["length"]])
        (out / f"cal{k}.txt").write_text(",".join(str(int(t)) for t in tok))
    json.dump(picks, open(out / "rows.json", "w"), indent=1)
    print(f"{len(picks)} calibration rows, {sum(q['length'] for q in picks)} tokens")


def read_tele(f: Path) -> dict:
    b = f.read_bytes(); o = 0; out = {}
    while o < len(b):
        L, cap, head = struct.unpack_from("<3i", b, o); o += 12
        ring = np.frombuffer(b, np.int32, cap * TOPK, o).reshape(cap, TOPK); o += cap * TOPK * 4
        out[L] = ring[(ring >= 0).all(1)]
    return out


def tally(d: Path) -> dict:
    counts = {}
    for f in sorted(d.glob("tele_*.bin")):
        for L, picks in read_tele(f).items():
            counts.setdefault(L, np.zeros(E)); np.add.at(counts[L], picks.ravel(), 1)
    return counts


def cmd_fit(it_dir: Path, prev: Path | None, out: Path):
    keep, _ = keepset.load(W / "thor" / "KU312" / "keepset.json")
    counts = tally(it_dir)
    base = tally(W / "s6" / "tele_base")
    db_prev = json.load(open(prev / "s6.json"))["bias_delta"] if prev else {}
    db, stats = {}, {}
    for L, c in sorted(counts.items()):
        res = np.array(sorted(keep[str(L)]))
        bank = np.load(W / "s1" / "bank" / f"L{L}.npz")
        cnt = base[L]
        mu = bank["osum"] / np.maximum(bank["n_tok"][:, None], 1)
        mu = mu / np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-12)
        t = np.zeros(E); t[res] = cnt[res]
        pruned = np.setdiff1d(np.arange(E), res)
        if pruned.size:
            near = res[np.argmax(mu[pruned] @ mu[res].T, axis=1)]
            np.add.at(t, near, cnt[pruned])
        t = t / t.sum() * c.sum()
        f = np.maximum(c, 0.5)
        step = np.zeros(E)
        step[res] = np.clip(KAPPA * (np.log(np.maximum(t[res], 0.5)) - np.log(f[res])), -CLIP, CLIP)
        d = np.array(db_prev.get(str(L), [0.0] * E)) + step
        db[str(L)] = d.tolist()
        tv = 0.5 * np.abs(c[res] / c.sum() - t[res] / t.sum()).sum()
        stats[L] = {"tv_dist": float(tv), "picks": int(c.sum()), "mean_abs_db": float(np.abs(d[res]).mean())}
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"bias_delta": db, "kappa": KAPPA, "clip": CLIP, "stats": stats}, open(out / "s6.json", "w"))
    tvs = [s["tv_dist"] for s in stats.values()]
    print(f"[s6fit] {it_dir.name}: {len(stats)} layers, routing TV distance to target mean {np.mean(tvs):.4f} max {np.max(tvs):.4f}")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "rows":
        cmd_rows(Path(a[2]))
    elif a[1] == "fit":
        cmd_fit(Path(a[2]), Path(a[3]) if a[3] != "-" else None, Path(a[4]))
    else:
        raise SystemExit(__doc__)
