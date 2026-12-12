"""Lever 3 gate plumbing checks (registered SPRINT_LOG 2026-12-07 tick 172, before any gate data). CPU only.

  p12 NOOP_METRICS CAND_METRICS CTRL_METRICS ROWS   P1: noop arm == control bit for bit on every array of every row;
                                                    P2: candidate kl32 != control on >= 1 row (the gains file loaded)
  p3  NEW_DIR REF_DIR                               server equivalence: rtl.rtllm + guard.ifeval items (content,
                                                    tool_calls, finish_reason) and guard.toolfmt (result.pass/detail)
                                                    equal the cached U312g.l2 rows with the same id
  selftest
Prints one JSON line with "pass"; exit 0 iff pass.
"""
import json, sys, tempfile
from pathlib import Path

import numpy as np


def p12(noop: Path, cand: Path, ctrl: Path, rows: list[int]) -> dict:
    out = {"rows": rows, "p1": {}, "p2": {}}
    for r in rows:
        f = f"r{r:05d}.npz"
        c = np.load(ctrl / f)
        n = np.load(noop / f)
        out["p1"][r] = sorted(n.files) == sorted(c.files) and all(np.array_equal(n[k], c[k]) for k in c.files)
        d = np.load(cand / f)
        out["p2"][r] = {"kl32_differs": not np.array_equal(d["kl32"], c["kl32"]),
                        "mean_kl32_cand": float(d["kl32"].mean()), "mean_kl32_ctrl": float(c["kl32"].mean())}
    out["P1"] = all(out["p1"].values())
    out["P2"] = any(v["kl32_differs"] for v in out["p2"].values())
    out["pass"] = out["P1"] and out["P2"]
    return out


def items(p: Path) -> dict:
    return {d["id"]: d for d in map(json.loads, open(p)) if d.get("type") == "item"}


def p3(new: Path, ref: Path) -> dict:
    out = {}
    for s, keys in (("rtl.rtllm", ("content", "tool_calls", "finish_reason")),
                    ("guard.ifeval", ("content", "tool_calls", "finish_reason")),
                    ("guard.toolfmt", None)):
        a, b = items(new / f"{s}.jsonl"), items(ref / f"{s}.jsonl")
        bad = []
        for i, x in a.items():
            y = b.get(i)
            if y is None:
                bad.append([i, "missing in ref"]); continue
            if keys is None:
                same = x["result"].get("pass") == y["result"].get("pass") and x["result"].get("detail") == y["result"].get("detail")
            else:
                same = all(x.get(k) == y.get(k) for k in keys)
            if not same:
                bad.append([i, "differs"])
        out[s] = {"n": len(a), "n_bad": len(bad), "bad": bad[:10]}
    out["pass"] = all(v["n"] > 0 and v["n_bad"] == 0 for v in out.values())
    return out


def selftest() -> None:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for arm in ("ctrl", "noop", "cand"):
            (td / arm).mkdir()
        for r in (10, 13):
            z = {"kl32": np.arange(4, dtype=np.float32) + r, "top1": np.arange(4, dtype=np.int32), "nll": np.ones(4, np.float32)}
            np.savez(td / "ctrl" / f"r{r:05d}.npz", **z)
            np.savez(td / "noop" / f"r{r:05d}.npz", **z)
            z2 = dict(z, kl32=z["kl32"] * (1.0 if r == 10 else 0.9))
            np.savez(td / "cand" / f"r{r:05d}.npz", **z2)
        o = p12(td / "noop", td / "cand", td / "ctrl", [10, 13]); assert o["pass"], o
        o = p12(td / "noop", td / "ctrl", td / "ctrl", [10, 13]); assert o["P1"] and not o["P2"], o
        o = p12(td / "cand", td / "cand", td / "ctrl", [10, 13]); assert not o["P1"], o
        for arm in ("new", "ref"):
            (td / arm).mkdir()
            for s in ("rtl.rtllm", "guard.ifeval"):
                with open(td / arm / f"{s}.jsonl", "w") as f:
                    f.write(json.dumps({"type": "header"}) + "\n")
                    for i in range(3):
                        f.write(json.dumps({"type": "item", "id": f"x{i}", "content": f"c{i}", "tool_calls": None, "finish_reason": "stop"}) + "\n")
            with open(td / arm / "guard.toolfmt.jsonl", "w") as f:
                f.write(json.dumps({"type": "item", "id": "t0", "result": {"pass": True, "detail": "ok"}}) + "\n")
        assert p3(td / "new", td / "ref")["pass"]
        with open(td / "new" / "guard.ifeval.jsonl", "a") as f:
            f.write(json.dumps({"type": "item", "id": "x1", "content": "other", "tool_calls": None, "finish_reason": "stop"}) + "\n")
        o = p3(td / "new", td / "ref"); assert not o["pass"] and o["guard.ifeval"]["n_bad"] == 1, o
    print("selftest PASS")


def main() -> int:
    c = sys.argv[1]
    if c == "selftest":
        selftest(); return 0
    if c == "p12":
        o = p12(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), [int(x) for x in sys.argv[5].split(",")])
    elif c == "p3":
        o = p3(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(f"unknown command {c}")
    print(json.dumps(o))
    return 0 if o["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
