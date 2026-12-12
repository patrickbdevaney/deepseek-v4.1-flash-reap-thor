#!/usr/bin/env python3
"""Lever A1 gate: CPU steps around the GPU re-run (registered in docs/SPRINT_LOG.md; see ops/loopguard/gate.sh).

  gate_check.py controls REPLAY_JSON OUT_JSON      pick the control items (non-fired, baseline file order)
  gate_check.py ctrl CTRL_DIR BASE_DIR CONTROLS_JSON PROXY_LOG   control verdict (exact reproduction + no fire)
  gate_check.py report ARM_DIR BASE_DIR REPLAY_JSON PROXY_LOG OUT_MD   merged arm vs baseline, verdict
  gate_check.py selftest

Merged arm = re-run rows (ARM_DIR) for the items where the frozen detector fired on the baseline output, baseline
rows for every other item (greedy decoding is deterministic and the proxy never alters a generation it does not
fire on: the control step checks both on real items before any arm data exists).
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ops.eval.l2_loops import repetitive  # noqa: E402

PRIMARY = "gamedev.humanevalpack_rust"
SECONDARY = ["gamedev.humanevalpack_cpp", "mlsys.kernelbench_l1", "quantum.qiskit_he", "quantum.qiskit_he_hard",
             "rtl.rtllm", "rtl.verilogeval_v2", "quant.financereasoning_pot"]
GATE_SUITES = [PRIMARY] + SECONDARY
CONTROLS = {PRIMARY: 10, "rtl.verilogeval_v2": 5, "quantum.qiskit_he": 5}


def items(p: Path) -> dict:
    """Items after the last header (rescored file preferred for pass/fail when it exists)."""
    out = {}
    if not p.exists():
        return out
    for line in open(p):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("type") == "header":
            out = {}
        elif r.get("type") == "item" and "id" in r:
            out[r["id"]] = r
    rp = p.with_suffix(".rescored.jsonl")
    if rp.exists():
        for i, r in items_plain(rp).items():
            if i in out and "result" in r:
                out[i] = out[i] | {"result": r["result"]}
    return out


def items_plain(p: Path) -> dict:
    out = {}
    for line in open(p):
        if line.strip():
            r = json.loads(line)
            if r.get("type") == "header":
                out = {}
            elif r.get("type") == "item" and "id" in r:
                out[r["id"]] = r
    return out


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def is_loop(r) -> bool:
    return r.get("finish_reason") == "length" and repetitive(r.get("content"))


def controls(replay_json: Path, out: Path):
    rep = json.loads(Path(replay_json).read_text())["rows"]
    sel = {}
    for s, k in CONTROLS.items():
        rows = rep[s]["rows"]                       # baseline file order
        sel[s] = [r["id"] for r in rows if not r["fire"]][:k]
    out.write_text(json.dumps({"fired": sel}, indent=1))
    print(json.dumps(sel))


def proxy_log(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()] if Path(p).exists() else []


def ctrl(ctrl_dir: Path, base_dir: Path, controls_json: Path, log: Path) -> dict:
    sel = json.loads(Path(controls_json).read_text())["fired"]
    out, ok = {}, True
    for s, ids in sel.items():
        a, b = items(ctrl_dir / f"{s}.jsonl"), items(base_dir / f"{s}.jsonl")
        bad = [i for i in ids if i not in a or any(a[i].get(k) != b[i].get(k)
                                                   for k in ("content", "tool_calls", "finish_reason"))]
        out[s] = {"n": len(ids), "n_ran": sum(i in a for i in ids), "n_bad": len(bad), "bad": bad[:10]}
        ok &= not bad and len(ids) > 0
    lg = proxy_log(log)
    fired = sum(1 for r in lg if r.get("fired"))
    out["proxy_log"] = {"requests": len(lg), "fired": fired}
    ok &= fired == 0 and len(lg) >= sum(len(v) for v in sel.values())
    out["pass"] = bool(ok)
    return out


def report(arm_dir: Path, base_dir: Path, replay_json: Path, log: Path, out_md: Path) -> dict:
    R = json.loads(Path(replay_json).read_text())
    rep = R["rows"]
    res = {}
    lg = proxy_log(log)
    for s in GATE_SUITES:
        base = items(base_dir / f"{s}.jsonl")
        arm = items(arm_dir / f"{s}.jsonl")
        fired = [r["id"] for r in rep[s]["rows"] if r["fire"]]
        missing = [i for i in fired if i not in arm]
        merged = {i: (arm[i] if i in fired else r) for i, r in base.items()}
        ids = [i for i in base if base[i]["result"].get("pass") is not None
               and merged[i]["result"].get("pass") is not None]
        pa = {i: bool(merged[i]["result"]["pass"]) for i in ids}
        pb = {i: bool(base[i]["result"]["pass"]) for i in ids}
        b = sum(1 for i in ids if pa[i] and not pb[i])           # arm-only passes
        c = sum(1 for i in ids if pb[i] and not pa[i])           # baseline-only passes
        res[s] = {"n": len(base), "n_fired": len(fired), "n_fired_missing": len(missing), "paired": len(ids),
                  "pass_base": sum(pb.values()), "pass_arm": sum(pa.values()),
                  "loops_base": sum(is_loop(r) for r in base.values()),
                  "loops_arm": sum(is_loop(r) for r in merged.values()),
                  "trunc_base": sum(r.get("finish_reason") == "length" for r in base.values()),
                  "trunc_arm": sum(r.get("finish_reason") == "length" for r in merged.values()),
                  "arm_only": b, "base_only": c, "mcnemar_p": round(mcnemar_exact(b, c), 5),
                  "pending_arm": sum(1 for i in fired if i in arm and arm[i]["result"].get("pass") is None)}
    pr = res[PRIMARY]
    sec_bad = [s for s in SECONDARY if res[s]["base_only"] > res[s]["arm_only"] and res[s]["mcnemar_p"] < 0.05]
    incomplete = [s for s in GATE_SUITES if res[s]["n_fired_missing"] or res[s]["pending_arm"]]
    v = {"P1_loops_halved": pr["loops_arm"] * 2 <= pr["loops_base"],
         "P2_pass_not_lower": pr["pass_arm"] >= pr["pass_base"],
         "S1_no_significant_drop": not sec_bad,
         "complete": not incomplete}
    v["verdict"] = "PASS" if all(v.values()) else ("INCOMPLETE" if not v["complete"] else "FAIL")
    v["pass_at_1_improved_significant"] = pr["arm_only"] > pr["base_only"] and pr["mcnemar_p"] < 0.05
    fp = R["summary"]
    fin = sum(x["n_fin_pass"] + x["n_fin_fail"] for x in fp.values())
    fpn = sum(x["fire_fin_pass"] + x["fire_fin_fail"] for x in fp.values())
    redraws = [r for r in lg if r.get("fired")]
    out = {"per_suite": res, "verdict": v, "secondary_significant_drops": sec_bad, "incomplete": incomplete,
           "detector_fp": {"self_finished_rows": fin, "fired_on_them": fpn, "rate": round(fpn / max(fin, 1), 4)},
           "proxy": {"requests": len(lg), "fired": len(redraws),
                     "redraws_total": sum(len(r.get("redraws") or []) for r in redraws),
                     "cap_hits": sum(1 for r in redraws if any("action" in x for x in r.get("redraws") or []))}}
    L = ["# A1 gate result (loop detect + redraw, U312g + loopguard vs cached U312g)", "",
         f"Verdict: **{v['verdict']}** {json.dumps(v)}", "",
         "| suite | n | fired (re-run) | pass base | pass arm | arm-only | base-only | McNemar p | loops base | loops arm | trunc base | trunc arm |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, x in res.items():
        L.append(f"| {s}{' (primary)' if s == PRIMARY else ''} | {x['n']} | {x['n_fired']} | {x['pass_base']} | "
                 f"{x['pass_arm']} | {x['arm_only']} | {x['base_only']} | {x['mcnemar_p']} | {x['loops_base']} | "
                 f"{x['loops_arm']} | {x['trunc_base']} | {x['trunc_arm']} |")
    L += ["", f"Detector false positives (frozen config, U312g replay, all completed L2 suites): {fpn}/{fin} self-finished "
          f"rows = {out['detector_fp']['rate']}.", f"Proxy: {json.dumps(out['proxy'])}.", ""]
    Path(out_md).write_text("\n".join(L))
    return out


def selftest():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "base").mkdir()
        (td / "arm").mkdir()
        loop = "x\n" + "What about the same line again ok.\n" * 40
        for s in GATE_SUITES:
            rows = [{"type": "header"}]
            rows += [{"type": "item", "id": f"i{k}", "finish_reason": "length" if k < 4 else "stop",
                      "content": loop if k < 4 else "fine", "result": {"pass": k >= 6}} for k in range(10)]
            (td / "base" / f"{s}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            arm = [{"type": "header"}] + [{"type": "item", "id": f"i{k}", "finish_reason": "stop", "content": "ok",
                                           "result": {"pass": k in (0, 1)}} for k in range(4)]
            (td / "arm" / f"{s}.jsonl").write_text("\n".join(json.dumps(r) for r in arm))
        rep = {"rows": {s: {"rows": [{"id": f"i{k}", "fire": {"rule": "R1"} if k < 4 else None} for k in range(10)]}
                        for s in GATE_SUITES},
               "summary": {s: {"n_fin_pass": 4, "n_fin_fail": 2, "fire_fin_pass": 0, "fire_fin_fail": 0}
                           for s in GATE_SUITES}}
        (td / "rep.json").write_text(json.dumps(rep))
        o = report(td / "arm", td / "base", td / "rep.json", td / "nolog.jsonl", td / "r.md")
        p = o["per_suite"][PRIMARY]
        assert p["loops_base"] == 4 and p["loops_arm"] == 0 and p["pass_base"] == 4 and p["pass_arm"] == 6, p
        assert p["arm_only"] == 2 and p["base_only"] == 0 and o["verdict"]["verdict"] == "PASS", o["verdict"]
        assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-9 and mcnemar_exact(3, 3) == 1.0
        controls(td / "rep.json", td / "c.json")
        c = json.loads((td / "c.json").read_text())["fired"]
        assert c[PRIMARY] == [f"i{k}" for k in range(4, 10)], c
        (td / "ctrl").mkdir()
        for s in CONTROLS:
            (td / "ctrl" / f"{s}.jsonl").write_text((td / "base" / f"{s}.jsonl").read_text())
        (td / "log.jsonl").write_text("\n".join(json.dumps({"fired": False}) for _ in range(20)))
        cc = ctrl(td / "ctrl", td / "base", td / "c.json", td / "log.jsonl")
        assert cc["pass"], cc
        (td / "log.jsonl").write_text(json.dumps({"fired": True}) + "\n" + "\n".join(json.dumps({"fired": False}) for _ in range(20)))
        assert not ctrl(td / "ctrl", td / "base", td / "c.json", td / "log.jsonl")["pass"]
    print("gate_check selftest PASS")


def main():
    cmd = sys.argv[1]
    a = [Path(x) for x in sys.argv[2:]]
    if cmd == "controls":
        controls(*a)
    elif cmd == "ctrl":
        print(json.dumps(ctrl(*a), indent=1))
    elif cmd == "report":
        print(json.dumps(report(*a), indent=1))
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
