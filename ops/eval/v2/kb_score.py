#!/usr/bin/env python3
"""Score KernelBench jobs (PROTOCOL_V2 suite 12; suites_kb.py export). RUNS MODEL-WRITTEN CODE ON A GPU.

    kb_score.py score JOBS.jsonl --kb-src DIR --out F.jsonl     # on an x86 3090 worker, in a container, no network
    kb_score.py selftest --kb-src DIR                           # same host: our own code only
    kb_score.py report F.jsonl                                  # anywhere: the paired table

Standalone (stdlib; torch + ninja + nvcc on the worker). Refuses aarch64. KernelBench @ 423217d9:
eval_kernel_against_ref, 5 correctness trials, 20 timing trials, one subprocess per kernel, 900 s.
Two readings: "text" scores whatever code the answer holds (S10's rule, used for the paired contrast); "strict" also
counts outcomes L and U as wrong in the full arm (section 3.3). fast_1 = correct and faster than torch on the same GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

DRV = """import sys, json, types
sys.path.insert(0, %r)
for m in ("dotenv", "openai", "litellm"):
    try:
        __import__(m)
    except ImportError:
        s = types.ModuleType(m)
        s.load_dotenv = lambda *a, **k: None
        s.OpenAI = s.completion = None
        sys.modules[m] = s
from kernelbench.eval import eval_kernel_against_ref
r = eval_kernel_against_ref(open("ref.py").read(), open("new.py").read(), num_correct_trials=5, num_perf_trials=20,
                            measure_performance=True, backend="cuda")
print("KBRESULT", json.dumps({"compiled": r.compiled, "correctness": r.correctness, "runtime": r.runtime,
                              "ref_runtime": getattr(r, "ref_runtime", None), "metadata": str(r.metadata)[:500]}))
"""


def grade(src: Path, ref: str, code: str, timeout=900) -> dict:
    with tempfile.TemporaryDirectory(prefix="kb_") as d:
        for f, t in (("ref.py", ref), ("new.py", code), ("drv.py", DRV % str(src / "src"))):
            (Path(d) / f).write_text(t)
        p = subprocess.Popen([sys.executable, "drv.py"], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             start_new_session=True, env=os.environ | {"CUDA_VISIBLE_DEVICES": "0"})
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.communicate()
            return {"correct": False, "speedup": None, "why": "timeout"}
    m = re.search(r"KBRESULT (\{.*\})", out)
    if not m:
        return {"correct": False, "speedup": None, "why": "crash: " + err[-400:]}
    r = json.loads(m.group(1))
    sp = r["ref_runtime"] / r["runtime"] if r.get("ref_runtime") and (r.get("runtime") or 0) > 0 else None
    return {"correct": bool(r["correctness"]), "speedup": sp, "why": None if r["correctness"] else r["metadata"]}


def off_thor():
    if platform.machine() == "aarch64":
        raise SystemExit("refusing to run model-written code on Thor (PROTOCOL_V2: off-Thor)")


def cmd_score(a):
    off_thor()
    src, out = Path(a.kb_src), Path(a.out)
    done = {(r["id"], r["arm"]) for r in map(json.loads, open(out))} if out.exists() else set()
    cache = {}                      # an answer that ended before the cap has the same code in both arms
    with open(out, "a") as f:
        for j in map(json.loads, open(a.jobs)):
            if (j["id"], j["arm"]) in done:
                continue
            res = {"correct": False, "speedup": None, "why": "static"}
            if j.get("static_ok"):
                key = (j["id"], j["code"])
                res = cache[key] = cache.get(key) or grade(src, (src / j["file"]).read_text(), j["code"])
            f.write(json.dumps({k: j.get(k) for k in ("id", "arm", "outcome", "static_ok")} | res) + "\n")
            f.flush()


def report(rows) -> dict:
    by = {}
    for r in rows:
        if r["arm"] != "X":
            by.setdefault(r["id"], {})[r["arm"]] = r
    out = {"n": len(by), "excluded_X": sum(r["arm"] == "X" for r in rows)}
    for name, ok in (("correct", lambda r: r["correct"]),
                     ("fast_1", lambda r: r["correct"] and (r["speedup"] or 0) > 1)):
        c, t = ({i: bool(ok(v[arm])) for i, v in by.items()} for arm in ("capped", "full"))
        b, w = sum(t[i] and not c[i] for i in by), sum(c[i] and not t[i] for i in by)
        tail = sum(math.comb(b + w, k) for k in range(max(b, w), b + w + 1)) / 2 ** (b + w)
        out[name] = {"capped_text": sum(c.values()), "full_text": sum(t.values()), "gained": b, "lost": w,
                     "mcnemar_p": min(1.0, 2 * tail),
                     "full_strict": sum(t[i] and by[i]["full"]["outcome"] == "E" for i in by)}
    return out


def cmd_report(a):
    print(json.dumps(report([json.loads(x) for x in open(a.file)]), indent=1))


def cmd_selftest(a):
    mk = lambda i, arm, ok, sp=2.0, o="E": {"id": i, "arm": arm, "correct": ok, "speedup": sp, "outcome": o}  # noqa: E731
    r = report([mk("a", "capped", False), mk("a", "full", True), mk("b", "capped", True), mk("b", "full", True, 0.5, "L"),
                mk("c", "capped", False), mk("c", "full", True, None), {"id": "d", "arm": "X"}])
    assert r["n"] == 3 and r["excluded_X"] == 1
    assert r["correct"] == {"capped_text": 1, "full_text": 3, "gained": 2, "lost": 0, "mcnemar_p": 0.5, "full_strict": 2}
    assert r["fast_1"] == {"capped_text": 1, "full_text": 1, "gained": 1, "lost": 1, "mcnemar_p": 1.0, "full_strict": 1}
    print("report PASS")
    if a.report_only:
        return
    off_thor()
    src = Path(a.kb_src)
    ex = src / "src/kernelbench/prompts"
    ref, new = (ex / "model_ex_add.py").read_text(), (ex / "model_new_ex_add.py").read_text()
    good = grade(src, ref, new)
    assert good["correct"] and good["speedup"], good
    assert not grade(src, ref, "class ModelNew:\n    pass")["correct"]
    print("[kb_score] selftest PASS", good)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("score")
    p.add_argument("jobs")
    p.add_argument("--kb-src", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("selftest")
    p.add_argument("--kb-src")
    p.add_argument("--report-only", action="store_true")
    p = sp.add_parser("report")
    p.add_argument("file")
    a = ap.parse_args()
    {"score": cmd_score, "selftest": cmd_selftest, "report": cmd_report}[a.cmd](a)
