#!/usr/bin/env python3
"""Score LiveCodeBench answers (PROTOCOL_V2 suite 4) with the official lcb_runner checker. RUNS MODEL-WRITTEN CODE.

    lcb_score.py score RESULTS.jsonl --tests test6.jsonl --lcb-src DIR --out F.jsonl [--jobs 8]
    lcb_score.py selftest --tests test6.jsonl --lcb-src DIR       # our own code only, no model output

Standalone (numpy + tqdm, no repo imports) so it can be copied to the scoring host. `score` belongs on an x86 worker in
a container with no network (PROTOCOL_V2 section 1: "CPU sandbox, off-Thor"); it refuses to start on aarch64.
Checker = LiveCodeBench @ 28fef95e, evaluate_generations_by_problem, timeout 6 s per test (upstream default). An item
passes iff every public and private test passes. Upstream unpickles the private tests; here the unpickler refuses
every class, so the dataset file can't run code.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import pickle
import platform
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

TIMEOUT = 6


class NoClasses(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def tests_of(row) -> list[dict]:
    pub, prv = json.loads(row["public_test_cases"]), row["private_test_cases"]
    try:
        prv = json.loads(prv)
    except ValueError:
        prv = json.loads(NoClasses(io.BytesIO(zlib.decompress(base64.b64decode(prv)))).load())
    return pub + prv


def sample_of(row) -> dict:
    t = tests_of(row)
    return {"input_output": json.dumps({"inputs": [x["input"] for x in t], "outputs": [x["output"] for x in t],
                                        "fn_name": json.loads(row["metadata"]).get("func_name")})}


def grade(job):
    key, code, sample = job
    if not code.strip():
        return key, False, {"error_message": "no code block"}, 0
    from lcb_runner.evaluation.compute_code_generation_metrics import evaluate_generations_by_problem as ev
    res, meta = ev(([code], sample, False, TIMEOUT))
    return key, all(r > 0 for r in res[0]) and bool(res[0]), meta[0], len(res[0])


def rows_of(path) -> dict:
    return {r["question_id"]: r for r in map(json.loads, open(path))}


def cmd_score(a):
    if platform.machine() == "aarch64":
        raise SystemExit("refusing to run model-written code on Thor (PROTOCOL_V2: off-Thor)")
    rows, last = rows_of(a.tests), {}
    for line in open(a.results):
        r = json.loads(line)
        if r.get("type") == "item":
            last[(r["item_id"], r["sample"])] = r
    # L and U are wrong by section 3.3 whatever the text holds; X is excluded and listed
    jobs = [(k, (r["result"] or {}).get("code") or "" if r["outcome"] == "E" else "", sample_of(rows[k[0]]))
            for k, r in sorted(last.items()) if r["outcome"] != "X"]
    n = 0
    with open(a.out, "w") as f, ProcessPoolExecutor(a.jobs) as ex:
        for key, ok, meta, ran in ex.map(grade, jobs):
            n += ok
            f.write(json.dumps({"item_id": key[0], "sample": key[1], "pass": ok, "outcome": last[key]["outcome"],
                                "tests_run": ran, "why": meta.get("error_message")}) + "\n")
    print(f"{n}/{len(jobs)} pass; X excluded: {[k[0] for k, r in last.items() if r['outcome'] == 'X']}")


def cmd_selftest(a):
    rows = rows_of(a.tests)
    kinds = {"stdin": 0, "functional": 0}
    for r in rows.values():
        for k in {t["testtype"] for t in tests_of(r)}:
            kinds[k] += 1
        assert bool(json.loads(r["metadata"]).get("func_name")) == bool(r["starter_code"]), r["question_id"]
    print("every row decodes:", len(rows), kinds)
    mk = lambda fn, i, o: {"input_output": json.dumps({"inputs": i, "outputs": o, "fn_name": fn})}  # noqa: E731
    std, fn = mk(None, ["1 2\n", "5 6\n"], ["3\n", "11\n"]), mk("add", ["1\n2", "5\n6"], ["3", "11"])
    main = "def main():\n    a, b = map(int, input().split())\n    print(a + b)\n"
    for what, code, s, want in [
            ("stdin", main + "main()", std, True), ("stdin __main__", main + "if __name__ == '__main__':\n    main()", std, True),
            ("wrong on test 2", "a, b = map(int, input().split())\nprint(3)", std, False),
            ("crash", "raise ValueError", std, False), ("syntax", "def (", std, False),
            ("method", "class Solution:\n    def add(self, a, b):\n        return a + b", fn, True),
            ("method wrong", "class Solution:\n    def add(self, a, b):\n        return 3", fn, False),
            ("time limit", "while True: pass", std, False), ("no code", "", std, False)]:
        got = grade((what, code, s))
        assert got[1] is want, (what, got)
    # a real row: its own expected outputs, replayed by position, must pass; one changed output must not
    for r in [next(x for x in rows.values() if not x["starter_code"])]:
        io_ = json.loads(sample_of(r)["input_output"])
        table = dict(zip(io_["inputs"], io_["outputs"]))
        code = f"import sys\nT = {table!r}\nprint(T[sys.stdin.read()])"
        assert grade(("replay", code, sample_of(r)))[1], "real row replay"
        k = list(table)[-1]
        table[k] += "x"
        assert not grade(("replay-bad", f"import sys\nT = {table!r}\nprint(T[sys.stdin.read()])", sample_of(r)))[1]
    print("[lcb_score] selftest PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("score", "selftest"):
        p = sp.add_parser(c)
        p.add_argument("--tests", required=True)
        p.add_argument("--lcb-src", required=True)
    p = sp.choices["score"]
    p.add_argument("results")
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    sys.path.insert(0, a.lcb_src)
    {"score": cmd_score, "selftest": cmd_selftest}[a.cmd](a)
