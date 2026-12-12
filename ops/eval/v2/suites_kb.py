#!/usr/bin/env python3
"""PROTOCOL_V2 suite 12: KernelBench L1 continuation (the S10 items cut at 4,096 tokens). Run through staged.py.

    suites_kb.py dryrun                                  # item set, prompts, static checker; asserts
    suites_kb.py export RESULTS.jsonl --out JOBS.jsonl   # CPU, on Thor: code per arm for kb_score.py (off-Thor)

Registered (docs/eval/PROTOCOL_V2.md section 1):
  "KernelBench L1 (`ScalingIntelligence/KernelBench`), **continuation** | **84** = the S10 L2 U312 items truncated at
   4,096 | C, greedy, replay S10 argv and seqmax 65536 | KernelBench correctness + fast_1, scored on a 3090 worker | 32k"
Amendment 2026-12-10b: both arms come from this run. "capped" = its first 4,096 tokens, "full" = the whole answer.

The prompt is ops/eval/suites/code.py's KernelBenchL1 (S10's own code). Model code is never run here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from ops.eval import common as C  # noqa: E402
from ops.eval import verify as V  # noqa: E402
from ops.eval.suites.code import KernelBenchL1  # noqa: E402
from ops.eval.v2 import suites_mc as M  # noqa: E402

S10 = M.W / "eval_results/U312.l2/mlsys.kernelbench_l1.jsonl"
S10_CAP, COMMIT = 4096, "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"
IDS_SHA = "51114e2e35ff874a82d07cd2a0bd7258699f2eaf04865120c07d907f51737c86"


def s10_rows(path=S10) -> dict:
    return {r["id"]: r for r in map(json.loads, open(path)) if r["type"] == "item"}


class KernelBench(M.MCSuite):
    name, mode, c_max, seqmax = "kernelbench_l1_cont", "C", 32768, 65536
    _items = None

    def __init__(self):
        self.kb = KernelBenchL1()

    def items(self):
        if self._items is None:
            cut = {i for i, r in s10_rows().items() if r["finish_reason"] == "length"}
            self._items = [i for i in self.kb.load() if i["id"] in cut]
            got = hashlib.sha256("\n".join(sorted(i["id"] for i in self._items)).encode()).hexdigest()
            if len(self._items) != 84 or got != IDS_SHA:
                raise SystemExit(f"kernelbench: item set {len(self._items)} {got} is not the pinned 84")
        return self._items

    def messages(self, it):
        return self.kb.messages(it)

    def data_meta(self):
        head = subprocess.run(["git", "-C", str(self.kb.repo), "rev-parse", "HEAD"], capture_output=True, text=True)
        if head.stdout.strip() != COMMIT:
            raise SystemExit(f"KernelBench checkout is {head.stdout.strip()}, not {COMMIT}")
        return {"repo": "ScalingIntelligence/KernelBench", "revision": COMMIT, "licence": "MIT",
                "files": {"s10_rows": C.sha256_file(S10)}}

    def static(self, code):
        try:
            return self.kb.static(code)
        except (MemoryError, RecursionError, ValueError) as e:     # looped or binary text: Python's parser gives up
            return False, [f"parser: {type(e).__name__}"]

    def score(self, it, content):
        code = V.last_code(V.strip_think(content), ("python", "py"))
        ok, errs = self.static(code)
        return {"pass": None, "static_ok": ok, "errors": errs[:5], "parsed": "class ModelNew" in code}


SUITES = {s.name: s for s in (KernelBench(),)}


def cmd_export(a):
    from ops.eval.v2.staged import Tok
    s, tok, last = SUITES["kernelbench_l1_cont"], Tok(), {}
    its, s10 = {i["id"]: i for i in s.ordered()}, s10_rows()
    for line in open(a.results):
        r = json.loads(line)
        if r["type"] == "item":
            last[r["item_id"]] = r
    prefix, plen = 0, []
    with open(a.out, "w") as f:
        for i, r in sorted(last.items()):
            if r["outcome"] == "X":
                f.write(json.dumps({"id": i, "arm": "X", "outcome": "X"}) + "\n")
                continue
            ids = r["generated_token_ids"]
            prefix += tok.decode(ids[:S10_CAP]) == s10[i]["content"]
            if r["n_prompt_tokens"] != s10[i]["usage"]["prompt_tokens"]:
                plen.append(i)
            for arm, part in (("capped", ids[:S10_CAP]), ("full", ids)):
                code = V.last_code(V.strip_think(tok.decode(part)), ("python", "py"))
                ok, errs = s.static(code)
                f.write(json.dumps({"id": i, "arm": arm, "outcome": r["outcome"], "n": len(part), "static_ok": ok,
                                    "errors": errs[:3], "file": its[i]["file"], "code": code}) + "\n")
    print(f"{len(last)} items; first {S10_CAP} tokens decode to S10's text: {prefix}; prompt length differs: {plen}")


def cmd_dryrun():
    s = SUITES["kernelbench_l1_cont"]
    its = s.ordered()
    assert len(its) == 84 and s.data_meta()
    for it in its:
        p = s.messages(it)[-1]["content"]
        assert (s.kb.repo / it["file"]).read_text() in p and "ModelNew" in p
    gold = (s.kb.repo / "src/kernelbench/prompts/model_new_ex_add.py").read_text()
    assert s.score(its[0], f"text\n```python\n{gold}\n```")["static_ok"]
    for bad in ("", "no code", "```python\nclass ModelNew(:\n```", "```python\nx = 1\n```", "word " * 5000,
                "```python\nx = \0\n```"):
        assert not s.score(its[0], bad)["static_ok"], bad
    g = s.sampling(its[0])
    assert (g.temperature, g.top_p, g.thinking_mode, g.max_tokens) == (0.0, 1.0, "chat", 32768)
    print("kernelbench_l1_cont", len(its), "dryrun PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("dryrun")
    p = sp.add_parser("export")
    p.add_argument("results")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_dryrun() if a.cmd == "dryrun" else cmd_export(a)
