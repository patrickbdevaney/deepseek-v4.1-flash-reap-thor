#!/usr/bin/env python3
"""PROTOCOL_V2 suite 6: BFCL v4, AST categories, native tool calls. Run through staged.py.

    suites_tools.py dryrun          # gold + wrong calls through the official checker; asserts

Registered (docs/eval/PROTOCOL_V2.md section 1):
  "BFCL v4 (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`) | **150** = simple 40 + multiple 40 + parallel 30 +
   live 40, seeded | T, native tools | BFCL AST checker (FC mode) | 32k"

Data and checker: ShishirPatil/gorilla @ 6ea57973 (the v4 files; hashes in SHA256SUMS). The tool schemas
(`convert_to_tool`), the "Python 3 syntax" hint, the output-format check and `ast_checker` are upstream's own code,
loaded from the pinned checkout. Only its model table is stubbed: underscore_to_dot = True, as for every OpenAI-style FC
model ("." in a function name is sent as "_").

Choices where the registered text is silent (fixed before any eval data; PROTOCOL_V2 amendment 2026-12-10):
  * "simple" = simple_python. "live" = live_simple + live_multiple pooled, so the 40 split roughly 1:4 by size.
  * Sample per group = random.Random(f"20261206/bfcl_v4/{group}").sample(sorted ids, n).
  * The calls scored are the server's parsed `tool_calls`. An answer with no call fails (upstream: decoder failure).
"""
from __future__ import annotations

import ast
import copy
import importlib
import json
import random
import re
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from ops.eval import common as C  # noqa: E402
from ops.eval.v2 import suites_mc as M  # noqa: E402

COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
SRC = M.W / "eval_v2/ref/bfcl_src/berkeley-function-call-leaderboard/bfcl_eval"
HINT = " Note that the provided function is in Python 3 syntax."


def upstream():
    """bfcl_eval's checker and schema converter, without importing its model handlers (and their SDKs)."""
    head = (SRC.parents[1] / ".git/HEAD").read_text().strip()
    if head != COMMIT:
        raise SystemExit(f"bfcl checkout is {head}, not {COMMIT}")
    pkg = types.ModuleType("bfcl_eval")
    pkg.__path__ = [str(SRC)]
    cfg = types.ModuleType("bfcl_eval.constants.model_config")
    cfg.MODEL_CONFIG_MAPPING = {"u312": types.SimpleNamespace(underscore_to_dot=True)}
    sys.modules |= {"bfcl_eval": pkg, "bfcl_eval.constants.model_config": cfg}
    enums = importlib.import_module("bfcl_eval.constants.enums")
    tm = importlib.import_module("bfcl_eval.constants.type_mappings")
    ck = importlib.import_module("bfcl_eval.eval_checker.ast_eval.ast_checker")
    ns = {"copy": copy, "re": re, "ModelStyle": enums.ModelStyle, "GORILLA_TO_OPENAPI": tm.GORILLA_TO_OPENAPI}
    for f, want in (("model_handler/utils.py", {"_cast_to_openai_type", "convert_to_tool"}),
                    ("utils.py", {"is_function_calling_format_output"})):
        tree = ast.parse((SRC / f).read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want]
        assert {n.name for n in tree.body} == want, f
        exec(compile(tree, f, "exec"), ns)
    return types.SimpleNamespace(
        tools=lambda fns: ns["convert_to_tool"](fns, tm.GORILLA_TO_OPENAPI, enums.ModelStyle.OPENAI_COMPLETIONS),
        fmt_ok=ns["is_function_calling_format_output"],
        check=lambda fns, out, gold, cat: ck.ast_checker(fns, out, gold, enums.Language.PYTHON, cat, "u312"))


class BFCL(M.MCSuite):
    name, c_max, tool_suite = "bfcl_v4", 32768, True
    dir = M.DATA / "bfcl_v4" / f"gh_{COMMIT}"
    groups = {"simple": (["simple_python"], 40), "multiple": (["multiple"], 40), "parallel": (["parallel"], 30),
              "live": (["live_simple", "live_multiple"], 40)}
    _items = _up = None

    @property
    def up(self):
        if self._up is None:
            self._up = upstream()
        return self._up

    def data_meta(self):
        want = dict(reversed(x.split()) for x in (self.dir / "SHA256SUMS").read_text().splitlines())
        got = {f: C.sha256_file(self.dir / f) for f in want}
        if got != want:
            raise SystemExit("bfcl_v4: data hash mismatch")
        return {"repo": "ShishirPatil/gorilla", "revision": COMMIT, "licence": "apache-2.0", "files": got}

    def items(self):
        if self._items is None:
            J = lambda f: {r["id"]: r for r in map(json.loads, open(self.dir / f, encoding="utf-8"))}  # noqa: E731
            out = []
            for g, (cats, n) in self.groups.items():
                rows, gold = {}, {}
                for c in cats:
                    rows |= {i: r | {"category": c} for i, r in J(f"BFCL_v4_{c}.json").items()}
                    gold |= J(f"possible_answer/BFCL_v4_{c}.json")
                assert rows.keys() == gold.keys(), g
                for i in random.Random(f"{M.SEED}/{self.name}/{g}").sample(sorted(rows), n):
                    r = rows[i]
                    assert len(r["question"]) == 1, i
                    out.append({"id": i, "group": g, "category": r["category"], "messages": r["question"][0],
                                "function": r["function"], "gold": gold[i]["ground_truth"]})
            self._items = out
        return self._items

    def messages(self, it):
        return it["messages"]

    def tools(self, it):
        fns = copy.deepcopy(it["function"])
        for f in fns:
            f["description"] += HINT
        return self.up.tools(fns)

    def score(self, it, content, tool_calls=None):
        res = {"pass": False, "group": it["group"], "category": it["category"], "parsed": bool(tool_calls),
               "n_calls": len(tool_calls or []), "error_type": None}
        try:
            out = [{c["function"]["name"]: json.loads(c["function"]["arguments"])} for c in tool_calls or []]
        except (KeyError, TypeError, ValueError, RecursionError):
            return res | {"error_type": "ast_decoder:decoder_failed"}
        if not out:
            return res | {"error_type": "no_call"}
        if not self.up.fmt_ok(out):
            return res | {"error_type": "ast_decoder:decoder_wrong_output_format"}
        try:
            r = self.up.check(it["function"], out, it["gold"], it["category"])
        except Exception as e:      # the checker assumes argument shapes it doesn't verify (e.g. a string in a dict list)
            return res | {"error_type": f"checker_crash:{type(e).__name__}: {str(e)[:120]}"}
        return res | {"pass": bool(r["valid"]), "error_type": None if r["valid"] else r["error_type"]}


SUITES = {s.name: s for s in (BFCL(),)}


def gold_calls(it):
    """A correct answer built from the possible answers: the first allowed value of every parameter."""
    def val(v):
        if isinstance(v, dict):
            return {k: val(pick(x)) for k, x in v.items() if pick(x) != ""}
        return [val(x) for x in v] if isinstance(v, list) else v

    def pick(opts):
        return next((o for o in opts if o != ""), "") if isinstance(opts, list) else opts
    calls = []
    for g in it["gold"]:
        (name, args), = g.items()
        a = {k: val(pick(v)) for k, v in args.items() if pick(v) != "" or "" not in v}
        calls.append({"type": "function", "function": {"name": name.replace(".", "_"), "arguments": json.dumps(a)}})
    return calls


def cmd_dryrun():
    s = SUITES["bfcl_v4"]
    its = s.ordered()
    assert len(its) == len({i["id"] for i in its}) == 150 and s.data_meta()["files"]
    miss, n_bad = [], 0
    for it in its:
        names = [t["function"]["name"] for t in s.tools(it)]
        assert names and all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", n) for n in names), (it["id"], names)
        assert "Python 3 syntax" in s.tools(it)[0]["function"]["description"] and HINT not in str(it["function"])
        assert all(m["role"] in ("system", "user") for m in it["messages"]), it["id"]
        g = gold_calls(it)
        assert all(c["function"]["name"] in names for c in g), it["id"]
        r = s.score(it, "", g)
        if not r["pass"]:
            miss.append((it["id"], r["error_type"]))
        assert s.score(it, "text", None)["error_type"] == "no_call"
        assert not s.score(it, "", g + g[:1])["pass"], it["id"]
        wrong = copy.deepcopy(g)
        wrong[0]["function"]["name"] += "_x"
        assert not s.score(it, "", wrong)["pass"], it["id"]
        bad = copy.deepcopy(g)
        bad[0]["function"]["arguments"] = "{"
        n_bad += s.score(it, "", bad)["error_type"] == "ast_decoder:decoder_failed"
    assert n_bad == 150
    print("bfcl_v4", len(its), {c: sum(i["category"] == c for i in its) for c in sorted({i["category"] for i in its})},
          "gold calls that do not pass:", miss)
    assert len(miss) <= 3


if __name__ == "__main__":
    cmd_dryrun()
