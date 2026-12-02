"""General guards run for EVERY mask (PLAN.md "mask-optimality gates", item 4): IFEval, tool-call parse rate
(cuda/tests/anthropic_api_test.py --only toolfmt + a 24-item OpenAI tool-call set), general knowledge
(guard.mmlu_pro in qa.py). General kl32 is a teacher-replay metric, not a served suite (README, tier 1)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys

from . import C, V, Suite, register, verdict
from .qa import HFSuite

IFEVAL_FILES = ["instructions.py", "instructions_registry.py", "instructions_util.py", "evaluation_lib.py"]
IFEVAL_RAW = "https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/"


@register
class IFEval(HFSuite):
    name, bucket, title = "guard.ifeval", "guard", "IFEval (541 verifiable instructions)"
    repo, files = "google/IFEval", ["ifeval_input_data.jsonl"]
    source = "hf:google/IFEval + google-research/instruction_following_eval checker (fetched, sha256 recorded)"
    licence = "Apache-2.0 (data and checker)"
    modules = ["langdetect", "nltk", "absl", "immutabledict"]
    needs = ["pip: langdetect nltk absl-py immutabledict (installed in .venv); nltk punkt_tab under eval_data"]
    verifier = "google-research IFEval checker: prompt-level strict = pass; instruction-level strict/loose recorded"
    n, est_tok, gen = 120, 700, C.GenConfig(max_tokens=4096, thinking_mode="chat")

    @property
    def code(self):
        return self.dir / "code"

    def fetch(self):
        import urllib.request
        super().fetch()
        pkg = self.code / "instruction_following_eval"
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").touch()
        shas = {}
        for f in IFEVAL_FILES:
            if not (pkg / f).exists():
                urllib.request.urlretrieve(IFEVAL_RAW + f, pkg / f)
            shas[f] = C.sha256_file(pkg / f)
        os.environ["NLTK_DATA"] = str(self.dir / "nltk_data")
        import nltk
        nltk.download("punkt_tab", download_dir=str(self.dir / "nltk_data"), quiet=True)
        self.mark_fetched({**self.fetch_meta(), "repo": self.repo, "checker_sha256": shas})

    def _lib(self):
        os.environ["NLTK_DATA"] = str(self.dir / "nltk_data")
        if str(self.code) not in sys.path:
            sys.path.insert(0, str(self.code))
        from instruction_following_eval import evaluation_lib
        return evaluation_lib

    def load(self):
        rows = [json.loads(l) for l in open(self.path(self.files[0]))]
        return [{**r, "id": f"ifeval-{r['key']}"} for r in rows]

    def prompt(self, it):
        return it["prompt"]

    def wrong(self, it):
        return ""

    def selftest(self, items):
        """IFEval ships no reference responses: a synthetic no-comma / lowercase item is the positive control."""
        syn = {"id": "_syn", "key": 0, "prompt": "Describe a cat in lowercase without commas.",
               "instruction_id_list": ["punctuation:no_comma", "change_case:english_lowercase"], "kwargs": [{}, {}]}
        out = [(syn, {"content": "a cat is a small furry animal that likes to sleep in the sun."}, True),
               (syn, {"content": "A cat, a small furry animal, likes to sleep."}, False)]
        return out + [(it, {"content": self.wrong(it)}, False) for it in items]

    def score(self, it, text):
        lib = self._lib()
        kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in it["kwargs"]]
        inp = lib.InputExample(key=it["key"], instruction_id_list=it["instruction_id_list"], prompt=it["prompt"], kwargs=kwargs)
        resp = V.strip_think(text)
        s = lib.test_instruction_following_strict(inp, {it["prompt"]: resp})
        l = lib.test_instruction_following_loose(inp, {it["prompt"]: resp})
        return verdict(s.follow_all_instructions, sum(s.follow_instruction_list) / len(s.follow_instruction_list),
                       strict_inst=list(s.follow_instruction_list), loose_all=l.follow_all_instructions,
                       loose_inst=list(l.follow_instruction_list), ids=it["instruction_id_list"])


@register
class ToolFmt(Suite):
    """Not an item suite: runs the H2 regression check against the live server and records its 8 checks."""
    name, bucket, title = "guard.toolfmt", "guard", "toolfmt: tool-call format under drift (anthropic_api_test --only toolfmt)"
    source, licence = "repo: cuda/tests/anthropic_api_test.py", "own"
    verifier = "8 checks (2 endpoints x chat/thinking x {tool call parsed with arguments.city, no DSML markup leak})"
    n, est_tok, gen = 8, 600, C.GenConfig(max_tokens=1024, thinking_mode="chat")
    custom = True

    def fetch(self):
        self.mark_fetched({"script_sha256": C.sha256_file(C.REPO / "cuda/tests/anthropic_api_test.py")})

    def load(self):
        return [{"id": "toolfmt"}]

    def run_live(self, url: str) -> list[dict]:
        r = subprocess.run([sys.executable, str(C.REPO / "cuda/tests/anthropic_api_test.py"), "--url", url, "--only", "toolfmt"],
                           capture_output=True, text=True, timeout=1800)
        return self.parse(r.stdout)

    @staticmethod
    def parse(stdout: str) -> list[dict]:
        out = []
        for m in re.finditer(r"^\[(PASS|FAIL)\] (.*?)(?:  (.*))?$", stdout, re.M):
            out.append({"id": m.group(2).strip(), "pass": m.group(1) == "PASS", "score": float(m.group(1) == "PASS"),
                        "detail": (m.group(3) or "")[:400]})
        return out


# ----------------------------------------------------------------------------- tool-call parse rate (OpenAI format)
def _fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS = [
    _fn("get_weather", "Current weather for a city.", {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, ["city"]),
    _fn("run_bash", "Run a shell command and return stdout.", {"command": {"type": "string"}}, ["command"]),
    _fn("read_file", "Read a text file.", {"path": {"type": "string"}, "max_lines": {"type": "integer"}}, ["path"]),
    _fn("search_web", "Web search.", {"query": {"type": "string"}, "top_k": {"type": "integer"}}, ["query"]),
    _fn("convert_currency", "Convert an amount between currencies.", {"amount": {"type": "number"}, "src": {"type": "string"},
                                                                       "dst": {"type": "string"}}, ["amount", "src", "dst"]),
    _fn("create_event", "Create a calendar event.", {"title": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"},
                                                     "attendees": {"type": "array", "items": {"type": "string"}}}, ["title", "date"]),
]
# (prompt, expected tool, {arg: expected value or regex})
TOOL_TASKS = [
    ("What's the weather in Lisbon right now?", "get_weather", {"city": r"(?i)lisbon"}),
    ("Is it raining in Osaka? Use Fahrenheit.", "get_weather", {"city": r"(?i)osaka", "unit": "f"}),
    ("List the files in /tmp, including hidden ones.", "run_bash", {"command": r"ls\b.*-\w*a"}),
    ("How much disk space is free on the root filesystem?", "run_bash", {"command": r"\bdf\b"}),
    ("Show me the first 20 lines of /etc/hosts.", "read_file", {"path": "/etc/hosts", "max_lines": 20}),
    ("Open README.md in the current directory.", "read_file", {"path": r"README\.md$"}),
    ("Search the web for the latest Rust stable release notes.", "search_web", {"query": r"(?i)rust"}),
    ("Find 3 articles about the Jetson Thor memory bandwidth.", "search_web", {"query": r"(?i)thor", "top_k": 3}),
    ("Convert 250 euros to Japanese yen.", "convert_currency", {"amount": 250, "src": r"(?i)^eur", "dst": r"(?i)^(jpy|yen)"}),
    ("How many US dollars is 1,000 Swiss francs?", "convert_currency", {"amount": 1000, "src": r"(?i)^chf", "dst": r"(?i)^usd"}),
    ("Book 'Design review' on 2026-11-12 with ana@example.com and li@example.com.", "create_event",
     {"title": r"(?i)design review", "date": "2026-11-12", "attendees": r"ana@example\.com"}),
    ("Put 'Dentist' in my calendar for 2026-12-03.", "create_event", {"title": r"(?i)dentist", "date": "2026-12-03"}),
]

# a correct call per task (dry-run positive control)
GOLD_ARGS = [{"city": "Lisbon"}, {"city": "Osaka", "unit": "f"}, {"command": "ls -la /tmp"}, {"command": "df -h /"},
             {"path": "/etc/hosts", "max_lines": 20}, {"path": "README.md"}, {"query": "Rust stable release notes"},
             {"query": "Jetson Thor memory bandwidth", "top_k": 3}, {"amount": 250, "src": "EUR", "dst": "JPY"},
             {"amount": 1000, "src": "CHF", "dst": "USD"},
             {"title": "Design review", "date": "2026-11-12", "attendees": ["ana@example.com", "li@example.com"]},
             {"title": "Dentist", "date": "2026-12-03"}]
assert len(GOLD_ARGS) == len(TOOL_TASKS)


@register
class ToolCallParse(Suite):
    name, bucket, title = "guard.toolcall_parse", "guard", "Tool-call parse rate (OpenAI tools, chat + thinking)"
    source, licence = "built-in: 12 tasks x {chat, thinking} over 6 tool schemas", "own"
    verifier = ("pass = finish_reason tool_calls, arguments parse as JSON, right tool, expected args; parse_ok recorded "
                "separately (the H2 parse-failure rate)")
    n, est_tok, gen = 0, 500, C.GenConfig(max_tokens=2048, thinking_mode="chat")

    def fetch(self):
        self.mark_fetched({"builtin_sha": hashlib.sha256(json.dumps([TOOLS, TOOL_TASKS]).encode()).hexdigest()})

    def load(self):
        return [{"id": f"tc{i:02d}-{mode}", "k": i, "mode": mode} for i in range(len(TOOL_TASKS)) for mode in ("chat", "thinking")]

    def gen_for(self, it):
        return C.GenConfig(max_tokens=2048 if it["mode"] == "chat" else 4096, thinking_mode=it["mode"],
                           reasoning_effort="low" if it["mode"] == "thinking" else None)

    def prompt(self, it):
        return TOOL_TASKS[it["k"]][0] + " Use the appropriate tool."

    def tools_schema(self, it):
        return TOOLS

    def gold_msg(self, it):
        _, tool, _ = TOOL_TASKS[it["k"]]
        return {"content": "", "tool_calls": [{"id": "call_0", "type": "function",
                                                "function": {"name": tool, "arguments": json.dumps(GOLD_ARGS[it["k"]])}}]}

    def score_msg(self, it, msg, finish=None):
        _, tool, exp = TOOL_TASKS[it["k"]]
        tcs = msg.get("tool_calls") or []
        content = msg.get("content") or ""
        leak = "DSML" in content or "<parameter" in content or "<invoke" in content
        if not tcs:
            return verdict(False, parse_ok=False, markup_leak=leak, finish=finish)
        f = tcs[0].get("function", {})
        try:
            args = json.loads(f.get("arguments") or "{}")
            parse_ok = isinstance(args, dict)
        except ValueError:
            args, parse_ok = {}, False
        ok = parse_ok and f.get("name") == tool
        bad = []
        for k, v in exp.items():
            a = args.get(k)
            if isinstance(v, str) and any(c in v for c in "()\\^$[]*+?|"):
                hit = re.search(v, json.dumps(a) if isinstance(a, list) else str(a or ""))
            else:
                hit = (a == v) or (isinstance(v, (int, float)) and isinstance(a, (int, float)) and abs(a - v) < 1e-9)
            if not hit:
                bad.append(k)
        return verdict(ok and not bad and not leak, parse_ok=parse_ok, tool_ok=f.get("name") == tool, bad_args=bad,
                       markup_leak=leak, finish=finish)

    def score(self, it, text):
        return self.score_msg(it, {"content": text})
