#!/usr/bin/env python3
"""PROTOCOL_V2 text suites: AIME 2025 (#3), LiveCodeBench (#4), IFBench (#5),
AA-LCR v1.1 (#10) and OpenAI-MRCR 8-needle (#11). Run through staged.py.

    suites_text.py build-index      # once, CPU: MRCR token counts (our tokenizer) -> $V41_WORK/eval_v2/mrcr_index.json
    suites_text.py dryrun           # gold + adversarial answers through the scorers; asserts

Registered (docs/eval/PROTOCOL_V2.md section 1):
  "AIME 2025 (`MathArena/aime_2025`) | **30 x 2 samples** | T | `\\boxed{}` integer + math-verify | 96k"
  "LiveCodeBench (`livecodebench/code_generation_lite`, release_v6, window 2025-02-01..2025-05-01) | **60**, seeded
   random within window | T | official LCB execution (CPU sandbox, off-Thor) | 96k"
  "IFBench (`allenai/IFBench_test`) | **294** (AA's single-turn set) | T | official
   IFBench verifier, prompt-level **loose** (AA) and strict | 32k"
  "AA-LCR v1.1 (`ArtificialAnalysis/AA-LCR`) | **100** (all), ordered by document set for prefix cache | T, ~100k ctx |
   local LLM equality judge | 64k"
  "OpenAI-MRCR, 8-needle (`openai/mrcr`) | **17** = (64k,128k] 8 + (256k,512k] 6 + (512k,1M] 3 | T, long ctx |
   official SequenceMatcher grader | 32k"

References: AIME prompt = huggingface/lighteval tasks/tasks/aime.py MATH_PROMPT_TEMPLATE @ b97a6533 (verbatim); MRCR
grader = the openai/mrcr card @ f4c69fae (verbatim).

Choices where the registered text is silent (fixed here, before any eval data):
  * AIME: the LAST \\boxed{} in the final content decides. It passes if it is the gold integer (a plain-int parse after
    stripping TeX spacing, $ and leading zeros) or math-verify says it equals the gold. No box = fail, "parsed": false.
  * MRCR bins count DeepSeek-V4.1 tokens of the message contents (what the server prefills), k = 1024, with "1M" =
    1,000,000 (the card's MAX_CONTEXT_WINDOW), so the 32k ceiling fits the 1,048,576 context. Sample per bin =
    random.Random(f"20261206/mrcr/{bin}").sample(sorted ids, n). Item id = "<file>/<row>".
  * MRCR: leading whitespace of the final content is dropped before the official startswith check (the chat template
    can put newlines after </think>). Nothing else is changed. The score is the ratio; "pass" is None.
  * LiveCodeBench: prompt = lcb_runner @ 28fef95e, the DeepSeekAPI/OpenAIChat style (system + generic question
    template), verbatim. Code = upstream's extract_code (last fenced block) on the final content. Sample =
    random.Random("20261206/lcb").sample(sorted question ids in the window, 60); the window's 131 rows are all in the
    v6 file (test6.jsonl). This suite never runs the code: "pass" is None until lcb_score.py runs on a worker.
  * IFBench, which 294: the pinned test file has 300 rows. Upstream's shipped results (eval/eval_results_*.jsonl) cover
    exactly 294 prompts: 293 of those rows, plus row 268 before it was reworded. The rows they lack are 269-274, so we
    drop these six. That this is AA's 294 is an inference from the count: AA does not list its rows.
  * AA-LCR: prompt = the card's template @ 9a77ef56, documents in the order of data_source_filenames, read as text
    (newlines normalised, as the card's loader does). The zip's non-ASCII names need cp437 -> utf-8. Document sets come
    in seeded order, and questions in seeded order inside a set. "pass" is None until the judge has run; the record
    keeps the final content ("answer") and the official answer ("gold").
  * IFBench: the prompt is sent verbatim. The final content is stripped of outer whitespace, then checked by allenai/
    IFBench @ 36e538d6 in its own venv (ifbench_score.py; `uv pip install` of the versions in its uv.lock). "pass" =
    every instruction followed, loose; "strict" = the same, strict. An empty answer fails both.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import threading
import unicodedata
import zipfile
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from ops.eval.v2 import suites_mc as M  # noqa: E402

INDEX = M.W / "eval_v2" / "mrcr_index.json"
AIME_PROMPT = ("\nSolve the following math problem efficiently and clearly.  The last line of your response should be of "
               "the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' "
               "(without quotes) where ANSWER is just the final number or expression that solves the problem. Think "
               "step by step before answering.\n\n{prompt}\n")


class Suite(M.MCSuite):
    manifest = "fetch_small_manifest.json"
    samples = 1

    def data_meta(self):
        man = json.loads((M.W / "eval_v2" / self.manifest).read_text())["files"][self.name]
        return {"repo": man["repo"], "revision": man["revision"], "licence": man.get("licence"),
                "files": {f: man["files"][f]["sha256"] for f in self.data_files}}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def last_boxed(t: str) -> str | None:
    """Contents of the last complete \\boxed{...} (brace-balanced)."""
    for m in reversed(list(re.finditer(r"\\boxed\s*\{", t))):
        depth, i = 1, m.end()
        while i < len(t) and depth:
            depth += {"{": 1, "}": -1}.get(t[i], 0)
            i += 1
        if depth == 0:
            return t[m.end():i - 1]
    return None


def as_int(s: str) -> int | None:
    s = re.sub(r"\\[,;! ]|\\left|\\right|[\s$]", "", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]*)\}", r"\1", s).strip(".")
    return int(s) if re.fullmatch(r"[0-9]+", s) else None


class AIME(Suite):
    name, c_max, samples = "aime2025", 98304, 2
    data_files = ["data/train-00000-of-00001.parquet"]

    def items(self):
        import pyarrow.parquet as pq
        rows = pq.read_table(M.DATA / self.name / "hf" / self.data_files[0]).to_pylist()
        return [{"id": f"{r['problem_idx']:02d}", "question": r["problem"], "gold": int(r["answer"])} for r in rows]

    def messages(self, it):
        return [{"role": "user", "content": AIME_PROMPT.format(prompt=it["question"])}]

    def score(self, it, content):
        box = last_boxed(M.strip_think(content))
        got = None if box is None else as_int(box)
        how = "int"
        ok = got is not None and got == it["gold"]
        if box is not None and got is None:
            how = "math-verify"
            from math_verify import parse, verify
            ok = bool(verify(parse(str(it["gold"])), parse(f"\\boxed{{{box}}}")))
        return {"pass": ok, "extracted": got if got is not None else box, "how": how, "parsed": box is not None,
                "gold": it["gold"]}


def mrcr_grade(response, answer, random_string_to_prepend) -> float:
    """openai/mrcr card, verbatim."""
    if not response.startswith(random_string_to_prepend):
        return 0
    response = response.removeprefix(random_string_to_prepend)
    answer = answer.removeprefix(random_string_to_prepend)
    return float(SequenceMatcher(None, response, answer).ratio())


class MRCR(Suite):
    name, c_max, manifest = "mrcr", 32768, "fetch_large_manifest.json"
    data_files = ["8needle/8needle_0.parquet", "8needle/8needle_1.parquet"]
    bins = [("64k-128k", 65536, 131072, 8), ("256k-512k", 262144, 524288, 6), ("512k-1M", 524288, 1_000_000, 3)]
    _items = None

    def chosen(self):
        idx = json.loads(INDEX.read_text())
        meta = self.data_meta()["files"]
        if idx["files"] != meta:
            raise SystemExit("mrcr_index.json was built from other files; rerun build-index")
        out = {}
        for name, lo, hi, n in self.bins:
            pool = sorted(i for i, t in idx["tokens"].items() if lo < t <= hi)
            for i in random.Random(f"{M.SEED}/mrcr/{name}").sample(pool, n):
                out[i] = (name, idx["tokens"][i])
        return out

    def items(self):
        if self._items is None:
            want, got = self.chosen(), []
            for i, r in mrcr_rows(self.data_files):
                if i in want:
                    got.append({"id": i, "messages": json.loads(r["prompt"]), "gold": r["answer"], "bin": want[i][0],
                                "content_tokens": want[i][1], "prefix": r["random_string_to_prepend"]})
            assert len(got) == len(want)
            self._items = got
        return self._items

    def messages(self, it):
        return it["messages"]

    def score(self, it, content):
        r = M.strip_think(content).lstrip()
        return {"pass": None, "score": mrcr_grade(r, it["gold"], it["prefix"]), "bin": it["bin"],
                "parsed": r.startswith(it["prefix"])}


def mrcr_rows(files):
    import pyarrow.parquet as pq
    for k, f in enumerate(files):
        n = 0
        for b in pq.ParquetFile(M.DATA / "mrcr" / "hf" / f).iter_batches(batch_size=4):
            for r in b.to_pylist():
                yield f"{k}/{n:03d}", r
                n += 1


LCB_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will generate "
              "a correct Python program that matches the specification and passes all tests.")
LCB_STARTER = ("You will use the following starter code to write the solution to the problem and enclose your code within "
               "delimiters.")
LCB_STDIN = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the "
             "sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, "
             "it reads the inputs, runs the algorithm and writes output to STDOUT.")


def lcb_question(content, starter) -> str:
    """lcb_runner get_generic_question_template_answer."""
    p = f"### Question:\n{content}\n\n"
    if starter:
        p += f"### Format: {LCB_STARTER}\n```python\n{starter}\n```\n\n"
    else:
        p += f"### Format: {LCB_STDIN}\n```python\n# YOUR CODE HERE\n```\n\n"
    return p + "### Answer: (use the provided format with backticks)\n\n"


def lcb_code(text) -> str:
    """lcb_runner extract_code, generic branch."""
    lines = text.split("\n")
    f = [i for i, x in enumerate(lines) if "```" in x]
    return "" if len(f) < 2 else "\n".join(lines[f[-2] + 1:f[-1]])


class LCB(Suite):
    name, c_max, manifest = "lcb", 98304, "fetch_large_manifest.json"
    data_files = ["test6.jsonl"]
    start, end, n = "2025-02-01", "2025-05-01", 60
    _items = None

    def items(self):
        if self._items is None:
            rows = {}
            for line in open(M.DATA / self.name / "hf" / self.data_files[0], encoding="utf-8"):
                r = json.loads(line)
                if self.start <= r["contest_date"][:10] <= self.end:
                    rows[r["question_id"]] = {k: r[k] for k in ("question_content", "starter_code", "difficulty",
                                                                "platform", "contest_date")}
            self.window = len(rows)
            self._items = [{"id": i, **rows[i]} for i in
                           random.Random(f"{M.SEED}/{self.name}").sample(sorted(rows), self.n)]
        return self._items

    def messages(self, it):
        return [{"role": "system", "content": LCB_SYSTEM},
                {"role": "user", "content": lcb_question(it["question_content"], it["starter_code"])}]

    def score(self, it, content):
        code = lcb_code(M.strip_think(content))
        return {"pass": None, "code": code, "parsed": bool(code.strip()), "difficulty": it["difficulty"],
                "platform": it["platform"]}


class AALCR(Suite):
    name = "aa_lcr"
    data_files = ["AA-LCR_Dataset.csv", "extracted_text/AA-LCR_extracted-text.zip"]
    _z = None

    def items(self):
        import csv
        with open(M.DATA / self.name / "hf" / self.data_files[0], newline="", encoding="utf-8") as f:
            return [{"id": f"{int(r['question_id']):03d}", "set": f"{r['document_category']}/{r['document_set_id']}",
                     "docs": r["data_source_filenames"].split(";"), "question": r["question"], "gold": r["answer"],
                     "cl100k_tokens": int(r["input_tokens"])} for r in csv.DictReader(f)]

    def ordered(self):
        its = super().ordered()
        rank = {d: i for i, d in enumerate(M.seeded_order(list({i["set"] for i in its})))}
        return sorted(its, key=lambda i: rank[i["set"]])        # stable: seeded order inside a set

    def doc(self, path) -> str:
        if self._z is None:
            z = zipfile.ZipFile(M.DATA / self.name / "hf" / self.data_files[1])
            # the zip and the csv also differ in unicode normal form
            fix = lambda i: i.filename if i.flag_bits & 0x800 else i.filename.encode("cp437").decode("utf-8")  # noqa: E731
            self._z = z, {nfc(fix(i)): i for i in z.infolist()}
        z, names = self._z
        return z.read(names[nfc("lcr/" + path)]).decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")

    def messages(self, it):
        docs = "\n\n".join(f"BEGIN DOCUMENT {i + 1}:\n{self.doc(it['set'] + '/' + d)}\nEND DOCUMENT {i + 1}"
                           for i, d in enumerate(it["docs"]))
        return [{"role": "user", "content": f"BEGIN INPUT DOCUMENTS\n\n{docs}\n\nEND INPUT DOCUMENTS\n\nAnswer the "
                 "following question using the input documents provided above.\n\nSTART QUESTION\n\n"
                 f"{it['question']}\n\nEND QUESTION\n"}]

    def score(self, it, content):
        t = M.strip_think(content).strip()
        return {"pass": None, "answer": t, "gold": it["gold"], "set": it["set"], "parsed": bool(t)}


class IFBench(Suite):
    name, c_max = "ifbench", 32768
    data_files = ["data/train-00000-of-00001.parquet"]
    src = M.W / "eval_v2" / "ref" / "ifbench_src"
    venv = M.W / "eval_v2" / "venv_ifbench" / "bin" / "python"
    _p, _lock = None, threading.Lock()

    def items(self):
        import pyarrow.parquet as pq
        rows = pq.read_table(M.DATA / self.name / "hf" / self.data_files[0]).to_pylist()
        return [{"id": f"{int(r['key']):03d}", "question": r["prompt"], "instruction_id_list": r["instruction_id_list"],
                 "kwargs": r["kwargs"]} for r in rows if not 269 <= int(r["key"]) <= 274]

    def messages(self, it):
        return [{"role": "user", "content": it["question"]}]

    def verify(self, it, response):
        with self._lock:
            if self._p is None or self._p.poll() is not None:
                type(self)._p = subprocess.Popen(
                    [str(self.venv), "-I", str(Path(__file__).resolve().parent / "ifbench_score.py"), str(self.src)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
            self._p.stdin.write(json.dumps({"prompt": it["question"], "instruction_id_list": it["instruction_id_list"],
                                            "kwargs": it["kwargs"], "response": response}) + "\n")
            self._p.stdin.flush()
            r = json.loads(self._p.stdout.readline())
        if "error" in r:
            raise RuntimeError(f"IFBench verifier, item {it['id']}: {r['error']}")
        return r

    def score(self, it, content):
        t = M.strip_think(content).strip()
        r = self.verify(it, t)
        return {"pass": all(r["loose"]), "strict": all(r["strict"]), "loose_list": r["loose"],
                "strict_list": r["strict"], "parsed": bool(t)}


SUITES = {s.name: s for s in (AIME(), LCB(), IFBench(), AALCR(), MRCR())}


def cmd_index():
    from ops.eval.v2.staged import Tok
    t, s, tok = Tok(), SUITES["mrcr"], {}
    for i, r in mrcr_rows(s.data_files):
        if r["n_chars"] < 150_000:                       # far under the smallest bin (65k tokens)
            continue
        tok[i] = sum(len(t.encode(m["content"])) for m in json.loads(r["prompt"]))
    INDEX.write_text(json.dumps({"files": s.data_meta()["files"], "tokens": tok}))
    print(len(tok), "rows;", {b[0]: sum(b[1] < v <= b[2] for v in tok.values()) for b in s.bins})


def cmd_dryrun():
    a = SUITES["aime2025"]
    its = a.ordered()
    assert len(its) == 30 and AIME_PROMPT.format(prompt="P").count("\\boxed{ANSWER}") == 1
    for it in its:
        g, w = it["gold"], it["gold"] + 1
        for txt, exp in [(f"So.\nTherefore, the final answer is: $\\boxed{{{g}}}$. I hope it is correct", True),
                         (f"\\boxed{{{w}}} no wait \\boxed{{{g}}}", True), (f"\\boxed{{{g}}} no wait \\boxed{{{w}}}", False),
                         (f"\\boxed{{{g:03d}}}", True), (f"\\boxed{{\\text{{{g}}}}}", True), (f"\\boxed{{ {g} \\, }}", True),
                         (f"\\boxed{{\\frac{{{2 * g}}}{{2}}}}", True), (f"\\boxed{{\\frac{{{2 * w}}}{{2}}}}", False),
                         (f"the answer is {g}", False), (f"\\boxed{{{g}", False), ("", False),
                         (f"<think>\\boxed{{{w}}}</think>\\boxed{{{g}}}", True)]:
            assert a.score(it, txt)["pass"] is exp, (it["id"], txt)
    assert a.sampling(its[0], None, 0).seed != a.sampling(its[0], None, 1).seed
    print("aime2025 PASS", len(its), "items x", a.samples)
    b = SUITES["lcb"]
    its = b.ordered()
    assert len(its) == len({i["id"] for i in its}) == 60 and b.window == 131
    up = (M.W / "eval_v2/ref/lcb_src/lcb_runner/prompts/code_generation.py").read_text()
    for const in (LCB_SYSTEM, LCB_STARTER, LCB_STDIN):
        assert f'= f"{const}"' in up or f'= "{const}"' in up, const[:40]
    for it in its:
        u = b.messages(it)[1]["content"]
        assert u.startswith("### Question:\n" + it["question_content"]) and (it["starter_code"] or "# YOUR CODE") in u
        for txt, exp in [("<think>```python\nno\n```</think>Here:\n```python\na = 1\nb\n```\nDone.", "a = 1\nb"),
                         ("```\nold\n```\n```python\nnew\n```", "new"), ("```python\ncut off", ""), ("", "")]:
            assert b.score(it, txt)["code"] == exp, (it["id"], txt)
    assert SUITES["lcb"].sampling(its[0]).max_tokens == 98304
    print("lcb PASS", len(its), {d: sum(i["difficulty"] == d for i in its) for d in ("easy", "medium", "hard")})
    c = SUITES["aa_lcr"]
    its = c.ordered()
    sets = [i["set"] for i in its]
    runs = 1 + sum(x != y for x, y in zip(sets, sets[1:]))
    assert len(its) == len({i["id"] for i in its}) == 100 and runs == len(set(sets)) == 30     # sets stay together
    from ops.eval.v2.staged import Tok
    tok, ratio = Tok(), []
    for j, it in enumerate(its):
        u = c.messages(it)[0]["content"]
        assert u.count("BEGIN DOCUMENT ") >= len(it["docs"]) and u.endswith(it["question"] + "\n\nEND QUESTION\n")
        if j and sets[j] == sets[j - 1] and it["docs"] == its[j - 1]["docs"]:        # shared prefix up to the question
            assert u.split("START QUESTION")[0] == prev.split("START QUESTION")[0]
        prev = u
        if j % 10 == 0:
            ratio.append(len(tok.encode(u)) / it["cl100k_tokens"])
    assert c.score(its[0], "<think>a</think>\n\n X ")["answer"] == "X" and all(0.8 < r < 1.3 for r in ratio), ratio
    print("aa_lcr PASS", len(its), "our tokens / the card's cl100k count:", [round(r, 2) for r in ratio])
    m = SUITES["mrcr"]
    its = m.ordered()
    assert len(its) == 17
    for it in its:
        assert m.score(it, it["gold"])["score"] == 1.0 and m.score(it, "\n\n" + it["gold"])["score"] == 1.0, it["id"]
        assert m.score(it, "x" + it["gold"])["score"] == 0 and m.score(it, "")["score"] == 0
        assert 0 < m.score(it, it["gold"][:len(it["gold"]) // 2 + 8])["score"] < 1
        assert m.messages(it)[-1]["role"] == "user"
    print("mrcr PASS", [(i["id"], i["bin"], i["content_tokens"]) for i in its])
    f = SUITES["ifbench"]
    its = f.ordered()
    assert len(its) == len({i["question"] for i in its}) == 294
    J = lambda n: [json.loads(x) for x in (f.src / n).read_text().splitlines()]  # noqa: E731
    smp = {r["prompt"].strip(): r["response"] for r in J("data/sample_output.jsonl")}
    jl = {r["prompt"].strip(): r for r in J("data/IFBench_test.jsonl")}
    diff, n, acc = {"strict": [], "loose": []}, 0, {"strict": 0, "loose": 0}
    ref = {m: {r["prompt"].strip(): r["follow_instruction_list"] for r in J(f"eval/eval_results_{m}.jsonl")} for m in diff}
    for it in its:
        q = it["question"].strip()
        j, nn = jl[q], lambda kw: [{k: v for k, v in d.items() if v is not None} for d in kw]  # noqa: E731
        assert j["instruction_id_list"] == it["instruction_id_list"] and nn(j["kwargs"]) == nn(it["kwargs"]), it["id"]
        r = f.score(it, "<think>x</think>\n\n" + smp[q])
        assert not f.score(it, "")["pass"] and (r["pass"] or not r["strict"])
        n += q in ref["loose"]
        for m in diff:
            acc[m] += all(r[m + "_list"])
            if q in ref[m] and ref[m][q] != r[m + "_list"]:
                diff[m].append(it["id"])
    # known: 5 items score differently from upstream's shipped verdicts (3 looked at, cause not established)
    assert n == 293 and all(len(v) <= 5 for v in diff.values()), (n, diff)
    print("ifbench PASS", len(its), "items; sample_output acc", acc, "; differs from upstream's shipped verdicts:", diff)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build-index", "dryrun"))
    sys.exit({"build-index": cmd_index, "dryrun": cmd_dryrun}[ap.parse_args().cmd]())
