"""Answer extraction and executable verifiers shared by the suites.

Model-written code runs in a fresh temp dir, with a scrubbed environment, CPU / address-space / file-size
rlimits and a wall timeout. Unprivileged user namespaces are disabled on this Thor (`unshare -rn` fails), so
the sandbox does NOT isolate the network; it is a resource fence, not a security boundary. Run only against
our own model.
"""
from __future__ import annotations

import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

PY = sys.executable          # the repo .venv python (qiskit, rdkit, sympy live here)


# ----------------------------------------------------------------------------- extraction
def strip_think(text: str) -> str:
    """The server returns reasoning in `reasoning_content`; defensively drop any inline <think> block too."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (brace-balanced)."""
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
    return None


def code_blocks(text: str, langs: tuple[str, ...] = ()) -> list[str]:
    blocks = re.findall(r"```([A-Za-z0-9_+\-]*)[ \t]*\n(.*?)```", text or "", flags=re.S)
    if langs:
        hit = [b for l, b in blocks if l.lower() in langs]
        if hit:
            return hit
    return [b for _, b in blocks]


def last_code(text: str, langs: tuple[str, ...] = ()) -> str:
    """Last fenced block in one of `langs` (else the last block, else the raw text)."""
    bl = code_blocks(text, langs)
    return bl[-1] if bl else (text or "")


def tag(text: str, name: str) -> str | None:
    m = re.findall(rf"<{name}>(.*?)</{name}>", text or "", flags=re.S | re.I)
    return m[-1].strip() if m else None


def mcq_letter(text: str, letters: str = "ABCDEFGHIJ") -> str | None:
    t = strip_think(text)
    b = last_boxed(t)
    if b:
        m = re.search(rf"\b([{letters}])\b", b.replace("\\text{", " "))
        if m:
            return m.group(1)
    pats = [rf"(?:final answer|answer|correct option|correct answer)\s*(?:is|:)?\s*[\*\(\[]*\s*([{letters}])\b",
            rf"^\s*[\*\(\[]*([{letters}])[\)\]\.\*:]*\s*$"]
    for p in pats:
        m = re.findall(p, t, flags=re.I | re.M)
        if m:
            return m[-1].upper()
    m = re.findall(rf"\(([{letters}])\)", t)
    return m[-1] if m else None


_NUM = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?|[-+]?\.\d+(?:[eE][-+]?\d+)?"


def numbers(text: str) -> list[float]:
    out = []
    for s in re.findall(_NUM, text or ""):
        try:
            out.append(float(s.replace(",", "")))
        except ValueError:
            pass
    return out


def last_number(text: str) -> float | None:
    t = strip_think(text)
    b = last_boxed(t)
    src = b if b is not None else (re.split(r"(?i)final answer\s*[:：]?", t)[-1] if re.search(r"(?i)final answer", t) else t)
    src = src.replace("\\%", "%").replace("\\,", "")
    frac = re.findall(r"\\d?frac\{(-?\d+)\}\{(\d+)\}", src)
    if frac and b is not None:
        n, d = frac[-1]
        return float(Fraction(int(n), int(d)))
    ns = numbers(src)
    return ns[-1] if ns else None


def num_close(pred: float | None, gold: float, rel: float = 0.01, abs_: float = 1e-9) -> bool:
    if pred is None:
        return False
    return abs(pred - gold) <= max(abs_, rel * abs(gold))


# ----------------------------------------------------------------------------- math equivalence
def math_equal(pred_text: str, gold: str) -> bool:
    """Math-Verify (huggingface/Math-Verify, Apache-2.0) with a SymPy fallback; `pred_text` is the full answer
    (the last \\boxed is preferred by Math-Verify's extraction), `gold` a LaTeX or plain answer."""
    b0 = last_boxed(pred_text)
    norm = lambda x: re.sub(r"\\[,;! ]|\s|\$", "", x or "").replace("{{", "{").replace("}}", "}")  # noqa: E731
    if b0 is not None and norm(b0) == norm(gold):
        return True
    try:
        from math_verify import parse, verify
        g = parse(gold if ("$" in gold or "\\" in gold) else f"${gold}$")
        p = parse(pred_text)
        if g and p:
            return bool(verify(g, p, timeout_seconds=10))
    except Exception:
        pass
    b = last_boxed(pred_text)
    if b is None:
        return False
    try:
        import sympy
        from sympy.parsing.latex import parse_latex  # noqa: F401  (needs antlr; absent -> plain parse)
        a, c = sympy.sympify(b), sympy.sympify(gold)
        return sympy.simplify(a - c) == 0
    except Exception:
        return b.replace(" ", "") == gold.replace(" ", "").strip("$")


# ----------------------------------------------------------------------------- sandboxed execution
def _limits(cpu_s: int, mem_mb: int | None, fsize_mb: int):
    def f():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 5))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_mb << 20, fsize_mb << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if mem_mb:
            resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
    return f


SAFE_ENV_KEYS = ("PATH", "HOME", "LANG", "LC_ALL", "TERM", "RUSTUP_HOME", "CARGO_HOME", "NLTK_DATA")


def run(cmd: list[str], cwd: Path, timeout: float = 60, stdin: str | None = None, mem_mb: int | None = 2048,
        cpu_s: int | None = None, env_extra: dict | None = None, fsize_mb: int = 256) -> dict:
    env = {k: os.environ[k] for k in SAFE_ENV_KEYS if k in os.environ}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": ""})   # model code never touches the GPU the server is using
    env.update(env_extra or {})
    try:
        p = subprocess.run(cmd, cwd=cwd, input=stdin, capture_output=True, text=True, timeout=timeout, env=env,
                           preexec_fn=_limits(int(cpu_s or timeout) + 1, mem_mb, fsize_mb), errors="replace")
        return {"rc": p.returncode, "stdout": p.stdout[-20000:], "stderr": p.stderr[-8000:], "timeout": False}
    except subprocess.TimeoutExpired as e:
        return {"rc": None, "stdout": (e.stdout or "")[-4000:] if isinstance(e.stdout, str) else "",
                "stderr": "TIMEOUT", "timeout": True}


def python_exec(code: str, timeout: float = 60, stdin: str | None = None, mem_mb: int = 2048,
                files: dict[str, str] | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix="v41eval_") as d:
        dp = Path(d)
        (dp / "prog.py").write_text(code)
        for k, v in (files or {}).items():
            (dp / k).write_text(v)
        return run([PY, "-I", "prog.py"], dp, timeout=timeout, stdin=stdin, mem_mb=mem_mb)


def outputs_match(got: str, want: str) -> bool:
    """LiveCodeBench-style stdout comparison: line-wise, trailing whitespace ignored, numeric tokens 1e-9 tolerant."""
    g = [l.rstrip() for l in got.strip().splitlines()]
    w = [l.rstrip() for l in want.strip().splitlines()]
    if g == w:
        return True
    if len(g) != len(w):
        return False
    for a, b in zip(g, w):
        ta, tb = a.split(), b.split()
        if len(ta) != len(tb):
            return False
        for x, y in zip(ta, tb):
            if x == y:
                continue
            try:
                if abs(float(x) - float(y)) > 1e-9 * max(1.0, abs(float(y))):
                    return False
            except ValueError:
                return False
    return True


def missing(tools: list[str]) -> list[str]:
    from .common import which
    return [t for t in tools if not which(t)]


def cvss31_base(vector: str) -> float | None:
    """CVSS v3.1 base score from a vector string (FIRST spec, section 7.1)."""
    m = dict(re.findall(r"(AV|AC|PR|UI|S|C|I|A):([A-Z])", vector or ""))
    if len(m) < 8:
        return None
    W = {"AV": {"N": .85, "A": .62, "L": .55, "P": .2}, "AC": {"L": .77, "H": .44}, "UI": {"N": .85, "R": .62},
         "CIA": {"H": .56, "L": .22, "N": 0}}
    try:
        changed = m["S"] == "C"
        pr = {"N": .85, "L": .68 if changed else .62, "H": .5 if changed else .27}[m["PR"]]
        iss = 1 - (1 - W["CIA"][m["C"]]) * (1 - W["CIA"][m["I"]]) * (1 - W["CIA"][m["A"]])
        imp = 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02) ** 15 if changed else 6.42 * iss
        expl = 8.22 * W["AV"][m["AV"]] * W["AC"][m["AC"]] * pr * W["UI"][m["UI"]]
    except KeyError:
        return None
    if imp <= 0:
        return 0.0

    def roundup(x):
        i = round(x * 100000)
        return i / 100000.0 if i % 10000 == 0 else (int(i / 10000) + 1) / 10.0
    return roundup(min(1.08 * (imp + expl), 10)) if changed else roundup(min(imp + expl, 10))


def json_loose(text: str):
    """First JSON object/array in text (fenced or bare)."""
    for cand in code_blocks(text, ("json",)) + [text]:
        cand = cand.strip()
        for opener, closer in (("{", "}"), ("[", "]")):
            i, j = cand.find(opener), cand.rfind(closer)
            if 0 <= i < j:
                try:
                    return json.loads(cand[i:j + 1])
                except ValueError:
                    continue
    return None


def rm_tree(p: Path) -> None:
    shutil.rmtree(p, ignore_errors=True)
