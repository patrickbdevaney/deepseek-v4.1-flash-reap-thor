"""Code-generation suites with executable verifiers (cargo test, python unit tests, stdin/stdout, KernelBench)."""
from __future__ import annotations

import base64
import io
import json
import os
import pickle
import re
import subprocess
import tempfile
import zlib
from pathlib import Path

from . import C, V, Suite, git_clone, git_head, parquet_rows, pending, register, verdict
from .qa import HFSuite

CODE = C.GenConfig(max_tokens=8192, thinking_mode="thinking", reasoning_effort="high")


# ----------------------------------------------------------------------------- gamedev: Rust
CARGO_TOML = """[package]
name = "hep"
version = "0.1.0"
edition = "2021"

[dependencies]
rand = "0.7"   # humanevalpack canonical solutions use the two-argument gen_range (rand <= 0.7)
regex = "1"
md5 = "0.7"
"""


@register
class HumanEvalPackRust(HFSuite):
    name, bucket, title = "gamedev.humanevalpack_rust", "gamedev", "HumanEvalPack Rust synthesize (cargo test)"
    repo, files = "bigcode/humanevalpack", ["rust/test-00000-of-00001.parquet"]
    source, licence = "hf:bigcode/humanevalpack rust", "MIT"
    tools = ["cargo"]
    verifier = "cargo test on the dataset's #[cfg(test)] module (crate with rand/regex/md5 prebuilt, -j1)"
    n, est_tok, gen = 60, 1500, CODE

    @property
    def proj(self) -> Path:
        return self.dir / "cargo"

    def fetch(self):
        super().fetch()
        self.proj.mkdir(parents=True, exist_ok=True)
        (self.proj / "Cargo.toml").write_text(CARGO_TOML)
        (self.proj / "src").mkdir(exist_ok=True)
        (self.proj / "src/lib.rs").write_text("pub fn _x() {}\n")
        # dependency prebuild: ~3 small crates at -j1 (< 1 GiB peak); later items compile only lib.rs
        r = subprocess.run(["cargo", "test", "-j1", "--no-run", "-q"], cwd=self.proj, capture_output=True, text=True,
                           timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"cargo prebuild failed: {r.stderr[-2000:]}")

    def load(self):
        return [{**r, "id": r["task_id"]} for r in parquet_rows(self.path(self.files[0]))]

    def prompt(self, it):
        return (f"{it['instruction']}\n\nThe function signature is:\n```rust\n{it['declaration'].strip()}\n```\n"
                f"Return the complete function (and any helpers it needs) in one ```rust code block. Do not write a main "
                f"function or tests.")

    def gold(self, it):
        body = it["declaration"] + it["canonical_solution"]
        body += "\n}" * max(0, body.count("{") - body.count("}"))
        return f"```rust\n{body}\n```"

    def build_src(self, it, code: str) -> str:
        decl_uses = "\n".join(l for l in it["declaration"].splitlines() if l.strip().startswith("use "))
        code = re.sub(r"(?ms)^fn main\s*\(\s*\)\s*\{.*?^\}", "", code)
        code = re.sub(r"(?m)^(fn|struct|enum|const|static|type|trait) ", r"pub \1 ", code)
        # model code in a child module: its own `use` lines shadow the declaration's glob-imported ones (no E0252)
        return ("#![allow(unused_imports, dead_code, deprecated, unused_variables, unused_mut, non_snake_case)]\n"
                f"{decl_uses}\npub mod sol {{\n#[allow(unused_imports)]\nuse super::*;\n{code}\n}}\npub use sol::*;\n{it['test']}\n")

    def score(self, it, text):
        code = V.last_code(V.strip_think(text), ("rust", "rs"))
        if not self.proj.joinpath("Cargo.toml").exists():
            return pending("cargo project not prepared (run fetch)")
        (self.proj / "src/lib.rs").write_text(self.build_src(it, code))
        r = V.run(["cargo", "test", "-j1", "-q", "--offline"], self.proj, timeout=240, mem_mb=None)
        ok = r["rc"] == 0
        return verdict(ok, stderr=None if ok else (r["stderr"] or r["stdout"])[-600:])


@register
class HumanEvalPackCpp(HFSuite):
    """2026-11-04: second gamedev suite so the bucket pools >= 300 paired items (D2_METHOD item 8): C++ is the
    engine language of the bucket; same dataset/licence as the Rust suite, the dataset's own main()+assert test."""
    name, bucket, title = "gamedev.humanevalpack_cpp", "gamedev", "HumanEvalPack C++ synthesize (g++ + asserts)"
    repo, files = "bigcode/humanevalpack", ["cpp/test-00000-of-00001.parquet"]
    source, licence = "hf:bigcode/humanevalpack cpp", "MIT"
    tools = ["g++"]
    verifier = "g++ -std=c++17 -O1 of declaration + model code + the dataset's main() test; exit code 0, 20 s run"
    n, est_tok, gen = 60, 1500, CODE

    def load(self):
        return [{**r, "id": r["task_id"]} for r in parquet_rows(self.path(self.files[0]))]

    def prompt(self, it):
        return (f"{it['instruction']}\n\nThe function signature is:\n```cpp\n{it['declaration'].strip()}\n```\n"
                f"Return the complete function (and any helpers and #includes it needs) in one ```cpp code block. Do not "
                f"write a main function or tests.")

    def gold(self, it):
        return f"```cpp\n{it['declaration'] + it['canonical_solution']}\n```"

    def build_src(self, it, code: str) -> str:
        code = re.sub(r"(?ms)^int\s+main\s*\([^)]*\)\s*\{.*?^\}", "", code)
        # the declaration carries the includes/usings the test relies on; a model block that repeats the
        # signature as a prototype is harmless, a repeated definition is the model's own compile error
        head = "\n".join(l for l in it["declaration"].splitlines() if l.strip().startswith(("#include", "using ")))
        return f"{head}\n{code}\n{it['test']}\n"

    def score(self, it, text):
        code = V.last_code(V.strip_think(text), ("cpp", "c++", "cc"))
        with tempfile.TemporaryDirectory(prefix="v41eval_cpp_") as d:
            dp = Path(d)
            (dp / "a.cpp").write_text(self.build_src(it, code))
            c = V.run(["g++", "-std=c++17", "-O1", "-w", "a.cpp", "-o", "a.out"], dp, timeout=120, mem_mb=2048)
            if c["rc"] != 0:
                return verdict(False, stage="compile", stderr=(c["stderr"] or c["stdout"])[-600:])
            r = V.run(["./a.out"], dp, timeout=20, mem_mb=1024)
            ok = r["rc"] == 0
            return verdict(ok, stage="run", stderr=None if ok else (r["stderr"] or r["stdout"])[-400:])


# ----------------------------------------------------------------------------- quantum: Qiskit
@register
class QiskitHEHard(HFSuite):
    name, bucket, title = "quantum.qiskit_he_hard", "quantum", "Qiskit HumanEval Hard (unit tests)"
    repo, files = "Qiskit/qiskit_humaneval_hard", ["data/test-00000-of-00001.parquet"]
    source, licence = "hf:Qiskit/qiskit_humaneval_hard (harness qiskit-community/qiskit-human-eval)", "Apache-2.0 (harness)"
    modules = ["qiskit"]
    needs = ["pip: qiskit qiskit-aer qiskit-ibm-runtime (installed in .venv; fake backends, no IBM account)"]
    verifier, n, est_tok, gen = "python unit test (check(entry_point)), 120 s, 3 GiB AS cap", 36, 2500, CODE

    def load(self):
        return [{**r, "id": r["task_id"]} for r in parquet_rows(self.path(self.files[0]))]

    def prompt(self, it):
        return f"{it['prompt']}\n\nReturn the complete, self-contained Python code (with imports) in one ```python block."

    def gold(self, it):
        return f"```python\n{it['canonical_solution']}\n```"

    def score(self, it, text):
        code = V.last_code(V.strip_think(text), ("python", "py"))
        t = it["test"]
        if f"check({it['entry_point']})" not in t:
            t += f"\ncheck({it['entry_point']})\n"
        r = V.python_exec(code + "\n\n" + t, timeout=120, mem_mb=3072)
        miss = re.findall(r"No module named '([^']+)'", r["stderr"])
        infra = ("qiskit_ibm_runtime", "qiskit_aer", "qiskit_ibm_transpiler")
        if r["rc"] != 0 and miss and (miss[0].split(".")[0] in infra or miss[0] not in code):   # env gap, not the model
            return pending(f"missing module {miss[0]} required by the test")
        if r["rc"] != 0 and re.search(r"AccountNotFoundError|IBMNotAuthorizedError|qiskit_ibm_transpiler", r["stderr"]):
            return pending("needs an IBM Quantum cloud account (no network services in eval)")
        return verdict(r["rc"] == 0, stderr=None if r["rc"] == 0 else r["stderr"][-500:])


@register
class QiskitHE(QiskitHEHard):
    """2026-11-04: the standard (non-hard) Qiskit HumanEval split, same harness/verifier, so quantum pools
    151 + 151 = 302 paired items (D2_METHOD item 8)."""
    name, title = "quantum.qiskit_he", "Qiskit HumanEval (unit tests)"
    repo = "Qiskit/qiskit_humaneval"
    source = "hf:Qiskit/qiskit_humaneval (harness qiskit-community/qiskit-human-eval)"
    verifier = "python unit test (check(entry_point)) with the prompt's import lines prepended, 120 s, 3 GiB AS cap"

    # completion-style split: the prompt holds the imports + signature + docstring, canonical_solution only the body
    def gold(self, it):
        return f"```python\n{it['prompt']}{it['canonical_solution']}\n```"

    def score(self, it, text):
        code = V.last_code(V.strip_think(text), ("python", "py"))
        imports = "\n".join(l for l in it["prompt"].splitlines() if l.startswith(("import ", "from ")))
        return super().score(it, f"```python\n{imports}\n{code}\n```")


# ----------------------------------------------------------------------------- swe: LiveCodeBench
class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):  # LCB private tests are a pickled str: refuse any global
        raise pickle.UnpicklingError(f"global {module}.{name} refused")


def lcb_tests(it: dict) -> list[dict]:
    pub = json.loads(it["public_test_cases"])
    raw = it["private_test_cases"]
    try:
        priv = json.loads(raw)
    except ValueError:
        obj = _SafeUnpickler(io.BytesIO(zlib.decompress(base64.b64decode(raw.encode())))).load()
        priv = json.loads(obj)
    return pub + priv


FUNC_DRIVER = """
import json, sys
_inp = json.loads(sys.stdin.read())
_args = [json.loads(x) for x in _inp.split("\\n") if x.strip()]
_res = getattr(Solution(), {fn!r})(*_args)
print(json.dumps(_res))
"""


@register
class LiveCodeBench(HFSuite):
    name, bucket, title = "swe.livecodebench_v6", "swe", "LiveCodeBench release v6 (test6.jsonl, 175 problems)"
    repo, files = "livecodebench/code_generation_lite", ["test6.jsonl"]
    source, licence = "hf:livecodebench/code_generation_lite test6.jsonl (harness MIT)", "card 'cc' (version unspecified): eval only"
    eval_only = True
    verifier = "stdin/stdout and LeetCode functional tests (public + private), 6 s/test, stop at first failure"
    n, est_tok, gen = 12, 7000, C.GenConfig(max_tokens=16384, thinking_mode="thinking", reasoning_effort="high")

    def load(self):
        rows = [json.loads(l) for l in open(self.path(self.files[0]))]
        return [{**r, "id": r["question_id"]} for r in rows]

    def prompt(self, it):
        if it["starter_code"]:
            how = f"Complete this starter code:\n```python\n{it['starter_code']}\n```"
        else:
            how = "Read input from stdin and write the answer to stdout."
        return (f"{it['question_content']}\n\n{how}\nReturn the complete Python 3 solution in one ```python block.")

    def wrong(self, it):
        return "```python\nprint(0)\n```" if not it["starter_code"] else "```python\nclass Solution:\n    pass\n```"

    def selftest(self, items):
        """No gold solutions ship with LCB: synthetic stdin + functional items are the positive controls, the real
        items (whose private tests must decode) the negative ones."""
        syn_in = {"id": "_syn_stdin", "starter_code": "", "metadata": "{}", "private_test_cases": "[]",
                  "public_test_cases": json.dumps([{"input": "3\n", "output": "6\n", "testtype": "stdin"},
                                                   {"input": "10\n", "output": "20\n", "testtype": "stdin"}])}
        syn_fn = {"id": "_syn_func", "starter_code": "class Solution:", "metadata": json.dumps({"func_name": "add"}),
                  "private_test_cases": "[]",
                  "public_test_cases": json.dumps([{"input": "1\n2", "output": "3", "testtype": "functional"}])}
        good_in = "```python\nprint(int(input()) * 2)\n```"
        good_fn = "```python\nclass Solution:\n    def add(self, a, b):\n        return a + b\n```"
        out = [(syn_in, {"content": good_in}, True), (syn_in, {"content": "```python\nprint(1)\n```"}, False),
               (syn_fn, {"content": good_fn}, True)]
        for it in items:
            assert len(lcb_tests(it)) > 0, f"{it['id']}: no tests decoded"
            out.append((it, {"content": self.wrong(it)}, False))
        return out

    def score(self, it, text):
        code = V.last_code(V.strip_think(text), ("python", "py", "python3"))
        tests = lcb_tests(it)
        fn = json.loads(it["metadata"] or "{}").get("func_name")
        with tempfile.TemporaryDirectory(prefix="v41lcb_") as d:
            dp = Path(d)
            prog = code + (FUNC_DRIVER.format(fn=fn) if fn else "")
            (dp / "prog.py").write_text(prog)
            for k, t in enumerate(tests):
                stdin = json.dumps(t["input"]) if t.get("testtype") == "functional" else t["input"]
                r = V.run([V.PY, "-I", "prog.py"], dp, timeout=6, stdin=stdin, mem_mb=2048)
                if r["timeout"] or r["rc"] != 0:
                    return verdict(False, k / len(tests), failed=k, n_tests=len(tests), err=(r["stderr"] or "")[-300:])
                want = t["output"]
                if t.get("testtype") == "functional":
                    try:
                        ok = json.loads(r["stdout"].strip()) == json.loads(want)
                    except ValueError:
                        ok = False
                else:
                    ok = V.outputs_match(r["stdout"], want)
                if not ok:
                    return verdict(False, k / len(tests), failed=k, n_tests=len(tests))
        return verdict(True, n_tests=len(tests))


# ----------------------------------------------------------------------------- quant: FinanceReasoning program-of-thought
POT_DRIVER = """
try:
    _a = answer
except NameError:
    _a = solution()
print(repr(_a if isinstance(_a, bool) else float(_a)))
"""


def pot_program(code: str) -> str:
    """Notebook-style programs end in a bare expression: bind it to `answer` (FinanceReasoning golds do this)."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if tree.body and isinstance(tree.body[-1], ast.Expr) and "answer" not in {
            t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}:
        last = tree.body[-1]
        tree.body[-1] = ast.Assign(targets=[ast.Name("answer", ast.Store())], value=last.value, lineno=last.lineno)
        return ast.unparse(ast.fix_missing_locations(tree))
    return code


@register
class FinanceReasoningPoT(HFSuite):
    name, bucket, title = "quant.financereasoning_pot", "quant", "FinanceReasoning hard, program-of-thought (executed Python)"
    repo, files = "BUPT-Reasoning-Lab/FinanceReasoning", ["FinanceReasoning/hard.json"]
    source, licence = "hf:BUPT-Reasoning-Lab/FinanceReasoning hard", "CC-BY-4.0 data (repo unlicensed)"
    verifier, n, est_tok, gen = "execute the model's Python (sets `answer`), numeric rel 1% vs ground_truth", 45, 2000, CODE

    def load(self):
        return [{**r, "id": r["question_id"]} for r in json.load(open(self.path(self.files[0])))]

    def prompt(self, it):
        ctx = f"{it['context']}\n\n" if it.get("context") else ""
        return (f"{ctx}Question: {it['question']}\n\nWrite a Python program that computes the answer and stores the final "
                f"numeric result in a variable named `answer`. Return only the program in one ```python block.")

    def gold(self, it):
        return f"```python\n{it['python_solution']}\n```"

    def score(self, it, text):
        code = V.last_code(V.strip_think(text), ("python", "py"))
        r = V.python_exec(pot_program(code) + "\n" + POT_DRIVER, timeout=30, mem_mb=1024)
        out = (r["stdout"].strip().splitlines() or [""])[-1]
        gt = str(it["ground_truth"]).strip()
        if gt in ("True", "False"):
            return verdict(out == gt, pred=out, gold=gt)
        try:
            p = float(out)
        except ValueError:
            return verdict(False, pred=None, err=r["stderr"][-300:])
        g = float(gt.replace(",", ""))
        return verdict(V.num_close(p, g, rel=0.01, abs_=1e-6), pred=p, gold=g)


# ----------------------------------------------------------------------------- mlsys: KernelBench
KB_INSTR = ("You write custom CUDA kernels to replace the PyTorch operators in the given architecture to get speedups. "
            "You may replace any operators, fuse operators, or change algorithms. Use torch.utils.cpp_extension.load_inline "
            "for the CUDA code. Name the optimized architecture ModelNew. Output the new code in one ```python block; "
            "it must be complete, compile and run. Target GPU: NVIDIA Jetson Thor (sm_110, CUDA 13).")


@register
class KernelBenchL1(Suite):
    name, bucket, title = "mlsys.kernelbench_l1", "mlsys", "KernelBench level 1 (CUDA kernels vs PyTorch reference)"
    source, licence = "git:https://github.com/ScalingIntelligence/KernelBench (KernelBench/level1)", "MIT"
    heavy = True
    modules = ["torch"]
    needs = ["GPU window: correctness + timing run torch on the GPU, problem tensors up to several GiB -> server DOWN, "
             "GPU_WINDOW.lock held by the scorer (run.py rescore)"]
    verifier = ("at generation: KernelBench static anti-hack checker + Python compile; deferred: eval_kernel_against_ref "
                "(5 correctness trials, fp32 tolerance, speedup vs eager)")
    n, est_tok, gen = 12, 7000, C.GenConfig(max_tokens=16384, thinking_mode="thinking", reasoning_effort="high")

    @property
    def repo(self) -> Path:
        return self.dir / "repo"

    def fetch(self):
        d = git_clone(self, "https://github.com/ScalingIntelligence/KernelBench")
        self.mark_fetched({"repo": self.source, "commit": git_head(d)})

    def load(self):
        out = []
        for p in sorted((self.repo / "KernelBench/level1").glob("*.py")):
            out.append({"id": f"L1/{p.stem}", "file": str(p.relative_to(self.repo))})
        return out

    def prompt(self, it):
        ex = self.repo / "src/kernelbench/prompts"
        a, b = (ex / "model_ex_add.py").read_text(), (ex / "model_new_ex_add.py").read_text()
        src = (self.repo / it["file"]).read_text()
        return (f"{KB_INSTR}\n\nExample architecture:\n```python\n{a}\n```\nIts optimized version:\n```python\n{b}\n```\n\n"
                f"Optimize this architecture:\n```python\n{src}\n```")

    def selftest(self, items):
        pos = (self.repo / "src/kernelbench/prompts/model_new_ex_add.py").read_text()
        return [(items[0], {"content": f"```python\n{pos}\n```"}, "static_ok"), (items[0], {"content": self.wrong(items[0])}, False)]

    def static(self, code: str) -> tuple[bool, list]:
        import importlib.util     # by file path: kernelbench/__init__ pulls dotenv/torch, the checker needs only re
        spec = importlib.util.spec_from_file_location("kb_static", self.repo / "src/kernelbench/kernel_static_checker.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        validate_kernel_static = mod.validate_kernel_static
        try:
            compile(code, "<model>", "exec")
        except SyntaxError as e:
            return False, [f"syntax: {e}"]
        if "class ModelNew" not in code:
            return False, ["no class ModelNew"]
        ok, errs, _ = validate_kernel_static(code, backend="cuda", precision="fp32")
        return ok, errs

    def score(self, it, text):
        code = V.last_code(V.strip_think(text), ("python", "py"))
        ok, errs = self.static(code)
        if not ok:
            return verdict(False, static_ok=False, errors=errs[:5])
        can, why = self.can_score()
        if not can:
            return {**pending(why), "static_ok": True}
        return self.gpu_eval(it, code)

    def gpu_eval(self, it, code: str) -> dict:
        """Runs ONLY when heavy_ok(): server down, no lock, >= 40 GiB. One problem per subprocess (CUDA context freed)."""
        ref = (self.repo / it["file"]).read_text()
        # kernelbench/__init__ -> utils imports dotenv/openai/litellm (LLM-provider helpers eval never calls); they are
        # not in the venv, so stub them or every item dies at import (E2 A192p 11-10: 0/100, all ModuleNotFoundError).
        drv = ("import sys, json, types; sys.path.insert(0, %r)\n"
               "for _m in ('dotenv', 'openai', 'litellm'):\n"
               "    try: __import__(_m)\n"
               "    except ImportError:\n"
               "        _s = types.ModuleType(_m); _s.load_dotenv = lambda *a, **k: None\n"
               "        _s.OpenAI = _s.completion = None; sys.modules[_m] = _s\n"
               "from kernelbench.eval import eval_kernel_against_ref\n"
               "r = eval_kernel_against_ref(open('ref.py').read(), open('new.py').read(), num_correct_trials=5,"
               " num_perf_trials=20, measure_performance=True, backend='cuda')\n"
               "print('KBRESULT', json.dumps({'compiled': r.compiled, 'correctness': r.correctness,"
               " 'runtime': r.runtime, 'ref_runtime': getattr(r, 'ref_runtime', None), 'metadata': str(r.metadata)[:500]}))\n"
               % str(self.repo / "src"))
        with tempfile.TemporaryDirectory(prefix="v41kb_") as d:
            dp = Path(d)
            (dp / "ref.py").write_text(ref)
            (dp / "new.py").write_text(code)
            (dp / "drv.py").write_text(drv)
            # load_inline needs ninja (venv bin) and nvcc on PATH; the detached e_window shell has neither.
            cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
            path = os.pathsep.join([str(Path(V.PY).parent), f"{cuda}/bin", os.environ.get("PATH", "/usr/bin:/bin")])
            r = V.run([V.PY, "drv.py"], dp, timeout=900, mem_mb=None,
                      env_extra={"CUDA_VISIBLE_DEVICES": "0", "PATH": path, "CUDA_HOME": cuda})
        m = re.search(r"KBRESULT (\{.*\})", r["stdout"])
        if not m:
            return verdict(False, static_ok=True, err=(r["stderr"] or "")[-500:])
        res = json.loads(m.group(1))
        sp = (res["ref_runtime"] / res["runtime"]) if res.get("ref_runtime") and res.get("runtime") and res["runtime"] > 0 else None
        return verdict(bool(res["correctness"]), static_ok=True, speedup=sp, **{k: res[k] for k in ("compiled", "runtime")})
