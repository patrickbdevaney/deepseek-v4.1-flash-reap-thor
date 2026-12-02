"""Structured-output suites: LLVM-IR analysis (CIRBench), HTML tree construction (html5lib-tests), embodied goal
interpretation (EAI), Solidity function generation (SolEval, forge), Lean 4 verified code (VERINA)."""
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import C, V, Suite, git_clone, git_head, hf_file, parquet_rows, pending, register, verdict
from .qa import HFSuite

STRUCT = C.GenConfig(max_tokens=8192, thinking_mode="thinking", reasoning_effort="high")


# ----------------------------------------------------------------------------- systems: CIRBench analysis
@register
class CIRBenchAnalysis(Suite):
    name, bucket, title = "systems.cirbench_analysis", "systems", "CIRBench analysis (LLVM IR alias/loops/domtree/CFG/counts)"
    source, licence = "git:https://github.com/yilingqinghan/CIRBench (cirbench/analysis/bench, 100 cases)", "MIT"
    verifier = ("CIRBench's own metric: JSON exact match vs golden.json (json.dumps sort_keys); no LLVM needed. Transform/"
                "repair/refactor tracks need LLVM 19.1.0 + Alive2 builds (~10 GB) and are not included")
    n, est_tok, gen = 36, 2500, STRUCT

    def fetch(self):
        d = git_clone(self, "https://github.com/yilingqinghan/CIRBench")
        self.mark_fetched({"repo": self.source, "commit": git_head(d)})

    def load(self):
        out = []
        for case in sorted((self.dir / "repo/cirbench/analysis/bench").glob("*/*/case.yaml")):
            d = case.parent
            cid = re.search(r"^id:\s*(\S+)", case.read_text(), re.M)
            out.append({"id": f"{d.parent.name}/{d.name}", "case_id": cid.group(1) if cid else None, "dir": str(d)})
        return out

    def prompt(self, it):
        d = Path(it["dir"])
        return (d / "prompt.txt").read_text().replace("${RAW_IR}", (d / "raw.ll").read_text())

    def _gold(self, it):
        g = json.loads((Path(it["dir"]) / "golden.json").read_text())
        return g if "labels" in g else {"labels": []}

    def gold(self, it):
        return f"<CIR_JSON>{json.dumps(self._gold(it))}</CIR_JSON>"

    def score(self, it, text):
        t = V.strip_think(text)
        body = V.tag(t, "CIR_JSON")
        pred = V.json_loose(body if body is not None else t)
        ok = pred is not None and json.dumps(pred, sort_keys=True) == json.dumps(self._gold(it), sort_keys=True)
        return verdict(ok, unparseable=pred is None, category=it["id"].split("/")[0])


# ----------------------------------------------------------------------------- browser: html5lib tree construction
def parse_dat(text: str) -> list[dict]:
    tests, cur, sec = [], None, None
    for line in text.split("\n"):
        if line.startswith("#data"):
            if cur:
                tests.append(cur)
            cur, sec = {"data": [], "errors": [], "document": [], "flags": set()}, "data"
            continue
        if cur is None:
            continue
        if line.startswith("#") and line[1:].split(" ")[0] in ("errors", "new-errors", "document", "document-fragment",
                                                              "script-on", "script-off"):
            key = line[1:].split(" ")[0]
            if key in ("document-fragment", "script-on"):
                cur["flags"].add(key)
            sec = key if key in ("errors", "document") else "skip"
            continue
        if sec in ("data", "errors", "document"):
            cur[sec].append(line)
    if cur:
        tests.append(cur)
    out = []
    for t in tests:
        doc = "\n".join(t["document"]).rstrip("\n")
        out.append({"data": "\n".join(t["data"]), "document": doc, "flags": sorted(t["flags"])})
    return out


TREE_FMT = """The html5lib-tests tree format: one node per line, each line starts with "| " followed by two spaces per depth
level. Elements are <tag> (foreign elements <svg tag> / <math tag>), attributes are on their own lines under the
element as name="value" (sorted by name), text nodes are "text", comments <!-- text -->, doctypes <!DOCTYPE name>,
template contents appear under a "content" line."""


@register
class Html5libTree(Suite):
    name, bucket, title = "browser.html5lib_tree", "browser", "html5lib-tests tree construction (WHATWG parsing algorithm)"
    source = ("git:https://github.com/web-platform-tests/wpt sparse html/syntax/parsing/resources/*.dat (the html5lib "
              "tree-construction tests, maintained in WPT since 2026; html5lib-tests no longer carries them)")
    licence = "BSD-3-Clause (WPT) / MIT (html5lib-tests origin)"
    verifier = "exact match of the serialized DOM tree (scripting off, fragment/script-on cases excluded)"
    n, est_tok, gen = 40, 1500, STRUCT

    def fetch(self):
        d = self.dir / "wpt"
        if not (d / ".git").exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                            "https://github.com/web-platform-tests/wpt", str(d)], check=True, timeout=1800)
            subprocess.run(["git", "-C", str(d), "sparse-checkout", "set", "html/syntax/parsing"], check=True, timeout=1800)
        self.mark_fetched({"repo": self.source, "commit": git_head(d)})

    def _all(self):
        out = []
        for f in sorted((self.dir / "wpt/html/syntax/parsing/resources").glob("*.dat")):
            for k, t in enumerate(parse_dat(f.read_text(encoding="utf-8", errors="replace"))):
                if t["flags"] or not t["document"]:
                    continue
                out.append({"id": f"{f.stem}#{k}", **{x: t[x] for x in ("data", "document")}})
        return out

    def load(self):
        return [t for t in self._all() if t["id"] != "tests1#0"]       # tests1#0 is the fixed one-shot example

    def prompt(self, it):
        ex = next(t for t in self._all() if t["id"] == "tests1#0")
        return (f"Apply the WHATWG HTML parsing algorithm (scripting disabled) to the input and print the resulting DOM "
                f"tree.\n\n{TREE_FMT}\n\nExample input:\n```html\n{ex['data']}\n```\nExample tree:\n```\n{ex['document']}\n```"
                f"\n\nInput:\n```html\n{it['data']}\n```\nReturn only the tree in one ``` block.")

    def gold(self, it):
        return f"```\n{it['document']}\n```"

    def score(self, it, text):
        t = V.strip_think(text)
        bl = V.code_blocks(t)
        got = bl[-1] if bl else t
        norm = lambda s: [l.rstrip() for l in s.strip("\n").split("\n") if l.strip()]   # noqa: E731
        return verdict(norm(got) == norm(it["document"]))


# ----------------------------------------------------------------------------- robotics: EAI goal interpretation
_ATOM = re.compile(r"([A-Z_]+)\(([^()]*)\)")


def eai_atoms(s: str) -> set[str]:
    out = set()
    for pred, args in _ATOM.findall(s or ""):
        a = ",".join(re.sub(r"\.\d+$", "", x.strip()).lower() for x in args.split(","))
        out.add(f"{pred.upper()}({a})")
    return out


@register
class EAIGoal(HFSuite):
    name, bucket, title = "robotics.eai_goal", "robotics", "Embodied Agent Interface: VirtualHome goal interpretation"
    repo, files = "Inevitablevalor/EmbodiedAgentInterface", ["data/virtualhome-00000-of-00001.parquet"]
    source, licence = "hf:Inevitablevalor/EmbodiedAgentInterface virtualhome (338)", "Apache-2.0 data / MIT code"
    verifier = ("pass = exact set of goal atoms (object ids stripped); score = atom F1. Approximates eai-eval's goal-"
                "interpretation module; the full 4-module symbolic simulator eval needs `pip install eai-eval` (pending)")
    n, est_tok, gen = 50, 1500, C.GenConfig(max_tokens=4096, thinking_mode="thinking", reasoning_effort="low")

    def load(self):
        rows = parquet_rows(self.path(self.files[0]))
        preds = sorted({p for r in rows for p, _ in _ATOM.findall(r["tl_goal"])})
        self._preds = preds
        out = []
        for r in rows:
            objs = re.search(r"\(:objects(.*?)\)", r["transition_model"], re.S)
            names = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", objs.group(1)) if objs else []
            names = [x for x in names if x not in ("character", "object")]
            out.append({"id": f"vh-{r['scene_id']}-{r['task_id']}", "task": r["task_name"],
                        "desc": r["natural_language_description"], "objects": names, "tl_goal": r["tl_goal"], "preds": preds})
        return out

    def prompt(self, it):
        return (f"A household robot in VirtualHome must achieve this task.\nTask: {it['task']}\nDescription: {it['desc']}\n"
                f"Relevant objects: {', '.join(it['objects'])}\nAllowed predicates: {', '.join(it['preds'])}\n\n"
                f"Write the goal as a conjunction of ground predicates over these objects, e.g. "
                f"(ON(light) and ONTOP(cup, table)). Unary predicates take one object, relations two. Return only the "
                f"goal formula inside <goal></goal>.")

    def gold(self, it):
        return f"<goal>{it['tl_goal']}</goal>"

    def score(self, it, text):
        g = eai_atoms(it["tl_goal"])
        p = eai_atoms(V.tag(V.strip_think(text), "goal") or "")
        tp = len(g & p)
        f1 = 2 * tp / (len(g) + len(p)) if (g or p) else 1.0
        return verdict(p == g, f1, n_pred=len(p), n_gold=len(g))


# ----------------------------------------------------------------------------- chain: SolEval (forge)
@register
class SolEval(Suite):
    name, bucket, title = "chain.soleval", "chain", "SolEval (repo-level Solidity function generation, forge test)"
    source, licence = "git:https://github.com/pzy2000/SolEval (data/dataset.json only; repository.zip on demand)", "MIT"
    tools = ["forge"]
    heavy = True
    needs = ["Foundry forge 0.2.0 (2024-12-08; newer versions break the repos' tests) for linux_arm64",
             "repository.zip (1,012 MiB, 28 repos; `run.py fetch chain.soleval --full`)",
             "solc versions cached by forge on first use (network once)"]
    verifier = "splice the generated function into its file (lines start..end), `forge test` in that repo, pass = exit 0"
    n, est_tok, gen = 18, 2500, C.GenConfig(max_tokens=8192, thinking_mode="thinking", reasoning_effort="high")

    def fetch(self, full: bool = False):
        d = self.dir / "data"
        if not (d / "dataset.json").exists():
            tmp = git_clone(self, "https://github.com/pzy2000/SolEval", sub="_clone", blob_limit="20m")
            d.mkdir(parents=True, exist_ok=True)
            for f in ("data/dataset.json", "README.MD", "LICENSE", "run_forge_test.sh"):
                shutil.copy(tmp / f, d / Path(f).name)
            (d / "COMMIT").write_text(git_head(tmp))
            shutil.rmtree(tmp)
        if full and not (self.dir / "repos").exists():
            import urllib.request
            z = self.dir / "repository.zip"
            urllib.request.urlretrieve("https://media.githubusercontent.com/media/pzy2000/SolEval/refs/heads/master/repository.zip", z)
            subprocess.run(["unzip", "-q", str(z), "-d", str(self.dir / "repos")], check=True)
            z.unlink()
        self.mark_fetched({"repo": self.source, "commit": (d / "COMMIT").read_text().strip(), "full": full})

    def load(self):
        data = json.load(open(self.dir / "data/dataset.json"))
        out = []
        for path, fns in data.items():
            for f in fns:
                if not f.get("body") or not f.get("human_labeled_comment"):
                    continue
                out.append({"id": f"{path}::{f['identifier']}::{f['start']}", "path": path, "start": int(f["start"]),
                            "end": int(f["end"]), "body": f["body"], "comment": f["human_labeled_comment"],
                            "sig": f["full_signature"], "cls": f.get("class"), "pragma": (f.get("sol_version") or [""])[0]})
        return out

    def prompt(self, it):
        return (f"Implement this Solidity function of contract `{it['cls']}` ({it['path'].split('/root/')[-1]}).\n"
                f"{it['pragma']}\n\n{it['comment']}\n{it['sig']}\n\nReturn only the complete function definition "
                f"(signature and body) in one ```solidity block.")

    def gold(self, it):
        return f"```solidity\n{it['body']}\n```"

    def score(self, it, text):
        code = V.last_code(V.strip_think(text), ("solidity", "sol"))
        if not re.match(r"\s*(function|constructor|modifier|receive|fallback|/\*\*|//)", code) or "{" not in code:
            return verdict(False, note="no function definition")
        can, why = self.can_score()
        repos = self.dir / "repos"
        if not can or not repos.exists():
            return pending(why or "repository.zip not fetched (--full)")
        rel = it["path"].split("/root/", 1)[-1]
        repo = rel.split("/")[0]
        with tempfile.TemporaryDirectory(prefix="v41sol_") as d:
            work = Path(d) / repo
            shutil.copytree(repos / repo, work, symlinks=True)
            f = Path(d) / rel
            lines = f.read_text().split("\n")
            lines[it["start"] - 1:it["end"]] = code.rstrip("\n").split("\n")
            f.write_text("\n".join(lines))
            r = V.run(["forge", "test"], work, timeout=900, mem_mb=None)
        return verdict(r["rc"] == 0, log=None if r["rc"] == 0 else (r["stdout"] + r["stderr"])[-500:])


# ----------------------------------------------------------------------------- formal: VERINA (Lean 4)
SECTIONS = ("code_aux", "code", "proof_aux", "proof")


def verina_blank(lean: str, keep_proof: bool = False) -> str:
    """Template with the code / proof sections (and their aux) replaced by markers the model fills."""
    for s in SECTIONS:
        if keep_proof and s.startswith("proof"):
            continue
        lean = re.sub(rf"(-- !benchmark @start {s}\b[^\n]*\n)(.*?)(\s*-- !benchmark @end {s}\b)",
                      lambda m, s=s: f"{m.group(1)}  {{{{{s.upper()}}}}}{m.group(3)}", lean, flags=re.S)
    return lean


def verina_section(lean: str, s: str) -> str:
    m = re.search(rf"-- !benchmark @start {s}\b[^\n]*\n(.*?)\s*-- !benchmark @end {s}\b", lean, re.S)
    return m.group(1).strip("\n") if m else ""


def lean_lit(v, ty: str) -> str | None:
    ty = ty.strip()
    if ty in ("Int", "Nat"):
        return f"({int(v)})" if isinstance(v, (int, float)) and float(v).is_integer() else None
    if ty == "Bool":
        return "true" if v else "false"
    if ty == "String":
        return json.dumps(v, ensure_ascii=False)
    if ty == "Char":
        return f"'{v}'" if isinstance(v, str) and len(v) == 1 and v not in "'\\" else None
    m = re.match(r"(List|Array)\s+\(?(.+?)\)?$", ty)
    if m and isinstance(v, list):
        el = [lean_lit(x, m.group(2)) for x in v]
        if any(e is None for e in el):
            return None
        body = ", ".join(el)
        return f"[{body}]" if m.group(1) == "List" else f"#[{body}]"
    return None


@register
class Verina(HFSuite):
    name, bucket, title = "formal.verina", "formal", "VERINA (Lean 4: implementation + proof against a formal spec)"
    repo, files = "sunblaze-ucb/verina", ["data/train-00000-of-00001.parquet"]
    source, licence = "hf:sunblaze-ucb/verina (189) + github sunblaze-ucb/verina lake project", "Apache-2.0"
    tools = ["lake", "lean"]
    heavy = True
    needs = ["elan + the Lean toolchain pinned by sunblaze-ucb/verina/lean-toolchain (linux_aarch64)",
             "Mathlib olean cache for that pin (`lake exe cache get`, ~5-8 GB disk; >1 GiB, fetch in a free window)",
             "RAM: `import Mathlib` takes ~3-5 GiB per lean process -> heavy, scored only with the server down"]
    verifier = ("code_pass: file with the generated code + #guard tests from the dataset compiles; proof_pass: spec theorem "
                "compiles with no sorry/admit/axiom; pass = code_pass (proof_pass reported)")
    n, est_tok, gen = 12, 7000, C.GenConfig(max_tokens=16384, thinking_mode="thinking", reasoning_effort="high")

    def fetch(self):
        super().fetch()
        git_clone(self, "https://github.com/sunblaze-ucb/verina", sub="project")

    def load(self):
        out = []
        for r in parquet_rows(self.path(self.files[0])):
            sig = ast.literal_eval(r["signature"]) if isinstance(r["signature"], str) else r["signature"]
            tests = ast.literal_eval(r["tests"]) if isinstance(r["tests"], str) else r["tests"]
            out.append({"id": r["id"], "description": r["description"], "lean": r["lean_code"], "sig": sig, "tests": tests})
        return out

    def prompt(self, it):
        return (f"{it['description']}\n\nComplete this Lean 4 file. Fill the {{{{CODE}}}} section with the implementation "
                f"(and {{{{CODE_AUX}}}} with any helper definitions, or leave it empty) and the {{{{PROOF}}}} section with a "
                f"proof of the spec theorem ({{{{PROOF_AUX}}}} for helper lemmas).\n\n```lean\n{verina_blank(it['lean'])}\n```\n\n"
                f"Answer with four tagged sections: <code_aux>...</code_aux> <code>...</code> <proof_aux>...</proof_aux> "
                f"<proof>...</proof>.")

    def gold(self, it):
        return "".join(f"<{s}>\n{verina_section(it['lean'], s)}\n</{s}>\n" for s in SECTIONS)

    def assemble(self, it, text: str, with_proof: bool = True) -> str:
        t = V.strip_think(text)
        lean = verina_blank(it["lean"])
        for s in SECTIONS:
            body = V.tag(t, s) or ""
            if s == "proof" and not with_proof:
                body = "sorry"
            lean = lean.replace(f"{{{{{s.upper()}}}}}", body)
        return lean

    def guards(self, it) -> list[str]:
        sig, tests = it["sig"], it["tests"]
        names, types = sig["parameters"]["param_name"], sig["parameters"]["param_type"]
        out = []
        for inp, exp in zip(tests.get("input", []), tests.get("expected", [])):
            args = json.loads(inp) if isinstance(inp, str) else inp
            exp = exp[0] if isinstance(exp, list) and len(exp) == 1 else exp
            lits = [lean_lit(args.get(n), t) for n, t in zip(names, types)]
            e = lean_lit(json.loads(exp) if isinstance(exp, str) and sig["return_type"] != "String" else exp, sig["return_type"])
            if any(x is None for x in lits) or e is None:
                continue
            out.append(f"#guard {sig['name']} {' '.join(lits)} (by sorry) == {e}")
        return out

    def lean_check(self, src: str) -> dict:
        proj = self.dir / "project"
        with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=proj, delete=False) as fh:
            fh.write(src)
            p = Path(fh.name)
        try:
            r = V.run(["lake", "env", "lean", p.name], proj, timeout=600, mem_mb=None)
        finally:
            p.unlink(missing_ok=True)
        return {"ok": r["rc"] == 0 and "error" not in r["stdout"].lower(), "log": (r["stdout"] + r["stderr"])[-600:]}

    def score(self, it, text):
        t = V.strip_think(text)
        if not V.tag(t, "code"):
            return verdict(False, code_pass=False, proof_pass=False, note="no <code> section")
        can, why = self.can_score()
        if not can or not (self.dir / "project").exists():
            return pending(why or "verina lake project not fetched")
        code_src = self.assemble(it, text, with_proof=False) + "\n" + "\n".join(self.guards(it)) + "\n"
        c = self.lean_check(code_src)
        proof = V.tag(t, "proof") or ""
        cheat = re.search(r"\b(sorry|admit|axiom|native_decide)\b", proof + (V.tag(t, "proof_aux") or "") + (V.tag(t, "code_aux") or ""))
        p = self.lean_check(self.assemble(it, text, with_proof=True)) if (c["ok"] and not cheat) else {"ok": False, "log": ""}
        return verdict(c["ok"], code_pass=c["ok"], proof_pass=p["ok"], n_guards=len(self.guards(it)),
                       log=None if c["ok"] else c["log"][-300:])
