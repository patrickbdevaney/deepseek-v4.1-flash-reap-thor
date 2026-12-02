"""Final-answer maths / physics (Math-Verify + SymPy) and RDKit-verified chemistry."""
from __future__ import annotations

import ast
import json
import re

from . import C, V, hf_file, jsonl_rows, parquet_rows, register, verdict
from .qa import HFSuite

MATH = C.GenConfig(max_tokens=16384, thinking_mode="thinking", reasoning_effort="high")
# olympiad suites run at LOW effort so ~10-18 items fit the ~1 GPU-hour bucket budget; masks are ranked relative
# to each other at the same config. `--n` / a HIGH variant can be run for absolute numbers.
MATH_LOW = C.GenConfig(max_tokens=12288, thinking_mode="thinking", reasoning_effort="low")
BOXED = "Reason step by step, then put the final answer inside \\boxed{}."


@register
class AMOBench(HFSuite):
    name, bucket, title = "math.amo", "math", "AMO-Bench (50 original olympiad problems)"
    repo, files = "meituan-longcat/AMO-Bench", ["data/test-00000-of-00001.parquet"]
    source, licence = "hf:meituan-longcat/AMO-Bench test", "MIT"
    verifier, n, est_tok, gen = "Math-Verify (SymPy fallback); answer_type=description items excluded", 10, 4000, MATH_LOW

    def load(self):
        return [{**r, "id": f"amo-{r['question_id']}"} for r in parquet_rows(self.path(self.files[0]))
                if r.get("answer_type") != "description"]

    def prompt(self, it):
        return f"{it['prompt']}\n\n{BOXED}"

    def gold(self, it):
        return f"Therefore the answer is {it['answer'] if '\\boxed' in it['answer'] else '\\boxed{' + it['answer'] + '}'}."

    def score(self, it, text):
        g = V.last_boxed(it["answer"]) or it["answer"]
        return verdict(V.math_equal(V.strip_think(text), g), pred=V.last_boxed(V.strip_think(text)), gold=g)


@register
class IMOAnswerBench(HFSuite):
    name, bucket, title = "math.imo_answerbench", "math", "IMO-AnswerBench-Verified (short-answer olympiad)"
    repo, files = "dots-studio/IMO-AnswerBench-Verified", ["data/imoanswerbench_verified.jsonl"]
    source, licence = "hf:dots-studio/IMO-AnswerBench-Verified", "CC-BY-4.0"
    verifier, n, est_tok, gen = "Math-Verify (symbolic answers ~5-10% may need a judge: counted as fail)", 18, 3000, MATH_LOW

    def load(self):
        return [{**r, "id": r["Problem ID"]} for r in jsonl_rows(self.path(self.files[0]))]

    def prompt(self, it):
        return f"{it['Problem']}\n\n{BOXED}"

    def gold(self, it):
        return f"So the answer is \\boxed{{{it['Short Answer']}}}."

    def score(self, it, text):
        return verdict(V.math_equal(V.strip_think(text), it["Short Answer"]), pred=V.last_boxed(V.strip_think(text)),
                       gold=it["Short Answer"])


def _strip_math_delims(s: str) -> str:
    s = s.strip()
    for a, b in (("\\[", "\\]"), ("\\(", "\\)"), ("$$", "$$"), ("$", "$")):
        if s.startswith(a) and s.endswith(b):
            s = s[len(a):-len(b)].strip()
    return s


def _rhs(s: str) -> str:
    """'v = expr' -> 'expr' (answers are given as equations)."""
    s = _strip_math_delims(s)
    return s.split("=", 1)[1].strip() if s.count("=") == 1 else s


@register
class PHYBench(HFSuite):
    name, bucket, title = "frontier.phybench", "frontier", "PHYBench (symbolic physics answers)"
    repo, files = "Eureka-Lab/PHYBench", ["PHYBench-fullques_v1.json"]
    source, licence = "hf:Eureka-Lab/PHYBench fullques_v1 (100 with answers)", "MIT"
    verifier, n, est_tok, gen = "Math-Verify symbolic equivalence of the RHS (EED partial credit not implemented)", 14, 3500, MATH_LOW

    def load(self):
        return [{**r, "id": f"phy-{r['id']}"} for r in json.load(open(self.path(self.files[0]))) if r.get("answer")]

    def prompt(self, it):
        return (f"{it['content']}\n\nDerive the result. Give the final answer as a single symbolic expression (right-hand "
                f"side only) inside \\boxed{{}}.")

    def gold(self, it):
        return f"\\boxed{{{_rhs(it['answer'])}}}"

    def score(self, it, text):
        g = _rhs(it["answer"])
        p = V.last_boxed(V.strip_think(text))
        return verdict(p is not None and V.math_equal(f"\\boxed{{{_rhs(p)}}}", g), pred=p, gold=g)


@register
class ScienceOlympiad(HFSuite):
    name, bucket, title = "frontier.scienceolympiad", "frontier", "ScienceOlympiad (text-only, machine-checkable answers)"
    repo, files = "ByteDance-Seed/ScienceOlympiad", ["data/test.parquet"]
    source, licence = "hf:ByteDance-Seed/ScienceOlympiad test", "CC0-1.0"
    verifier, n, est_tok, gen = ("Math-Verify; kept only items whose gold parses to one math object and self-verifies "
                                 "(free-text / multi-part answers need a judge and are excluded)"), 14, 3000, MATH_LOW

    def load(self):
        try:
            from math_verify import parse
        except ImportError:
            parse = None
        out = []
        for r in parquet_rows(self.path(self.files[0])):
            if r["image"] not in (None, "None", ""):
                continue
            prob = ast.literal_eval(r["problem"]) if isinstance(r["problem"], str) and r["problem"].startswith("{") else r["problem"]
            prob = prob.get("en") if isinstance(prob, dict) else prob
            a = r["answer"].strip()
            if re.search(r"[A-Za-z]{4,}", re.sub(r"\\[A-Za-z]+", "", a)) or "\n" in a or "," in a:
                continue                                   # words / lists / multi-part: judge territory
            g = _rhs(a)
            if parse is not None:
                if len(parse(f"${g}$")) == 0 or not V.math_equal(f"\\boxed{{{g}}}", g):
                    continue
            out.append({"id": r["problem_id"], "problem": prob, "answer": g, "discipline": r["discipline"]})
        return out

    def prompt(self, it):
        return f"{it['problem']}\n\n{BOXED}"

    def gold(self, it):
        return f"\\boxed{{{it['answer']}}}"

    def score(self, it, text):
        p = V.last_boxed(V.strip_think(text))
        return verdict(p is not None and V.math_equal(f"\\boxed{{{_rhs(p)}}}", it["answer"]), pred=p, gold=it["answer"])


# ----------------------------------------------------------------------------- ether0 (RDKit)
ETHER0_OK = ("product_eval", "formula_eval", "valid_mol_eval", "str_eval", "functional_group_eval")
# sol_eval needs ether0's solubility oracle model, rxn_forward its forward-reaction model: excluded.
# property-cat-safety/* (toxicity, carcinogenicity...) excluded by the lifesci hazard screen.


def _canon(smi: str | None):
    if not smi:
        return None
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        m = Chem.MolFromSmiles(smi.strip())
        return Chem.MolToSmiles(m) if m is not None else None
    except Exception:
        return None


def _formula(smi: str | None):
    try:
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        m = Chem.MolFromSmiles(smi.strip()) if smi else None
        return CalcMolFormula(m) if m is not None else None
    except Exception:
        return None


@register
class Ether0(HFSuite):
    name, bucket, title = "sciences.ether0", "sciences", "ether0-benchmark (molecule answers, RDKit-verified)"
    repo, files = "futurehouse/ether0-benchmark", ["data/test-00000-of-00001.parquet"]
    source, licence = "hf:futurehouse/ether0-benchmark test", "CC-BY-4.0 data (ether0 reward code Apache-2.0)"
    modules = ["rdkit"]
    needs = ["pip: rdkit (installed in .venv)"]
    verifier = ("RDKit canonical-SMILES / formula / validity re-implementation of ether0 rewards; sol_eval, rxn_forward, "
                "functional groups and safety items excluded")
    n, est_tok, gen = 20, 2500, C.GenConfig(max_tokens=8192, thinking_mode="thinking", reasoning_effort="high")

    def load(self):
        out = []
        for r in parquet_rows(self.path(self.files[0])):
            fn, arg, ptype = (r["solution"].split("!:!") + ["", ""])[:3]
            if fn not in ETHER0_OK or ptype.startswith("property-cat-safety"):
                continue
            if fn == "functional_group_eval":
                formula, groups = ast.literal_eval(arg)
                if groups:
                    continue                    # group SMARTS live in the ether0 package; formula-only items kept
                arg = formula
            out.append({"id": f"ether0-{r['id']}", "problem": r["problem"], "fn": fn, "arg": arg, "ptype": ptype,
                        "ideal": r["ideal"]})
        return out

    def prompt(self, it):
        return f"{it['problem']}\n\nGive your final answer as a single SMILES string inside <answer></answer>."

    def gold(self, it):
        g = {"product_eval": it["arg"], "str_eval": it["arg"], "formula_eval": it["arg"],
             "functional_group_eval": it["ideal"], "valid_mol_eval": it["ideal"]}[it["fn"]]
        return f"<answer>{g}</answer>" if g else None     # valid_mol_eval items store no ideal completion

    def wrong(self, it):
        return "<answer>C1CC1N(=O)=O</answer>" if it["fn"] != "valid_mol_eval" else "<answer>not a molecule</answer>"

    def score(self, it, text):
        a = V.tag(V.strip_think(text), "answer")
        fn = it["fn"]
        if fn in ("product_eval", "str_eval"):
            ok = _canon(a) is not None and _canon(a) == _canon(it["arg"])
        elif fn == "formula_eval":
            ok = _formula(a) is not None and _formula(a) == _formula(it["arg"])
        elif fn == "functional_group_eval":
            ok = _formula(a) is not None and _formula(a) == it["arg"]
        else:  # valid_mol_eval: a valid molecule that completes the given prefix
            ok = bool(a) and a.strip().startswith(it["arg"]) and _canon(a) is not None
        return verdict(ok, pred=a, fn=fn, ptype=it["ptype"])
