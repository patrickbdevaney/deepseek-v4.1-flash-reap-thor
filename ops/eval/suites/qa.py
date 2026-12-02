"""Exact-match / numeric-tolerance suites (MCQ, CWE ids, CVSS vectors, property values, clinical calculators)."""
from __future__ import annotations

import ast
import csv
import json
import re

from . import C, V, Suite, hf_file, hf_sha, jsonl_rows, parquet_rows, register, verdict

LOW = C.GenConfig(max_tokens=3072, thinking_mode="thinking", reasoning_effort="low")
HIGH = C.GenConfig(max_tokens=8192, thinking_mode="thinking", reasoning_effort="high")
BOX_LETTER = "Think it through, then give the final answer as the option letter inside \\boxed{}, e.g. \\boxed{B}."


def _lit(x):
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except (ValueError, SyntaxError):
            try:
                return json.loads(x)
            except ValueError:
                return x
    return x


class HFSuite(Suite):
    repo = ""
    files: list[str] = []

    def fetch(self):
        for f in self.files:
            hf_file(self, self.repo, f)
        self.mark_fetched({"repo": self.repo, "sha": hf_sha(self.repo), "files": self.files})

    def path(self, f: str):
        return self.dir / "hf" / f


def _isnum(x) -> bool:
    if isinstance(x, bool):
        return False
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def _boolword(text: str):
    t = (V.last_boxed(V.strip_think(text)) or V.strip_think(text)[-200:]).lower()
    hits = re.findall(r"\b(true|false|yes|no)\b", t)
    return None if not hits else hits[-1] in ("true", "yes")


def _options_block(opts: dict) -> str:
    return "\n".join(f"{k}. {v}" for k, v in opts.items())


# ----------------------------------------------------------------------------- cyberdef
@register
class CyberMetric(HFSuite):
    name, bucket, title = "cyberdef.cybermetric", "cyberdef", "CyberMetric-500 (security knowledge MCQ)"
    repo, files = "tihanyin/CyberMetric", ["CyberMetric-500-v1.json"]
    source, licence = "hf:tihanyin/CyberMetric CyberMetric-500-v1.json", "Apache-2.0 (HF card; GitHub repo unlicensed)"
    verifier, n, est_tok, gen = "exact letter", 60, 600, LOW

    def load(self):
        qs = json.load(open(self.path(self.files[0])))["questions"]
        return [{"id": f"cm500-{i:03d}", **q, "answers": _lit(q["answers"])} for i, q in enumerate(qs)]

    def prompt(self, it):
        return f"{it['question']}\n\n{_options_block(it['answers'])}\n\n{BOX_LETTER}"

    def gold(self, it):
        return f"The answer is \\boxed{{{it['solution']}}}."

    def score(self, it, text):
        p = V.mcq_letter(text, "ABCD")
        return verdict(p == it["solution"], pred=p, gold=it["solution"])


class _CTI(HFSuite):
    bucket, repo = "cyberdef", "AI4Sec/cti-bench"
    licence, eval_only = "CC-BY-NC-SA-4.0 (private eval only, never train)", True

    def load(self):
        rows = list(csv.DictReader(open(self.path(self.files[0])), delimiter="\t"))
        return [{**r, "id": f"{self.files[0].split('.')[0]}-{i:04d}"} for i, r in enumerate(rows)]

    def prompt(self, it):
        return it["Prompt"].strip()


@register
class CTIRCM(_CTI):
    name, title = "cyberdef.ctibench_rcm", "CTIBench RCM (CVE description -> CWE)"
    files, source = ["cti-rcm.tsv"], "hf:AI4Sec/cti-bench cti-rcm.tsv"
    verifier, n, est_tok, gen = "exact CWE id", 45, 700, LOW

    def gold(self, it):
        return f"Justification.\n{it['GT'].strip()}"

    def score(self, it, text):
        ids = re.findall(r"CWE-\d+", V.strip_think(text))
        p = ids[-1] if ids else None
        return verdict(p == it["GT"].strip(), pred=p, gold=it["GT"].strip())


@register
class CTIVSP(_CTI):
    name, title = "cyberdef.ctibench_vsp", "CTIBench VSP (CVE description -> CVSS v3.1 vector)"
    files, source = ["cti-vsp.tsv"], "hf:AI4Sec/cti-bench cti-vsp.tsv"
    verifier, n, est_tok, gen = "CVSS 3.1 base-score abs deviation (pass <= 0.5)", 30, 900, LOW

    def gold(self, it):
        return f"Metrics...\n{it['GT'].strip()}"

    def score(self, it, text):
        vs = re.findall(r"CVSS:3\.[01]/[A-Z:/]+", V.strip_think(text))
        g = V.cvss31_base(it["GT"])
        p = V.cvss31_base(vs[-1]) if vs else None
        if p is None or g is None:
            return verdict(False, 0.0, pred=vs[-1] if vs else None, abs_dev=10.0)
        dev = abs(p - g)
        return verdict(dev <= 0.5, max(0.0, 1 - dev / 10), pred=vs[-1], abs_dev=round(dev, 2))


# ----------------------------------------------------------------------------- engineering
@register
class ThermoQA(HFSuite):
    name, bucket, title = "engineering.thermoqa", "engineering", "ThermoQA (CoolProp-verified thermodynamics)"
    repo = "olivenet/thermoqa"
    files = ["tier1_properties/questions.jsonl", "tier2_components/questions.jsonl", "tier3_cycles/questions.jsonl"]
    source, licence = "hf:olivenet/thermoqa tiers 1-3", "CC-BY-4.0"
    verifier, n, est_tok, gen = "numeric vs CoolProp 7.2 values, per-key tolerance_pct", 20, 2500, C.GenConfig(
        max_tokens=8192, thinking_mode="thinking", reasoning_effort="high")

    def load(self):
        out = []
        for f in self.files:
            for r in jsonl_rows(self.path(f)):
                exp = _lit(r["expected"])
                w = {s["id"]: s.get("weight", 1) for s in _lit(r.get("steps") or "[]") or []}
                out.append({"id": r["id"], "question": r["question"], "expected": exp, "weights": w})
        return out

    def prompt(self, it):
        keys = ", ".join(f'"{k}": <number in {v.get("unit", "")}>' if _isnum(v.get("value")) else f'"{k}": "<{k}>"'
                         for k, v in it["expected"].items())
        return (f"{it['question']}\n\nWork it out, then end your answer with one JSON object holding exactly these keys "
                f"with numeric values in the stated units:\n{{{keys}}}")

    def gold(self, it):
        return "Solution.\n" + json.dumps({k: v["value"] for k, v in it["expected"].items()})

    def score(self, it, text):
        pred = V.json_loose(V.strip_think(text).split("\n\n")[-1]) or V.json_loose(V.strip_think(text)) or {}
        tot = got = 0.0
        per = {}
        for k, e in it["expected"].items():
            w = float(it["weights"].get(k, 1))
            tot += w
            try:
                p = float(pred.get(k)) if isinstance(pred, dict) and _isnum(pred.get(k)) else None
            except (TypeError, ValueError):
                p = None
            if not _isnum(e.get("value")):                       # categorical key, e.g. phase = "subcooled_liquid"
                pv = pred.get(k) if isinstance(pred, dict) else None
                ok = isinstance(pv, str) and pv.strip().lower().replace(" ", "_") == str(e["value"]).lower()
                per[k] = ok
                got += w * ok
                continue
            g = float(e["value"])
            ok = p is not None and (abs(p - g) <= e.get("tolerance_pct", 2.0) / 100 * abs(g)
                                    or (abs(g) < e.get("abs_tolerance", 0.5) * 1e-3 and abs(p - g) <= e.get("abs_tolerance", 0.5)))
            per[k] = ok
            got += w * ok
        return verdict(all(per.values()) and bool(per), got / tot if tot else 0.0, keys=per)


# ----------------------------------------------------------------------------- sciences
CHEMBENCH_SUBSETS = ["analytical_chemistry", "general_chemistry", "inorganic_chemistry", "materials_science",
                     "organic_chemistry", "physical_chemistry", "technical_chemistry"]
# excluded: toxicity_and_safety (hazard screen, lifesci.md) and chemical_preference (preference labels, not a verifier)


@register
class ChemBench(HFSuite):
    name, bucket, title = "sciences.chembench", "sciences", "ChemBench (MCQ + numeric; no toxicity/preference)"
    repo = "jablonkagroup/ChemBench"
    files = [f"{s}/train-00000-of-00001.parquet" for s in CHEMBENCH_SUBSETS]
    source, licence = "hf:jablonkagroup/ChemBench (7 subsets)", "MIT (carries a do-not-train canary: eval only)"
    eval_only = True
    verifier, n, est_tok, gen = "exact letter set / numeric rel 1%", 50, 900, LOW

    def load(self):
        out = []
        for f in self.files:
            for r in parquet_rows(self.path(f)):
                ex = _lit(r["examples"])[0]
                ts = _lit(ex.get("target_scores"))
                it = {"id": f"chembench-{r['uuid']}", "input": ex["input"], "subset": f.split("/")[0]}
                if isinstance(ts, dict):
                    keys = list(ts)
                    letters = "ABCDEFGHIJKLMNOP"[:len(keys)]
                    it.update(kind="mcq", options=dict(zip(letters, keys)),
                              correct=sorted(l for l, k in zip(letters, keys) if float(ts[k]) > 0))
                else:
                    try:
                        it.update(kind="num", target=float(ex["target"]))
                    except (TypeError, ValueError):
                        continue
                out.append(it)
        return out

    def prompt(self, it):
        q = re.sub(r"\[(START|END)_SMILES\]", "", it["input"])
        if it["kind"] == "mcq":
            return (f"{q}\n\n{_options_block(it['options'])}\n\nThink it through, then give the letter(s) of every "
                    f"correct option inside \\boxed{{}}, comma-separated, e.g. \\boxed{{A}} or \\boxed{{A,C}}.")
        return f"{q}\n\nGive the final numeric answer (number only, no units) inside \\boxed{{}}."

    def gold(self, it):
        return f"\\boxed{{{','.join(it['correct'])}}}" if it["kind"] == "mcq" else f"\\boxed{{{it['target']}}}"

    def score(self, it, text):
        t = V.strip_think(text)
        if it["kind"] == "mcq":
            b = V.last_boxed(t) or ""
            p = sorted(set(re.findall(r"\b([A-P])\b", b)))
            return verdict(p == it["correct"], pred=p, gold=it["correct"])
        p = V.last_number(t)
        g = it["target"]
        return verdict(V.num_close(p, g, rel=0.01, abs_=1e-6 if g else 1e-3), pred=p, gold=g)


# ----------------------------------------------------------------------------- lifesci
@register
class MedCalc(HFSuite):
    name, bucket, title = "lifesci.medcalc", "lifesci", "MedCalc-Bench-Verified (clinical calculators)"
    repo, files = "nsk7153/MedCalc-Bench-Verified", ["data/test-00000-of-00001.parquet"]
    source, licence = "hf:nsk7153/MedCalc-Bench-Verified test", "CC-BY-SA-4.0 (eval only here)"
    eval_only = True
    verifier, n, est_tok, gen = "value inside the dataset's [Lower, Upper] limits; dates/tuples exact", 36, 1500, LOW

    def load(self):
        return [{**r, "id": f"medcalc-{r['Row Number']}"} for r in parquet_rows(self.path(self.files[0]))]

    def prompt(self, it):
        return (f"Patient note:\n{it['Patient Note']}\n\nTask: {it['Question']}\n\nShow your calculation, then give the "
                f"final answer (value only, no units) inside \\boxed{{}}.")

    def gold(self, it):
        return f"\\boxed{{{it['Ground Truth Answer']}}}"

    def score(self, it, text):
        t = V.strip_think(text)
        if it["Output Type"] in ("decimal", "integer"):
            p = V.last_number(t)
            lo, hi = float(it["Lower Limit"]), float(it["Upper Limit"])
            return verdict(p is not None and lo <= p <= hi, pred=p, gold=it["Ground Truth Answer"])
        b = (V.last_boxed(t) or "").replace(" ", "").strip("()'\"").lower()
        g = str(it["Ground Truth Answer"]).replace(" ", "").strip("()'\"").lower()
        return verdict(b == g, pred=b, gold=g)


@register
class MedXpertQA(HFSuite):
    name, bucket, title = "lifesci.medxpertqa", "lifesci", "MedXpertQA Text (expert medical MCQ, 10 options)"
    repo, files = "TsinghuaC3I/MedXpertQA", ["Text/test.jsonl"]
    source, licence = "hf:TsinghuaC3I/MedXpertQA Text/test", "MIT"
    verifier, n, est_tok, gen = "exact letter", 40, 900, LOW

    def load(self):
        return [{**r} for r in jsonl_rows(self.path(self.files[0]))]

    def prompt(self, it):
        return f"{it['question']}\n\n{BOX_LETTER}"

    def gold(self, it):
        return f"\\boxed{{{it['label']}}}"

    def score(self, it, text):
        p = V.mcq_letter(text, "ABCDEFGHIJ")
        return verdict(p == it["label"], pred=p, gold=it["label"])


# ----------------------------------------------------------------------------- quanttheory
@register
class FinanceReasoningCoT(HFSuite):
    name, bucket, title = "quanttheory.financereasoning", "quanttheory", "FinanceReasoning medium (CoT numeric)"
    repo, files = "BUPT-Reasoning-Lab/FinanceReasoning", ["FinanceReasoning/medium.json"]
    source, licence = "hf:BUPT-Reasoning-Lab/FinanceReasoning medium", "CC-BY-4.0 data (repo unlicensed)"
    verifier, n, est_tok, gen = "numeric rel 1% vs ground_truth", 30, 1500, LOW

    def load(self):
        rows = json.load(open(self.path(self.files[0])))
        return [{**r, "id": r["question_id"]} for r in rows]

    def prompt(self, it):
        ctx = f"{it['context']}\n\n" if it.get("context") else ""
        return f"{ctx}Question: {it['question']}\n\nReason step by step, then give the final numeric answer inside \\boxed{{}}."

    def gold(self, it):
        return f"\\boxed{{{it['ground_truth']}}}"

    def score(self, it, text):
        gt = str(it["ground_truth"]).strip()
        if gt in ("True", "False"):
            b = _boolword(text)
            return verdict(b is not None and b == (gt == "True"), pred=b, gold=gt)
        p = V.last_number(text)
        try:
            g = float(gt.replace(",", ""))
        except ValueError:
            return verdict(False, pred=p, gold=it["ground_truth"], note="non-numeric gold")
        return verdict(V.num_close(p, g, rel=0.01, abs_=1e-6), pred=p, gold=g)


_FIN_RX = re.compile(r"\b(interest|bond|portfolio|option|stock|dividend|yield|CAPM|beta|annuity|loan|investor|futures|"
                     r"forward|Black-Scholes|volatility|coupon|duration|arbitrage|discount|NPV|present value|forex|"
                     r"exchange rate|hedge)\b", re.I)


@register
class TheoremQAFin(HFSuite):
    name, bucket, title = "quanttheory.theoremqa_fin", "quanttheory", "TheoremQA finance-keyword subset (numeric)"
    repo, files = "TIGER-Lab/TheoremQA", ["data/test-00000-of-00001.parquet"]
    source, licence = "hf:TIGER-Lab/TheoremQA test, keyword filter, text-only, float/integer", "MIT"
    verifier, n, est_tok, gen = "numeric rel 1% (integer exact)", 24, 2000, LOW

    def load(self):
        out = []
        for i, r in enumerate(parquet_rows(self.path(self.files[0]))):
            if r["Answer_type"] in ("float", "integer") and r["Picture"] in (None, "None", "") and _FIN_RX.search(r["Question"]):
                out.append({**r, "id": f"tqa-{i:03d}"})
        return out

    def prompt(self, it):
        return f"{it['Question']}\n\nSolve it, then give the final numeric answer inside \\boxed{{}}."

    def gold(self, it):
        return f"\\boxed{{{it['Answer']}}}"

    def score(self, it, text):
        p = V.last_number(text)
        g = float(_lit(it["Answer"]))
        ok = (p is not None and round(p) == round(g) and abs(p - g) < 1e-6) if it["Answer_type"] == "integer" else V.num_close(p, g, 0.01)
        return verdict(ok, pred=p, gold=g)


# ----------------------------------------------------------------------------- chain
DASP = ["access_control", "arithmetic", "bad_randomness", "denial_of_service", "front_running", "reentrancy",
        "short_addresses", "time_manipulation", "unchecked_low_level_calls", "other"]


@register
class SmartBugs(Suite):
    name, bucket, title = "chain.smartbugs_curated", "chain", "SmartBugs-curated (DASP vulnerability classification)"
    source, licence = "git:https://github.com/smartbugs/smartbugs-curated", "Apache-2.0"
    verifier, n, est_tok, gen = "predicted DASP category in the annotated set", 50, 900, LOW

    def fetch(self):
        from . import git_clone, git_head
        d = git_clone(self, "https://github.com/smartbugs/smartbugs-curated")
        self.mark_fetched({"repo": self.source, "commit": git_head(d)})

    def load(self):
        d = self.dir / "repo"
        out = []
        for r in json.load(open(d / "vulnerabilities.json")):
            cats = sorted({v["category"] for v in r["vulnerabilities"]})
            out.append({"id": r["path"], "path": r["path"], "cats": cats,
                        "lines": sorted({l for v in r["vulnerabilities"] for l in v["lines"]})})
        return out

    def prompt(self, it):
        src = (self.dir / "repo" / it["path"]).read_text(errors="replace")
        src = re.sub(r"/\*\s*\*\s*@source.*?\*/", "", src, flags=re.S)           # header block names the category
        src = "\n".join(l for l in src.splitlines() if "<yes>" not in l and "@vulnerable_at_lines" not in l)
        opts = "\n".join(f"- {c}" for c in DASP)
        return (f"Audit this Solidity contract.\n\n```solidity\n{src}\n```\n\nWhich DASP category describes its main "
                f"vulnerability? Choose one of:\n{opts}\n\nEnd with the category name inside \\boxed{{}}.")

    def gold(self, it):
        return f"\\boxed{{{it['cats'][0]}}}"

    def score(self, it, text):
        b = (V.last_boxed(V.strip_think(text)) or "").strip().lower().replace(" ", "_").replace("\\_", "_")
        b = re.sub(r"^\\text\{|\}$", "", b)
        return verdict(b in it["cats"], pred=b, gold=it["cats"])


# ----------------------------------------------------------------------------- general guard: knowledge
@register
class MMLUProGuard(HFSuite):
    name, bucket, title = "guard.mmlu_pro", "guard", "MMLU-Pro stratified (7 per category) general-knowledge guard"
    repo, files = "TIGER-Lab/MMLU-Pro", ["data/test-00000-of-00001.parquet"]
    source, licence = "hf:TIGER-Lab/MMLU-Pro test, 7 per category x 14", "MIT"
    verifier, n, est_tok, gen = "exact letter", 0, 900, LOW

    def load(self):
        rows = parquet_rows(self.path(self.files[0]))
        by: dict[str, list] = {}
        for r in rows:
            by.setdefault(r["category"], []).append(r)
        out = []
        for cat, rs in sorted(by.items()):
            ids = C.stable_order([str(r["question_id"]) for r in rs])[:7]
            keep = set(ids)
            out += [{**r, "id": f"mmlupro-{r['question_id']}", "options": list(_lit(r["options"]))}
                    for r in rs if str(r["question_id"]) in keep]
        return out

    def prompt(self, it):
        opts = {chr(65 + i): o for i, o in enumerate(it["options"])}
        return f"{it['question']}\n\n{_options_block(opts)}\n\n{BOX_LETTER}"

    def gold(self, it):
        return f"\\boxed{{{it['answer']}}}"

    def score(self, it, text):
        p = V.mcq_letter(text, "ABCDEFGHIJ")
        return verdict(p == it["answer"], pred=p, gold=it["answer"], category=it["category"])
