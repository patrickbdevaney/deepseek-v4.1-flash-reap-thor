"""Hardware suites: RTL (iverilog simulation against reference testbenches) and analog (PySpice + ngspice)."""
from __future__ import annotations

import csv
import re
import tempfile
from pathlib import Path

from . import C, V, Suite, git_clone, git_head, parquet_rows, pending, register, verdict
from .qa import HFSuite

RTL = C.GenConfig(max_tokens=8192, thinking_mode="thinking", reasoning_effort="high")


def iverilog_sim(files: dict[str, str], top_order: list[str], timeout: float = 60) -> dict:
    with tempfile.TemporaryDirectory(prefix="v41rtl_") as d:
        dp = Path(d)
        for k, v in files.items():
            (dp / k).write_text(v)
        c = V.run(["iverilog", "-g2012", "-o", "sim.vvp", *top_order], dp, timeout=timeout, mem_mb=2048)
        if c["rc"] != 0:
            return {"compiled": False, "log": (c["stderr"] or c["stdout"])[-800:]}
        s = V.run(["vvp", "-n", "sim.vvp"], dp, timeout=timeout, mem_mb=2048)
        return {"compiled": True, "timeout": s["timeout"], "log": s["stdout"][-4000:] + s["stderr"][-1000:]}


@register
class VerilogEvalV2(HFSuite):
    name, bucket, title = "rtl.verilogeval_v2", "rtl", "VerilogEval v2 spec-to-RTL (156)"
    repo, files = "xyjoey/VerilogEval-v2-EXT", ["data/test-00000-of-00001.parquet"]
    source, licence = "hf:xyjoey/VerilogEval-v2-EXT (source == VerilogEval-v2; = NVlabs/verilog-eval v2 spec-to-rtl)", "MIT"
    tools = ["iverilog", "vvp"]
    needs = ["apt: iverilog (12.0 on Ubuntu 24.04 arm64)"]
    verifier = "iverilog -g2012 + vvp: 'Total mismatched samples is 0' vs RefModule (saturated + contaminated: continuity only)"
    n, est_tok, gen = 20, 2500, RTL

    def load(self):
        return [{**r, "id": r["task_id"]} for r in parquet_rows(self.path(self.files[0])) if r["source"] == "VerilogEval-v2"]

    def prompt(self, it):
        return (f"{it['prompt'].strip()}\n\nWrite the Verilog for module TopModule. Return only the complete module in one "
                f"```verilog block.")

    def gold(self, it):
        return "```verilog\n" + it["ref"].replace("RefModule", "TopModule") + "\n```"

    def wrong(self, it):
        return "```verilog\nmodule TopModule();\nendmodule\n```"

    def score(self, it, text):
        code = V.last_code(V.strip_think(text), ("verilog", "systemverilog", "sv", "v"))
        r = iverilog_sim({"test.sv": it["test"], "ref.sv": it["ref"], "top.sv": code}, ["test.sv", "ref.sv", "top.sv"])
        if not r["compiled"]:
            return verdict(False, compiled=False, log=r["log"][-400:])
        m = re.search(r"Total mismatched samples is (\d+) out of (\d+)", r["log"])
        ok = bool(m) and int(m.group(1)) == 0 and int(m.group(2)) > 0
        return verdict(ok, compiled=True, mismatches=m.group(0) if m else None)


@register
class RTLLM(Suite):
    name, bucket, title = "rtl.rtllm", "rtl", "RTLLM v2 (50 designs, functional testbenches)"
    source, licence = "git:https://github.com/hkust-zhiyao/RTLLM", "MIT"
    tools = ["iverilog", "vvp"]
    needs = ["apt: iverilog"]
    verifier = "iverilog testbench prints 'Your Design Passed' (PPA via Design Compiler not ported; yosys could replace it)"
    n, est_tok, gen = 14, 3500, RTL

    def fetch(self):
        d = git_clone(self, "https://github.com/hkust-zhiyao/RTLLM")
        self.mark_fetched({"repo": self.source, "commit": git_head(d)})

    def load(self):
        out = []
        for desc in sorted((self.dir / "repo").rglob("design_description.txt")):
            d = desc.parent
            if any(p.startswith("_") for p in d.relative_to(self.dir / "repo").parts):
                continue
            ref = next(iter(sorted(d.glob("verified_*.v"))), None)
            tb = d / "testbench.v"
            if ref is None or not tb.exists():
                continue
            out.append({"id": d.name, "dir": str(d.relative_to(self.dir / "repo")), "module": ref.stem[len("verified_"):]})
        return out

    def _p(self, it, f):
        return (self.dir / "repo" / it["dir"] / f)

    def prompt(self, it):
        return (f"{self._p(it, 'design_description.txt').read_text().strip()}\n\nReturn the complete Verilog module "
                f"`{it['module']}` in one ```verilog block.")

    def gold(self, it):
        return "```verilog\n" + self._p(it, f"verified_{it['module']}.v").read_text() + "\n```"

    def wrong(self, it):
        return f"```verilog\nmodule {it['module']}();\nendmodule\n```"

    def score(self, it, text):
        code = V.last_code(V.strip_think(text), ("verilog", "systemverilog", "sv", "v"))
        files = {"testbench.v": self._p(it, "testbench.v").read_text(), f"{it['module']}.v": code}
        for extra in self._p(it, "").glob("*.dat"):           # memory init files read by some testbenches
            files[extra.name] = extra.read_text()
        r = iverilog_sim(files, ["testbench.v", f"{it['module']}.v"])
        ok = r["compiled"] and "Your Design Passed" in r["log"]
        return verdict(ok, compiled=r["compiled"], log=None if ok else r["log"][-300:])


# ----------------------------------------------------------------------------- engineering: AnalogCoder
CHECKED_TYPES = ("CurrentMirror", "Amplifier", "Opamp", "Inverter")


@register
class AnalogCoder(Suite):
    name, bucket, title = "engineering.analogcoder", "engineering", "AnalogCoder (24 analog circuits, PySpice/ngspice)"
    source, licence = "git:https://github.com/laiyao1/AnalogCoder", "MIT"
    modules = ["PySpice"]
    tools = ["ngspice"]
    needs = ["apt: ngspice libngspice0-dev (ngspice 42 in Ubuntu arm64)", "pip: PySpice>=1.5 (small, pure python)"]
    verifier = ("ported AnalogCoder check_function: simulate the generated PySpice circuit; Amplifier/Opamp/Inverter/"
                "CurrentMirror get their problem_check functional test, other types pass when the netlist simulates and "
                "exposes the required I/O nodes")
    n, est_tok, gen = 12, 3000, C.GenConfig(max_tokens=12288, thinking_mode="thinking", reasoning_effort="high")

    def fetch(self):
        d = git_clone(self, "https://github.com/laiyao1/AnalogCoder")
        self.mark_fetched({"repo": self.source, "commit": git_head(d)})

    def load(self):
        rows = list(csv.DictReader(open(self.dir / "repo/problem_set.tsv"), delimiter="\t"))
        return [{**r, "id": f"p{r['Id']}"} for r in rows]

    def prompt(self, it):
        t = (self.dir / "repo/prompt_template.md").read_text()
        return t.replace("[TASK]", it["Circuit"]).replace("[INPUT]", it["Input"]).replace("[OUTPUT]", it["Output"])

    def gold(self, it):
        p = self.dir / "repo/sample_design" / f"{it['id']}.py"
        return f"```python\n{p.read_text()}\n```" if p.exists() else None

    def extract(self, text: str) -> str:
        code = V.last_code(V.strip_think(text), ("python", "py"))
        code = "\n".join(l for l in code.splitlines() if l.strip())
        for imp in ("from PySpice.Unit import *", "from PySpice.Spice.Netlist import Circuit"):
            if imp not in code:
                code = imp + "\n" + code
        out = []
        for line in code.splitlines():
            out.append(line)
            if "circuit.simulator()" in line:
                break
        return "\n".join(out) + "\n"

    def score(self, it, text):
        miss = self.missing()
        if miss:
            return pending("missing " + ",".join(miss))
        code = self.extract(text)
        ty = it["Type"]
        if ty in ("Amplifier", "Opamp"):
            lines = []
            for line in code.splitlines():
                if line.startswith("circuit.V") and "vin" in line.lower():
                    parts = line.split("#")[0].strip().rstrip(")").split(",")
                    raw = parts[-1].strip().strip("\"'")
                    volt = raw.split(" ")[1] if "dc" in raw.lower() else raw
                    parts[-1] = f' "dc {volt} ac 1u"'
                    line = ",".join(parts) + ")"
                lines.append(line)
            code = "\n".join(lines) + "\n"
        if ty in CHECKED_TYPES:
            code += "\n" + (self.dir / "repo/problem_check" / f"{ty}.py").read_text()
        else:
            nodes = [n.strip().lower() for n in (it["Input"] + "," + it["Output"]).split(",") if n.strip()]
            code += ("\nanalysis = simulator.operating_point()\n_n = {str(x).lower() for x in analysis.nodes}\n"
                     f"_need = {nodes!r}\nimport sys\nsys.exit(0 if all(x in _n for x in _need) else 3)\n")
        r = V.python_exec(code, timeout=120, mem_mb=2048)
        return verdict(r["rc"] == 0, type=ty, checked=ty in CHECKED_TYPES, log=None if r["rc"] == 0 else (r["stdout"] + r["stderr"])[-400:])
