"""Suite base class and registry.

A suite is a fixed, deterministic item list plus a prompt builder and a scorer. Item subsets are the first
`n` of `common.stable_order(ids)`, so every mask sees the same items and per-item results pair (McNemar).

Scoring states per item: pass True / False, or pass None with `pending` = why the verifier could not run
now (missing tool, or a heavy verifier while the server holds the memory). `run.py rescore` re-scores
pending items later from the saved responses, without the model.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .. import common as C
from .. import verify as V

REGISTRY: dict[str, "Suite"] = {}


def register(cls):
    inst = cls()
    REGISTRY[inst.name] = inst
    return cls


class Suite:
    name = ""
    bucket = ""
    title = ""
    source = ""            # dataset id / repo URL (+ revision recorded at fetch)
    licence = ""
    eval_only = False      # NC / ND / SA-eval-only / no-train canary: never into calibration or training paths
    verifier = ""
    aarch64 = "native"
    needs: list[str] = []          # human-readable install hints, e.g. "apt: iverilog"
    tools: list[str] = []          # executables the verifier needs (checked with which)
    modules: list[str] = []        # python modules the verifier needs
    heavy = False                  # verifier may use >2 GiB: scored only when common.heavy_ok()
    n = 0                          # default subset size (0 = all items); sized for <= ~1 GPU-hour per bucket
    est_tok = 1000                 # expected completion tokens per item (reasoning + answer), for the runtime estimate
    gen = C.GenConfig()
    system: str | None = None
    custom = False                 # True: not an item loop (guard.toolfmt runs an external check)
    DECODE_TOK_S = 26.0            # spine AR decode (V4.1 zenith: AR 26.35 tok/s); prefill ignored

    def est_minutes(self, n_items: int) -> float:
        return round(n_items * self.est_tok / self.DECODE_TOK_S / 60, 1)

    def gen_for(self, it: dict) -> C.GenConfig:
        """Per-item generation config (only guard.toolcall_parse varies it, by design)."""
        return self.gen

    # ---- data
    @property
    def dir(self) -> Path:
        return C.EVAL_DATA / self.name

    def fetch(self) -> None:
        raise NotImplementedError

    def fetched(self) -> bool:
        return (self.dir / ".fetched").exists()

    def mark_fetched(self, meta: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / ".fetched").write_text(json.dumps({**meta, "at": C.now()}, indent=1))

    def fetch_meta(self) -> dict:
        p = self.dir / ".fetched"
        return json.loads(p.read_text()) if p.exists() else {}

    def load(self) -> list[dict]:
        raise NotImplementedError

    def gold_excluded(self) -> set[str]:
        """Items whose REFERENCE answer fails our verifier in this environment (version drift, cloud-only tests,
        unparseable gold). Written by `run.py dry-run <suite> --items 0`; such items can never be scored fairly."""
        p = self.dir / "gold_exclude.json"
        return set(json.loads(p.read_text())["ids"]) if p.exists() else set()

    def select(self, n: int | None = None, include_broken: bool = False) -> list[dict]:
        items = self.load()
        if not include_broken:
            bad = self.gold_excluded()
            items = [it for it in items if it["id"] not in bad]
        by = {it["id"]: it for it in items}
        if len(by) != len(items):
            raise ValueError(f"{self.name}: duplicate item ids")
        order = C.stable_order(list(by))
        k = len(order) if n == 0 else (n or self.n or len(order))
        return [by[i] for i in order[:k]]

    # ---- model I/O
    def messages(self, it: dict) -> list[dict]:
        m = [{"role": "user", "content": self.prompt(it)}]
        return ([{"role": "system", "content": self.system}] if self.system else []) + m

    def prompt(self, it: dict) -> str:
        raise NotImplementedError

    def tools_schema(self, it: dict) -> list[dict] | None:
        return None

    def gold(self, it: dict) -> str | None:
        """A response that must score pass=True (dry-run stub). None: no gold response exists."""
        return None

    def wrong(self, it: dict) -> str:
        """A response that must score pass=False (dry-run negative control)."""
        return "I am not able to answer this."

    def gold_msg(self, it: dict) -> dict | None:
        g = self.gold(it)
        return None if g is None else {"content": g}

    def selftest(self, items: list[dict]) -> list[tuple[dict, dict, object]]:
        """(item, assistant message, expected pass) triples for --dry-run: gold must pass, wrong must fail.
        A suite without gold responses overrides this with its own positive control."""
        out = []
        for it in items:
            g = self.gold_msg(it)
            if g is not None:
                out.append((it, g, True))
            out.append((it, {"content": self.wrong(it)}, False))
        return out

    # ---- scoring
    def missing(self) -> list[str]:
        miss = [f"tool:{t}" for t in self.tools if not C.which(t)]
        miss += [f"py:{m}" for m in self.modules if not C.have_module(m)]
        return miss

    def can_score(self) -> tuple[bool, str]:
        miss = self.missing()
        if miss:
            return False, "missing " + ",".join(miss)
        if self.heavy:
            ok, why = C.heavy_ok()
            if not ok:
                return False, "heavy verifier deferred: " + why
        ok, why = C.light_ok()
        return (ok, "" if ok else "light verifier refused: " + why)

    def score(self, it: dict, text: str) -> dict:
        raise NotImplementedError

    def score_msg(self, it: dict, msg: dict, finish: str | None = None) -> dict:
        """Score a full assistant message (content + tool_calls). Default: the content only."""
        return self.score(it, msg.get("content") or "")

    def card(self) -> dict:
        return {k: getattr(self, k) for k in ("name", "bucket", "title", "source", "licence", "eval_only", "verifier",
                                               "aarch64", "needs", "heavy", "n", "est_tok")} | {"gen": self.gen.asdict()}


# ----------------------------------------------------------------------------- data helpers
def hf_file(suite: Suite, repo: str, filename: str, revision: str | None = None) -> Path:
    os.environ.pop("HF_XET_HIGH_PERFORMANCE", None)       # rule: never the high-performance xet path
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision, local_dir=suite.dir / "hf"))


def hf_sha(repo: str) -> str | None:
    try:
        from huggingface_hub import HfApi
        return HfApi().dataset_info(repo).sha
    except Exception:
        return None


def git_clone(suite: Suite, url: str, sub: str = "repo", blob_limit: str = "20m") -> Path:
    import subprocess
    d = suite.dir / sub
    if not (d / ".git").exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", f"--filter=blob:limit={blob_limit}", url, str(d)],
                       check=True, timeout=1200)
    return d


def git_head(d: Path) -> str:
    import subprocess
    return subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def parquet_rows(p: Path) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(p).to_pylist()


def jsonl_rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p) if l.strip()]


def pending(why: str) -> dict:
    return {"pass": None, "score": None, "pending": why}


def verdict(ok: bool, score: float | None = None, **detail) -> dict:
    return {"pass": bool(ok), "score": float(ok) if score is None else float(score), **detail}


def load_all() -> dict[str, Suite]:
    from . import code, qa, mathsci, hw, structured, guards  # noqa: F401  (registration side effects)
    return REGISTRY


__all__ = ["Suite", "register", "REGISTRY", "load_all", "hf_file", "hf_sha", "git_clone", "git_head", "parquet_rows",
           "jsonl_rows", "pending", "verdict", "C", "V"]
