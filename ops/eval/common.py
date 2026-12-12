"""Shared plumbing for the E-phase eval harness (docs/domain/PLAN.md, phases E / E3).

Stdlib only (plus ops.lib.env for paths), so the driver runs beside a live model server.

* `Server`: OpenAI-compatible client for cuda/build/v41_server (/v1/chat/completions with
  `thinking_mode`, `reasoning_effort`, OpenAI tool calls) plus served-identity checks.
* `GenConfig`: the PINNED generation config. Every result file records it, and `compare` refuses
  to pair two runs whose configs differ (memory notes: eval-pin-generation-config,
  eval-seqmax-perturbs-greedy-output).
* `mem_state` / `heavy_ok`: the Thor memory guard. A step that may use >2 GiB of RAM runs only
  when GPU_WINDOW.lock is absent, no v41_server runs and MemAvailable >= 40 GiB.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ops.lib import env  # noqa: E402

REPO = env.REPO
WORK = env.WORK
EVAL_DATA = Path(os.environ.get("V41_EVAL_DATA", WORK / "eval_data"))
RESULTS = Path(os.environ.get("V41_EVAL_RESULTS", WORK / "eval_results"))
LOCK = WORK / "GPU_WINDOW.lock"
HARNESS_VERSION = "e1"          # bump when a prompt, extractor or scorer changes: results are only comparable within a version

LIGHT_MIN_AVAIL_GIB = 2.5       # below this even a light verifier subprocess is refused (the server lives here too)
HEAVY_MIN_AVAIL_GIB = 40.0


# ----------------------------------------------------------------------------- memory guard
def mem_avail_gib() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def server_running() -> bool:
    r = subprocess.run(["pgrep", "-x", "v41_server"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def mem_state() -> dict:
    return {"lock": LOCK.exists(), "v41_server": server_running(), "mem_avail_gib": round(mem_avail_gib(), 1)}


def heavy_ok() -> tuple[bool, str]:
    """True only when a >2 GiB step is allowed (the three checks of the Thor memory rule)."""
    s = mem_state()
    why = []
    if s["lock"]:
        why.append(f"{LOCK} present")
    if s["v41_server"]:
        why.append("v41_server running")
    if s["mem_avail_gib"] < HEAVY_MIN_AVAIL_GIB:
        why.append(f"MemAvailable {s['mem_avail_gib']} GiB < {HEAVY_MIN_AVAIL_GIB}")
    return (not why), "; ".join(why)


def light_ok() -> tuple[bool, str]:
    a = mem_avail_gib()
    return (a >= LIGHT_MIN_AVAIL_GIB), f"MemAvailable {a:.1f} GiB"


def which(tool: str) -> str | None:
    return shutil.which(tool) or (str(Path.home() / ".cargo/bin" / tool) if (Path.home() / ".cargo/bin" / tool).exists() else None)


def have_module(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


# ----------------------------------------------------------------------------- generation config
@dataclass(frozen=True)
class GenConfig:
    max_tokens: int = 2048
    thinking_mode: str = "chat"          # "chat" | "thinking"
    reasoning_effort: str | None = None  # pinned explicitly in thinking mode ("high" = server default 75)
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0

    def body(self) -> dict:
        b = {"max_tokens": self.max_tokens, "temperature": self.temperature, "top_p": self.top_p, "seed": self.seed,
             "thinking_mode": self.thinking_mode, "stream": False}
        if self.thinking_mode == "thinking":
            b["reasoning_effort"] = self.reasoning_effort or "high"
        return b

    def asdict(self) -> dict:
        d = asdict(self)
        if self.thinking_mode == "thinking" and not d["reasoning_effort"]:
            d["reasoning_effort"] = "high"
        return d


# ----------------------------------------------------------------------------- server client
class IdentityError(RuntimeError):
    pass


class Server:
    def __init__(self, url: str, timeout: float = 1800.0, return_token_ids: bool = False):
        """return_token_ids: send `"return_token_ids": true` in every chat request. Only for a v41_server that carries
        the E2 token-id patch (~/v41-s5 branch engine-g2-raw-ids, db7558d): it then returns prompt_token_ids,
        choices[0].token_ids and choices[0].token_ms (ATTESTATION E2). The client has no other knowledge of which
        backend it talks to, so this is an explicit opt-in; off = request bodies byte-identical to before."""
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.return_token_ids = return_token_ids

    def _get(self, path: str, timeout: float = 30.0) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            return json.loads(r.read())

    def identity(self) -> dict:
        """Served model id from /v1/models plus /health (seqmax and context perturb greedy output)."""
        models = self._get("/v1/models")
        ids = [m.get("id") for m in models.get("data", [])]
        try:
            health = self._get("/health")
        except Exception as e:  # /health is ours; a foreign server may lack it
            health = {"error": f"{type(e).__name__}: {e}"}
        return {"model_ids": ids, "health": health}

    def assert_identity(self, expect: str) -> dict:
        ident = self.identity()
        if ident["model_ids"] != [expect]:
            raise IdentityError(f"served model ids {ident['model_ids']} != expected [{expect!r}] "
                                f"(orphaned or wrong server? see memory note eval-orphaned-server-trap)")
        self.model = expect     # request model = asserted id: servers that echo the request field (v41 chat path) match it
        return ident

    def chat(self, messages: list[dict], gen: GenConfig, tools: list[dict] | None = None, model: str | None = None) -> dict:
        body = {"model": model or getattr(self, "model", None) or "local", "messages": messages, **gen.body()}
        if tools:
            body["tools"] = tools
        if self.return_token_ids:
            body["return_token_ids"] = True
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:400]!r}") from None
        out["_latency_s"] = round(time.time() - t0, 3)
        return out


class StubServer:
    """--dry-run model: answers each item with the suite's gold response (or a known-wrong one), so loaders,
    extractors and scorers are validated end to end on CPU without a model."""

    def __init__(self, model_id: str = "stub-gold"):
        self.model_id = model_id
        self.next_text: str = ""
        self.next_tool_calls: list | None = None

    def identity(self) -> dict:
        return {"model_ids": [self.model_id], "health": {"status": "stub", "model": self.model_id, "seqmax": None}}

    def assert_identity(self, expect: str) -> dict:
        ident = self.identity()
        if ident["model_ids"] != [expect]:
            raise IdentityError(f"stub id {ident['model_ids']} != {expect!r}")
        return ident

    def chat(self, messages, gen, tools=None, model="local") -> dict:
        msg = {"role": "assistant", "content": self.next_text}
        if self.next_tool_calls:
            msg["tool_calls"] = self.next_tool_calls
        return {"model": self.model_id, "choices": [{"message": msg, "finish_reason": "tool_calls" if self.next_tool_calls else "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "_latency_s": 0.0}


# ----------------------------------------------------------------------------- results
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stable_order(ids: list[str], salt: str = "v41-eval") -> list[str]:
    """Deterministic, content-independent subset order: the first n of this order is the suite's fixed
    subset, identical for every mask, so per-item results pair across masks (McNemar)."""
    return sorted(ids, key=lambda i: hashlib.sha1(f"{salt}:{i}".encode()).hexdigest())


class ResultWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a")

    def write(self, rec: dict) -> None:
        self.fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self.fh.flush()
        os.fsync(self.fh.fileno())

    def close(self) -> None:
        self.fh.close()


def read_results(path: Path) -> tuple[dict, list[dict], dict | None]:
    head, items, summ = None, [], None
    for line in open(path):
        r = json.loads(line)
        t = r.get("type")
        if t == "header":
            head = r
        elif t == "item":
            items.append(r)
        elif t == "summary":
            summ = r
    return head, items, summ


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (round(c - h, 4), round(c + h, 4))


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


__all__ = ["REPO", "WORK", "EVAL_DATA", "RESULTS", "GenConfig", "Server", "StubServer", "IdentityError", "ResultWriter",
           "read_results", "wilson", "stable_order", "mem_state", "heavy_ok", "light_ok", "which", "have_module",
           "sha256_file", "now", "field", "HARNESS_VERSION"]
