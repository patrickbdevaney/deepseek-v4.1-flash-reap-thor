#!/usr/bin/env python3
"""Minimal agent loop for repo-replay evals (LeverReplay): the served model + bash / read / edit tools through our
server's OpenAI tool calling, with a step cap. Kept deliberately small; it is a measuring stick, not a product
harness (the product harness is Claude Code on /v1/messages, PLAN.md H1-H4).

Episode: system prompt + task -> loop { chat(tools) -> execute every tool call -> append results } until the model
calls `finish`, answers without a tool call, or hits --max-steps / --max-tokens-total. The result is the
workspace's `git diff` against the start commit plus a transcript.

Thor memory rule: the model server holds ~110 GiB while this runs, so the bash tool REFUSES build/test commands
(cargo, rustc, make, ninja, cmake, npm/yarn/pnpm, pip install, docker). The repo's own tests run afterwards in a
heavy window (`leverreplay.py verify`). The model is told so in the system prompt.

Containment: paths must stay inside the workspace; bash runs with cwd = workspace, a scrubbed env, rlimits and a
timeout (no network isolation is available on this host: see verify.py).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ops.eval import common as C  # noqa: E402
from ops.eval import verify as V  # noqa: E402

TOOL_RESULT_CHARS = 12_000      # mechanical head+tail truncation (never rewrite history: prefix cache keeps hitting)
BUILD_RX = re.compile(r"(^|[;&|`(]\s*|\bxargs\s+)(cargo|rustc|make|ninja|cmake|npm|npx|yarn|pnpm|docker|bazel|pip3?\s+install|"
                      r"uv\s+(pip|sync|run)|python3?\s+-m\s+pip)\b")

SYSTEM = """You are a software engineer working in a git repository checked out at {root}.
Complete the task by editing files. Tools: bash (inspect and search: ls, cat, grep, rg, git log/show/diff, sed -n, find),
read_file, write_file, edit_file (exact string replacement), finish.
Builds and tests are DISABLED in this environment (cargo/make/npm/... are refused); the repository's tests run after
you finish. Read the relevant code before editing, keep the change focused, then call finish with a one-paragraph summary."""


def _f(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS = [
    _f("bash", "Run a shell command in the repository root (read/search only; builds are refused).",
       {"command": {"type": "string"}, "timeout_s": {"type": "integer"}}, ["command"]),
    _f("read_file", "Read a file (1-based line window).", {"path": {"type": "string"}, "offset": {"type": "integer"},
                                                           "limit": {"type": "integer"}}, ["path"]),
    _f("write_file", "Create or overwrite a file.", {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    _f("edit_file", "Replace exactly one occurrence of old_string with new_string.",
       {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}},
       ["path", "old_string", "new_string"]),
    _f("finish", "Finish the task.", {"summary": {"type": "string"}}, ["summary"]),
]


def clip(s: str, n: int = TOOL_RESULT_CHARS) -> str:
    if len(s) <= n:
        return s
    h = int(n * 0.75)
    return s[:h] + f"\n[... {len(s) - n} chars truncated ...]\n" + s[-(n - h):]


class Workspace:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def path(self, p: str) -> Path:
        q = (self.root / p).resolve() if not Path(p).is_absolute() else Path(p).resolve()
        if q != self.root and self.root not in q.parents:
            raise ValueError(f"path outside the workspace: {p}")
        if ".git" in q.relative_to(self.root).parts:
            raise ValueError("the .git directory is off limits")
        return q

    def bash(self, command: str, timeout_s: int = 60) -> str:
        if BUILD_RX.search(command):
            return "REFUSED: builds/tests/installs are disabled during the episode; tests run after finish."
        r = V.run(["bash", "-c", command], self.root, timeout=min(max(int(timeout_s or 60), 1), 300), mem_mb=2048)
        out = (r["stdout"] or "") + (("\n[stderr]\n" + r["stderr"]) if r["stderr"] else "")
        return clip(f"[exit {r['rc']}{' TIMEOUT' if r['timeout'] else ''}]\n{out}")

    def read_file(self, path: str, offset: int = 1, limit: int = 400) -> str:
        p = self.path(path)
        lines = p.read_text(errors="replace").split("\n")
        o = max(int(offset or 1), 1)
        lim = min(max(int(limit or 400), 1), 2000)
        body = "\n".join(f"{i:6d}\t{l}" for i, l in enumerate(lines[o - 1:o - 1 + lim], start=o))
        return clip(body + (f"\n[{len(lines)} lines total]" if o - 1 + lim < len(lines) else ""))

    def write_file(self, path: str, content: str) -> str:
        p = self.path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"wrote {len(content)} chars to {path}"

    def edit_file(self, path: str, old_string: str, new_string: str) -> str:
        p = self.path(path)
        s = p.read_text(errors="replace")
        k = s.count(old_string)
        if k != 1:
            return f"ERROR: old_string occurs {k} times in {path} (must be exactly 1)"
        p.write_text(s.replace(old_string, new_string, 1))
        return f"edited {path}"

    def diff(self, base: str) -> str:
        subprocess.run(["git", "-C", str(self.root), "add", "-A", "-N"], capture_output=True)   # include new files
        return subprocess.run(["git", "-C", str(self.root), "diff", base, "--", "."], capture_output=True, text=True).stdout


def run_episode(server, ws: Workspace, task: str, base: str, gen: C.GenConfig, expect_model: str,
                max_steps: int = 40, max_tokens_total: int = 200_000) -> dict:
    msgs = [{"role": "system", "content": SYSTEM.format(root=ws.root.name)}, {"role": "user", "content": task}]
    t0, used, steps, stop, summary = time.time(), 0, 0, "max_steps", None
    calls_ok = calls_bad = 0
    while steps < max_steps:
        steps += 1
        r = server.chat(msgs, gen, tools=TOOLS)
        if r.get("model") != expect_model:
            raise C.IdentityError(f"response model {r.get('model')!r} != {expect_model!r} at step {steps}")
        used += (r.get("usage") or {}).get("completion_tokens") or 0
        m = r["choices"][0]["message"]
        asst = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content"):
            asst["reasoning_content"] = m["reasoning_content"]
        tcs = m.get("tool_calls") or []
        if tcs:
            asst["tool_calls"] = tcs
        msgs.append(asst)
        if not tcs:
            stop = "no_tool_call"
            break
        done = False
        for tc in tcs:
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
                calls_ok += 1
            except ValueError:
                args, out = None, "ERROR: arguments are not valid JSON"
                calls_bad += 1
            if args is not None:
                name = fn.get("name")
                try:
                    if name == "finish":
                        summary, done, out = args.get("summary"), True, "ok"
                    elif name in ("bash", "read_file", "write_file", "edit_file"):
                        out = getattr(ws, name)(**args)
                    else:
                        out = f"ERROR: unknown tool {name}"
                except TypeError as e:
                    out = f"ERROR: bad arguments for {name}: {e}"
                except (ValueError, OSError) as e:
                    out = f"ERROR: {e}"
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": out})
        if done:
            stop = "finish"
            break
        if used >= max_tokens_total:
            stop = "token_budget"
            break
    return {"stop": stop, "steps": steps, "completion_tokens": used, "wall_s": round(time.time() - t0, 1),
            "tool_calls_ok": calls_ok, "tool_calls_bad_json": calls_bad, "summary": summary,
            "diff": ws.diff(base), "transcript": msgs}


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--expect-model", required=True)
    ap.add_argument("--workspace", required=True, help="a disposable git checkout (never an owner repo)")
    ap.add_argument("--task", required=True, help="task text or @file")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    task = Path(a.task[1:]).read_text() if a.task.startswith("@") else a.task
    ws = Workspace(Path(a.workspace))
    base = subprocess.run(["git", "-C", str(ws.root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    srv = C.Server(a.url)
    ident = srv.assert_identity(a.expect_model)
    gen = C.GenConfig(max_tokens=8192, thinking_mode="thinking", reasoning_effort="high")
    ep = run_episode(srv, ws, task, base, gen, a.expect_model, a.max_steps)
    Path(a.out).write_text(json.dumps({"identity": ident, "gen": gen.asdict(), "base": base, **ep}, ensure_ascii=False))
    print(json.dumps({k: ep[k] for k in ("stop", "steps", "completion_tokens", "tool_calls_ok", "tool_calls_bad_json")}))


if __name__ == "__main__":
    main()
