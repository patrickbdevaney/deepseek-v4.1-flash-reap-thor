#!/usr/bin/env python3
"""1214 SHIP G-SMOKE / G-GGUF smoke client: the 20 fixed prompts of ops/r1214/smoke_prompts.json against an
OpenAI-compatible server (the v1.1 CUDA engine's v41_server or llama-server), greedy.

Verdict rule (registered 12-14 with the gates; interpretation written before data):
  every prompt returns HTTP 200 with a parseable message (tool-call arguments are valid JSON objects);
  no greedy degenerate loop (finish_reason == "length" AND the l2_loops R1 rule: one non-empty line occurs >= 5 times
  in the last 3,000 characters of content + reasoning);
  s10 (single tool call) yields >= 1 parsed call; at least one of the parallel prompts (s11, s12) yields >= 2 parsed
  calls in one assistant turn.
  The prompts' other "expect" fields (contains / names / max calls) are reported, not gated.

  smoke.py --base http://127.0.0.1:8000 --model NAME --out FILE.json [--max-tokens 2048]
"""
from __future__ import annotations

import argparse
import collections
import json
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAIL, MINREP = 3000, 5


def repetitive(text: str) -> bool:
    t = (text or "")[-TAIL:]
    c = collections.Counter(s.strip() for s in t.splitlines() if s.strip() and len(s.strip()) >= 8)
    return bool(c) and c.most_common(1)[0][1] >= MINREP


def call(base: str, body: dict, timeout: int) -> tuple[int, dict | str]:
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:2000]
    except Exception as e:  # noqa: BLE001
        return -1, repr(e)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", default="model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--prompts", default=str(HERE / "smoke_prompts.json"))
    a = ap.parse_args()
    P = json.load(open(a.prompts))["prompts"]
    res = []
    for p in P:
        body = {"model": a.model, "messages": p["messages"], "temperature": 0, "max_tokens": a.max_tokens, "stream": False}
        if p.get("tools"):
            body["tools"] = p["tools"]
        if "parallel_tool_calls" in p:
            body["parallel_tool_calls"] = p["parallel_tool_calls"]
        t0 = time.time()
        code, r = call(a.base, body, a.timeout)
        rec = {"id": p["id"], "category": p["category"], "http": code, "seconds": round(time.time() - t0, 1)}
        if code != 200 or not isinstance(r, dict):
            rec.update(ok=False, why=f"http {code}: {str(r)[:300]}")
            res.append(rec); print(json.dumps(rec), flush=True); continue
        ch = r["choices"][0]; m = ch.get("message") or {}
        content = m.get("content") or ""; reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
        calls, bad = [], []
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
                assert isinstance(args, dict)
                calls.append([fn.get("name"), args])
            except Exception:  # noqa: BLE001
                bad.append(fn)
        loop = ch.get("finish_reason") == "length" and repetitive(reasoning + "\n" + content)
        ex = p.get("expect", {}); info = {}
        if "contains" in ex:
            info["contains"] = all(s in content for s in ex["contains"])
        if "tool_calls_max" in ex:
            info["max_calls"] = len(calls) <= ex["tool_calls_max"]
        if "names" in ex:
            info["names"] = [c[0] for c in calls][:len(ex["names"])] == ex["names"]
        rec.update(finish=ch.get("finish_reason"), n_calls=len(calls), calls=calls, bad_args=bad, loop=loop,
                   completion_tokens=(r.get("usage") or {}).get("completion_tokens"), expect_info=info,
                   content_tail=content[-300:])
        rec["ok"] = not bad and not loop and (p["id"] != "s10_tool_single" or len(calls) >= 1)
        res.append(rec); print(json.dumps({k: rec[k] for k in ("id", "ok", "finish", "n_calls", "loop", "seconds")}), flush=True)
    par = max((x.get("n_calls", 0) for x in res if x["id"] in ("s11_tool_parallel", "s12_tool_parallel")), default=0)
    verdict = "PASS" if all(x["ok"] for x in res) and par >= 2 and len(res) == 20 else "FAIL"
    out = {"verdict": verdict, "n": len(res), "n_ok": sum(x["ok"] for x in res), "loops": sum(bool(x.get("loop")) for x in res),
           "parallel_max_calls": par, "base": a.base, "model": a.model, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rows": res}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"SMOKE {verdict}: {out['n_ok']}/{out['n']} ok, loops {out['loops']}, parallel max calls {par}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
