#!/usr/bin/env python3
"""gguf_validate, serving part (FP-9). Gate REGISTERED in docs/SPRINT_LOG.md 2026-12-07 tick 177, before any data.
Talks to a running llama-server (the fork, --jinja) over /v1/chat/completions; stdlib only.
  serve_check.py URL OUT.json
Requests (all temperature 0, seed 0, max_tokens 8192, template defaults otherwise; bodies + responses logged verbatim):
  S2a arithmetic  "What is 17 * 23? Reply with the number only."           pass: final content contains "391"
  S2b code        "Write a Python function is_prime(n) ..."                 pass: content contains "def is_prime"
  S2c tool call   tools=[get_weather(city: string)], "What's the weather in Paris right now?"
                  pass: finish_reason "tool_calls", one call named get_weather, arguments parse as JSON with
                  a "city" string containing "Paris"
  every request: HTTP 200 and finish_reason != "length" (no truncation / loop at 8192)
PASS = S1 (server answered /health and every request) & S2a & S2b & S2c.
Reported only: timings (prompt / predicted tokens per second) from the server's "timings" block.
"""
import json
import sys
import time
import urllib.request

URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
CASES = [
    ("S2a", [{"role": "user", "content": "What is 17 * 23? Reply with the number only."}], None),
    ("S2b", [{"role": "user", "content": "Write a Python function is_prime(n) that returns True if n is a prime "
                                         "number and False otherwise. Reply with the code only."}], None),
    ("S2c", [{"role": "user", "content": "What's the weather in Paris right now?"}], TOOLS),
]


def post(body):
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return r.status, json.loads(r.read())


def check(name, ch):
    msg, fr = ch["message"], ch.get("finish_reason")
    content = msg.get("content") or ""
    if fr == "length":
        return False, "finish_reason length"
    if name == "S2a":
        return "391" in content, None
    if name == "S2b":
        return "def is_prime" in content, None
    calls = msg.get("tool_calls") or []
    if fr != "tool_calls" or len(calls) != 1 or calls[0]["function"]["name"] != "get_weather":
        return False, f"finish_reason {fr}, calls {[c['function']['name'] for c in calls]}"
    try:
        a = json.loads(calls[0]["function"]["arguments"])
    except Exception as e:  # noqa: BLE001
        return False, f"arguments not JSON: {e!r}"
    return isinstance(a.get("city"), str) and "Paris" in a["city"], None


res = {"url": URL, "cases": {}}
try:
    with urllib.request.urlopen(URL + "/health", timeout=30) as r:
        res["S1_health"] = r.status == 200
except Exception as e:  # noqa: BLE001
    res["S1_health"] = False
    res["S1_error"] = repr(e)
for name, msgs, tools in CASES:
    body = {"messages": msgs, "temperature": 0, "seed": 0, "max_tokens": 8192, "stream": False}
    if tools:
        body["tools"] = tools
    t0 = time.time()
    try:
        st, resp = post(body)
        ok, why = check(name, resp["choices"][0])
        res["cases"][name] = {"request": body, "status": st, "response": resp, "wall_s": time.time() - t0,
                              "pass": bool(st == 200 and ok), "why": why, "timings": resp.get("timings")}
    except Exception as e:  # noqa: BLE001
        res["cases"][name] = {"request": body, "error": repr(e), "pass": False}
res["S1"] = res["S1_health"] and all("error" not in c for c in res["cases"].values())
res["verdict"] = "PASS" if res["S1"] and all(c["pass"] for c in res["cases"].values()) else "FAIL"
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps({k: (v if k != "cases" else {n: c["pass"] for n, c in v.items()}) for k, v in res.items()}))
