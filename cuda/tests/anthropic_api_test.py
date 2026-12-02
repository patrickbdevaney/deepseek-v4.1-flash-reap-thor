#!/usr/bin/env python3
"""anthropic_api_test.py — end-to-end checks of POST /v1/messages and /v1/messages/count_tokens.

Runs against an ALREADY RUNNING server (this script never starts one):

    python3 tests/anthropic_api_test.py --url http://127.0.0.1:8000
    python3 tests/anthropic_api_test.py --url http://127.0.0.1:8000 --only stream,tools

Stdlib only. If the `anthropic` SDK is installed, one extra check drives the server through it
(the SDK's own stream accumulator is the strictest parser of the event order). Exit status is the
number of failed checks.

Checks: simple text, streaming event order, a tool_use -> tool_result round trip (streaming and
not), tool-call format under drift on both endpoints (toolfmt), thinking enabled / disabled, stop_sequences, count_tokens, error shape, SDK.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

HEADERS = {
    "content-type": "application/json",
    "x-api-key": "dummy",                       # accepted and ignored
    "anthropic-version": "2023-06-01",
    "anthropic-beta": "interleaved-thinking-2025-05-14",
}
MODEL = "claude-sonnet-4-5"                     # any name is served by the local model and echoed back

WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name"}},
        "required": ["city"],
    },
}

results = []


def check(ok, what, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {what}" + (f"  {detail}" if detail and not ok else ""))
    return ok


def post(url, path, body, timeout):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers=HEADERS, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, {"raw": raw.decode(errors="replace")}


def stream(url, body, timeout):
    """POST with stream=true; returns the list of (event, data) in arrival order."""
    body = dict(body, stream=True)
    req = urllib.request.Request(url + "/v1/messages", data=json.dumps(body).encode(), headers=HEADERS, method="POST")
    events, ev, data = [], None, []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        check(r.headers.get("content-type", "").startswith("text/event-stream"), "stream content-type is text/event-stream")
        for raw in r:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                if ev is not None or data:
                    events.append((ev, json.loads("\n".join(data)) if data else None))
                ev, data = None, []
            elif line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
    return events


def validate_stream(events, label):
    """Event grammar: message_start ping* (block_start delta* block_stop)* message_delta message_stop.
    Rebuilds the message from the deltas and returns it."""
    names = [e for e, _ in events if e != "ping"]
    ok = check(names[:1] == ["message_start"], f"{label}: first event is message_start", str(names[:3]))
    ok &= check(names[-2:] == ["message_delta", "message_stop"], f"{label}: ends message_delta, message_stop", str(names[-3:]))
    ok &= check(all(d is not None and d.get("type") == e for e, d in events),
                f"{label}: every data.type matches its event name")
    msg = dict(events[0][1]["message"]) if events and events[0][0] == "message_start" else {}
    msg["content"] = []
    open_idx, order_ok, json_parts = None, True, {}
    for e, d in events:
        if e == "content_block_start":
            order_ok &= open_idx is None and d["index"] == len(msg["content"])
            open_idx = d["index"]
            msg["content"].append(dict(d["content_block"]))
        elif e == "content_block_delta":
            order_ok &= open_idx == d["index"]
            blk, dl = msg["content"][d["index"]], d["delta"]
            t = dl["type"]
            if t == "text_delta":
                order_ok &= blk["type"] == "text"; blk["text"] += dl["text"]
            elif t == "thinking_delta":
                order_ok &= blk["type"] == "thinking"; blk["thinking"] += dl["thinking"]
            elif t == "signature_delta":
                order_ok &= blk["type"] == "thinking"; blk["signature"] = dl["signature"]
            elif t == "input_json_delta":
                order_ok &= blk["type"] == "tool_use"; json_parts[d["index"]] = json_parts.get(d["index"], "") + dl["partial_json"]
            else:
                order_ok = False
        elif e == "content_block_stop":
            order_ok &= open_idx == d["index"]
            open_idx = None
        elif e == "message_delta":
            order_ok &= open_idx is None
            msg["stop_reason"] = d["delta"].get("stop_reason")
            msg["stop_sequence"] = d["delta"].get("stop_sequence")
            msg["usage"] = dict(msg.get("usage", {}), **d.get("usage", {}))
    for i, s in json_parts.items():
        try:
            msg["content"][i]["input"] = json.loads(s)
        except ValueError:
            order_ok = False
    check(order_ok, f"{label}: blocks open/delta/close in order, indices contiguous, deltas match block types")
    return msg


def text_of(msg):
    return "".join(b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text")


def base(max_tokens=256, **kw):
    b = {"model": MODEL, "max_tokens": max_tokens, "temperature": 0}
    b.update(kw)
    return b


# ---- checks -------------------------------------------------------------------------------------

def t_simple(a):
    st, m = post(a.url, "/v1/messages", base(64, messages=[{"role": "user", "content": "Reply with exactly: hello world"}]), a.timeout)
    check(st == 200, "simple: HTTP 200", str(m)[:300])
    check(m.get("type") == "message" and m.get("role") == "assistant" and str(m.get("id", "")).startswith("msg_"),
          "simple: message envelope (type, role, id msg_...)")
    check(m.get("model") == MODEL, "simple: requested model name echoed", m.get("model"))
    check(m.get("stop_reason") in ("end_turn", "max_tokens"), "simple: stop_reason end_turn|max_tokens", m.get("stop_reason"))
    check("hello" in text_of(m).lower(), "simple: text content", text_of(m)[:200])
    u = m.get("usage", {})
    check(all(isinstance(u.get(k), int) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                                   "cache_creation_input_tokens")) and u["output_tokens"] > 0,
          "simple: usage has the four integer fields", str(u))
    check(not any(b["type"] == "thinking" for b in m.get("content", [])), "simple: no thinking block when thinking is absent")


def t_stream(a):
    ev = stream(a.url, base(64, messages=[{"role": "user", "content": "Count from 1 to 5, separated by spaces."}]), a.timeout)
    m = validate_stream(ev, "stream")
    check(sum(1 for e, _ in ev if e == "content_block_delta") >= 2, "stream: text arrives in several deltas")
    check("3" in text_of(m), "stream: assembled text", text_of(m)[:200])
    check(m.get("stop_reason") in ("end_turn", "max_tokens"), "stream: stop_reason", str(m.get("stop_reason")))
    check(m.get("usage", {}).get("output_tokens", 0) > 0, "stream: message_delta usage.output_tokens")


def tool_round_trip(a, streamed):
    label = "tools(stream)" if streamed else "tools"
    msgs = [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]
    body = base(1024, messages=msgs, tools=[WEATHER_TOOL], thinking={"type": "enabled", "budget_tokens": 2048})
    if streamed:
        m = validate_stream(stream(a.url, body, a.timeout), label)
    else:
        st, m = post(a.url, "/v1/messages", body, a.timeout)
        check(st == 200, f"{label}: HTTP 200", str(m)[:300])
    uses = [b for b in m.get("content", []) if b.get("type") == "tool_use"]
    if not check(m.get("stop_reason") == "tool_use" and uses, f"{label}: stop_reason tool_use with a tool_use block",
                 json.dumps(m)[:400]):
        return
    u = uses[0]
    check(u["name"] == "get_weather" and isinstance(u.get("input"), dict) and "city" in u["input"],
          f"{label}: tool_use name + parsed input object", json.dumps(u))
    check(str(u.get("id", "")).startswith("toolu_"), f"{label}: tool_use id toolu_...")
    ids = [b["id"] for b in uses]
    check(len(set(ids)) == len(ids), f"{label}: tool_use ids unique")
    # round trip: send the assistant turn back verbatim (thinking + tool_use) plus the tool_result
    msgs = msgs + [{"role": "assistant", "content": m["content"]},
                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": u["id"],
                                                 "content": [{"type": "text", "text": "Sunny, 21 C, light wind."}]}]}]
    body["messages"] = msgs
    if streamed:
        m2 = validate_stream(stream(a.url, body, a.timeout), label + " follow-up")
    else:
        st, m2 = post(a.url, "/v1/messages", body, a.timeout)
        check(st == 200, f"{label}: follow-up HTTP 200", str(m2)[:300])
    check(m2.get("stop_reason") in ("end_turn", "max_tokens"), f"{label}: follow-up ends the turn", str(m2.get("stop_reason")))
    check("21" in text_of(m2) or "sunny" in text_of(m2).lower(), f"{label}: answer uses the tool result", text_of(m2)[:300])
    # prefix cache: the follow-up re-sends the whole first turn
    check(m2.get("usage", {}).get("cache_read_input_tokens", 0) > 0, f"{label}: follow-up reports cache_read_input_tokens",
          str(m2.get("usage")))


def t_tools(a):
    tool_round_trip(a, False)
    tool_round_trip(a, True)


def t_toolfmt(a):
    """The REAP model drifts out of DSML mid-call (<parameter>/</invoke>/</function>); the tool grammar and
    the tolerant parser must still deliver the parameter, on both endpoints, in both modes, with no markup."""
    msgs = [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]
    for mode, th in (("chat", {"type": "disabled"}), ("thinking", {"type": "enabled", "budget_tokens": 2048})):
        st, m = post(a.url, "/v1/messages", base(1024, messages=msgs, tools=[WEATHER_TOOL], thinking=th), a.timeout)
        uses = [b for b in m.get("content", []) if b.get("type") == "tool_use"]
        check(st == 200 and m.get("stop_reason") == "tool_use" and uses and uses[0].get("input", {}).get("city"),
              f"toolfmt({mode}) /v1/messages: tool_use with input.city", json.dumps(m)[:400])
        check("DSML" not in text_of(m) and "<parameter" not in text_of(m), f"toolfmt({mode}) /v1/messages: no markup in text",
              text_of(m)[:200])
        oa = {"model": MODEL, "max_tokens": 1024, "temperature": 0, "messages": msgs, "thinking_mode": mode,
              "tools": [{"type": "function", "function": {"name": WEATHER_TOOL["name"], "description": WEATHER_TOOL["description"],
                                                          "parameters": WEATHER_TOOL["input_schema"]}}]}
        st, r = post(a.url, "/v1/chat/completions", oa, a.timeout)
        ch = (r.get("choices") or [{}])[0]
        tcs = ch.get("message", {}).get("tool_calls") or []
        args = {}
        try:
            args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
        except (ValueError, KeyError):
            pass
        check(st == 200 and ch.get("finish_reason") == "tool_calls" and args.get("city"),
              f"toolfmt({mode}) /v1/chat/completions: tool call with arguments.city", json.dumps(r)[:400])
        content = ch.get("message", {}).get("content") or ""
        check("DSML" not in content and "<parameter" not in content, f"toolfmt({mode}) /v1/chat/completions: no markup in content",
              content[:200])


def t_thinking(a):
    q = [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}]
    st, m = post(a.url, "/v1/messages", base(2048, messages=q, thinking={"type": "enabled", "budget_tokens": 1024}), a.timeout)
    blocks = [b["type"] for b in m.get("content", [])]
    check(st == 200 and blocks[:1] == ["thinking"] and m["content"][0].get("thinking"),
          "thinking enabled: first block is non-empty thinking", str(blocks))
    check(isinstance(m["content"][0].get("signature"), str), "thinking enabled: block has a signature string")
    check("391" in text_of(m), "thinking enabled: answer after the thinking", text_of(m)[:200])
    ev = stream(a.url, base(2048, messages=q, thinking={"type": "enabled", "budget_tokens": 1024}), a.timeout)
    ms = validate_stream(ev, "thinking(stream)")
    kinds = [d["delta"]["type"] for e, d in ev if e == "content_block_delta"]
    check("thinking_delta" in kinds and "signature_delta" in kinds and kinds.index("thinking_delta") < kinds.index("text_delta")
          if "text_delta" in kinds else False, "thinking(stream): thinking_delta, signature_delta, then text_delta")
    check("391" in text_of(ms), "thinking(stream): answer", text_of(ms)[:200])
    st, m = post(a.url, "/v1/messages", base(256, messages=q, thinking={"type": "disabled"}), a.timeout)
    check(st == 200 and not any(b["type"] == "thinking" for b in m.get("content", [])),
          "thinking disabled: no thinking block", str([b["type"] for b in m.get("content", [])]))
    # a past thinking block in history is accepted (and handled the way the encoding treats past reasoning)
    hist = q + [{"role": "assistant", "content": [{"type": "thinking", "thinking": "17*23 = 391", "signature": "sig"},
                                                  {"type": "text", "text": "391"}]},
                {"role": "user", "content": "Now add 9. Number only."}]
    st, m = post(a.url, "/v1/messages", base(2048, messages=hist, thinking={"type": "enabled", "budget_tokens": 1024}), a.timeout)
    check(st == 200 and "400" in text_of(m), "thinking: history with a past thinking block", text_of(m)[:200])


def t_stop(a):
    msgs = [{"role": "user", "content": "Write the numbers 1 to 20 separated by commas, nothing else."}]
    st, m = post(a.url, "/v1/messages", base(256, messages=msgs, stop_sequences=["7"]), a.timeout)
    check(st == 200 and m.get("stop_reason") == "stop_sequence" and m.get("stop_sequence") == "7",
          "stop_sequences: stop_reason stop_sequence, stop_sequence '7'", f"{m.get('stop_reason')} {m.get('stop_sequence')}")
    check("7" not in text_of(m) and "6" in text_of(m), "stop_sequences: text cut before the stop string", text_of(m)[:200])
    ms = validate_stream(stream(a.url, base(256, messages=msgs, stop_sequences=["7"]), a.timeout), "stop(stream)")
    check(ms.get("stop_reason") == "stop_sequence" and "7" not in text_of(ms),
          "stop(stream): stop string never streamed", f"{ms.get('stop_reason')} {text_of(ms)[:200]!r}")
    st, m = post(a.url, "/v1/messages", base(5, messages=[{"role": "user", "content": "Write a long story about the sea."}]), a.timeout)
    check(m.get("stop_reason") == "max_tokens" and m.get("usage", {}).get("output_tokens") == 5,
          "max_tokens: stop_reason max_tokens at exactly max_tokens", f"{m.get('stop_reason')} {m.get('usage')}")


def t_count(a):
    body = base(64, system=[{"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}}],
                tools=[WEATHER_TOOL], messages=[{"role": "user", "content": "Weather in Oslo?"}])
    st, c = post(a.url, "/v1/messages/count_tokens", {k: v for k, v in body.items() if k != "max_tokens"}, a.timeout)
    check(st == 200 and isinstance(c.get("input_tokens"), int) and c["input_tokens"] > 50,
          "count_tokens: {input_tokens} (no max_tokens needed)", str(c))
    st, m = post(a.url, "/v1/messages", dict(body, max_tokens=1), a.timeout)
    u = m.get("usage", {})
    total = u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
    check(st == 200 and total == c.get("input_tokens"), "count_tokens: equals the real request's prompt size",
          f"count {c.get('input_tokens')} vs usage {u}")


def t_errors(a):
    st, e = post(a.url, "/v1/messages", {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}, a.timeout)
    check(st == 400 and e.get("type") == "error" and e.get("error", {}).get("type") == "invalid_request_error",
          "errors: missing max_tokens -> 400 Anthropic error shape", f"{st} {e}")
    st, e = post(a.url, "/v1/messages", {"model": MODEL, "max_tokens": 8, "messages": []}, a.timeout)
    check(st == 400 and e.get("type") == "error", "errors: empty messages -> 400", f"{st} {e}")


def t_sdk(a):
    try:
        import anthropic
    except ImportError:
        print("[SKIP] anthropic SDK not installed")
        return
    cli = anthropic.Anthropic(base_url=a.url, api_key="dummy", timeout=a.timeout)
    m = cli.messages.create(model=MODEL, max_tokens=64, temperature=0,
                            messages=[{"role": "user", "content": "Say hi."}])
    check(m.content and m.content[0].type == "text", "sdk: messages.create")
    with cli.messages.stream(model=MODEL, max_tokens=1024, temperature=0, tools=[WEATHER_TOOL],
                             messages=[{"role": "user", "content": "Weather in Rome? Use the tool."}]) as s:
        fm = s.get_final_message()
    check(fm.stop_reason in ("tool_use", "end_turn"), "sdk: stream accumulates to a final message", fm.stop_reason)
    if fm.stop_reason == "tool_use":
        tu = [b for b in fm.content if b.type == "tool_use"][0]
        check(isinstance(tu.input, dict), "sdk: streamed tool_use input parsed by the SDK")
    n = cli.messages.count_tokens(model=MODEL, messages=[{"role": "user", "content": "hello"}])
    check(n.input_tokens > 0, "sdk: count_tokens")


TESTS = {"simple": t_simple, "stream": t_stream, "tools": t_tools, "toolfmt": t_toolfmt, "thinking": t_thinking,
         "stop": t_stop, "count": t_count, "errors": t_errors, "sdk": t_sdk}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--only", default="", help="comma list of: " + ",".join(TESTS))
    ap.add_argument("--timeout", type=float, default=600)
    a = ap.parse_args()
    a.url = a.url.rstrip("/")
    with urllib.request.urlopen(a.url + "/health", timeout=10) as r:
        print("server:", json.loads(r.read()))
    for name in (a.only.split(",") if a.only else TESTS):
        t0 = time.time()
        print(f"\n== {name}")
        try:
            TESTS[name](a)
        except Exception as e:                       # a crashed check is a failed check, not a crashed run
            check(False, f"{name}: raised {type(e).__name__}: {e}")
        print(f"   ({time.time() - t0:.1f}s)")
    fails = results.count(False)
    print(f"\nanthropic_api_test: {results.count(True)} passed, {fails} failed -> {'FAIL' if fails else 'PASS'}")
    sys.exit(fails)


if __name__ == "__main__":
    main()
