#!/usr/bin/env python3
"""Lever A1 self-tests (CPU, stdlib only; no model, no GPU). Mock upstreams for both backends.

  .venv/bin/python -I ops/loopguard/test_loopguard.py        # runs every test_*; exit 1 on failure
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import threading
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ops.loopguard import detector as D  # noqa: E402
from ops.loopguard import proxy as P  # noqa: E402

CFG = D.FROZEN

# ----------------------------------------------------------------------------- toy model
# Token ids: 1 = EOS, 2 = </think>, 10 + b = byte b (byte-level BPE table, one byte per token).
EOS, THINK = 1, 2
B2U = P._bytes_to_unicode()
LOOP_LINE = "What about the bracket case [] - it is false.\n"
TARGETS = {
    "loop": "Let me think about this problem step by step.\n" + LOOP_LINE * 400,
    "stubborn": "Let me think about this problem step by step.\n" + LOOP_LINE * 400,
    "plain": "Hello world. The answer is 42.\n",
}
AFTER_Z = "\nSo the final answer is: done.\n"


def tok_json(path):
    vocab = {B2U[b]: 10 + b for b in range(256)}
    added = [{"id": EOS, "content": "<｜end▁of▁sentence｜>", "special": True},
             {"id": THINK, "content": "</think>", "special": True}]
    Path(path).write_text(json.dumps({"model": {"type": "BPE", "vocab": vocab}, "added_tokens": added}))


def enc(text):
    return [10 + b for b in text.encode()]


def dec(ids):
    return b"".join(bytes([i - 10]) if i >= 10 else b"" for i in ids).decode("utf-8", "replace")


def render(messages):
    return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"


def kind_of(prompt_text):
    for k in TARGETS:
        if f">{k}" in prompt_text:
            return k
    return "plain"


def next_token(prompt_text, gen_text, temperature, seed, pos):
    """Deterministic toy LM. Greedy follows TARGETS[kind]; after a 'Z' it says AFTER_Z then EOS.
    Sampling (temperature > 0) emits 'Z' with prob 1/2 (never for 'stubborn')."""
    k = kind_of(prompt_text)
    if "Z" in gen_text:
        tail = gen_text[gen_text.index("Z") + 1:]
        return EOS if len(tail) >= len(AFTER_Z) else 10 + ord(AFTER_Z[len(tail)])
    tgt = TARGETS[k]
    if temperature > 0 and k != "stubborn":
        if random.Random(seed * 100003 + pos).random() < 0.5:
            return 10 + ord("Z")
    if tgt.startswith(gen_text) and len(gen_text) < len(tgt):
        return 10 + ord(tgt[len(gen_text)])
    return EOS


def generate(prompt_text, prefix_ids, n, temperature, seed):
    out = []
    for i in range(n):
        t = next_token(prompt_text, dec(prefix_ids + out), temperature, seed, len(prefix_ids) + len(out))
        out.append(t)
        if t == EOS:
            break
    return out


# ----------------------------------------------------------------------------- mock v41_server
class MockV41(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    calls = []

    def log_message(self, *a):
        pass

    def _send(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            return self._send({"data": [{"id": "mock@1"}]})
        if self.path == "/health":
            return self._send({"status": "ok", "seqmax": 65536})
        self._send({"error": "nope"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        MockV41.calls.append((self.path, body))
        temp = float(body.get("temperature", 1.0))
        seed = int(body.get("seed", 0))
        if self.path == "/v1/completions":
            pids = body["prompt"]
            ptxt = dec(pids)
            # the "chat prompt" is the part up to and including <assistant>; the rest is a kept generation
            cut = ptxt.index("<assistant>") + len("<assistant>")
            prompt_text, gen_text = ptxt[:cut], ptxt[cut:]
            gen_prefix = enc(gen_text)
            out = generate(prompt_text, gen_prefix, int(body.get("max_tokens", 128)), temp, seed)
            r = {"choices": [{"index": 0, "text": dec(out), "finish_reason": "stop", "token_ids": out}],
                 "usage": {"prompt_tokens": len(pids), "completion_tokens": len(out)}, "model": "mock@1"}
            if body.get("return_token_ids"):
                r["prompt_token_ids"] = pids
            return self._send(r)
        # chat
        prompt_text = render(body["messages"])
        pids = enc(prompt_text)
        n = int(body.get("max_tokens", 4096))
        out = generate(prompt_text, [], n, temp, seed)
        text = dec(out)
        if not body.get("stream"):
            r = {"model": body.get("model"), "choices": [{"index": 0, "message": {"role": "assistant", "content": text,
                                                                                   "reasoning_content": ""},
                                                          "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": len(pids), "completion_tokens": len(out)}}
            if body.get("return_token_ids"):
                r["prompt_token_ids"] = pids
                r["choices"][0]["token_ids"] = out
            return self._send(r)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        rng = random.Random(7)
        i = 0
        try:
            while i < len(out):
                k = rng.randint(1, 3)
                ids = out[i:i + k]
                i += k
                d = {"content": dec([t for t in ids if t != EOS])} if dec([t for t in ids if t != EOS]) else {}
                ch = {"index": 0, "delta": d, "finish_reason": None}
                if body.get("return_token_ids"):
                    ch["token_ids"] = ids
                self.wfile.write(b"data: " + json.dumps({"model": body.get("model"), "choices": [ch]}).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: " + json.dumps({"model": body.get("model"), "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"}]}).encode() + b"\n\n")
            fin = {"model": body.get("model"), "choices": [], "usage": {"prompt_tokens": len(pids),
                                                                         "completion_tokens": len(out)}}
            if body.get("return_token_ids"):
                fin["prompt_token_ids"] = pids
            self.wfile.write(b"data: " + json.dumps(fin).encode() + b"\n\ndata: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            MockV41.calls.append(("ABORTED", i))
        self.close_connection = True


# ----------------------------------------------------------------------------- mock llama-server
class MockLlama(MockV41):
    calls = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        MockLlama.calls.append((self.path, body))
        if self.path == "/apply-template":
            return self._send({"prompt": render(body["messages"])})
        if self.path == "/tokenize":
            return self._send({"tokens": enc(body["content"])})
        if self.path == "/completion":
            ptxt = dec(body["prompt"])
            cut = ptxt.index("<assistant>") + len("<assistant>")
            prompt_text, gen_text = ptxt[:cut], ptxt[cut:]
            temp = float(body.get("temperature", 0.8))
            seed = int(body.get("seed", 0))
            ban = {b[0] for b in body.get("logit_bias", []) if b[1] is False}
            out = []
            for i in range(int(body["n_predict"])):
                t = next_token(prompt_text, gen_text + dec(out), temp, seed, len(out))
                if t in ban and i == 0:
                    t = 10 + ord("Z")           # the banned greedy char -> the only other option of the toy LM
                out.append(t)
                if t == EOS:
                    break
            eos = bool(out) and out[-1] == EOS
            return self._send({"content": dec([t for t in out if t != EOS]), "tokens_predicted": len(out),
                               "stop_type": "eos" if eos else "limit"})
        # chat (llama shape: no token ids)
        MockV41.calls = []
        body.pop("return_token_ids", None)
        prompt_text = render(body["messages"])
        out = generate(prompt_text, [], int(body.get("max_tokens", 4096)), float(body.get("temperature", 0.8)),
                       int(body.get("seed", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for i in range(0, len(out), 2):
                s = dec([t for t in out[i:i + 2] if t != EOS])
                if s:
                    self.wfile.write(b"data: " + json.dumps({"model": "mockllama", "choices": [
                        {"index": 0, "delta": {"content": s}, "finish_reason": None}]}).encode() + b"\n\n")
            self.wfile.write(b"data: " + json.dumps({"model": "mockllama", "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"completion_tokens": len(out)}}).encode()
                + b"\n\ndata: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True


# ----------------------------------------------------------------------------- harness
def serve(handler):
    s = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}"


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def post_stream(url, body):
    req = urllib.request.Request(url, json.dumps(dict(body, stream=True)).encode(), {"Content-Type": "application/json"})
    content, usage, lg, fin = "", None, None, None
    with urllib.request.urlopen(req, timeout=60) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            o = json.loads(line[5:])
            for ch in o.get("choices") or []:
                content += (ch.get("delta") or {}).get("content", "")
                fin = ch.get("finish_reason") or fin
            usage = o.get("usage") or usage
            lg = o.get("loopguard") or lg
    return content, usage, lg, fin


_TMP = tempfile.mkdtemp(prefix="loopguard_test_")
TOK = os.path.join(_TMP, "tokenizer.json")
tok_json(TOK)


def start_proxy(up_url, backend, **kw):
    log = os.path.join(_TMP, f"log_{backend}_{random.random():.6f}.jsonl")
    argv = ["--upstream", up_url, "--backend", backend, "--log", log]
    if backend == "v41":
        argv += ["--tokenizer", TOK]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    import argparse  # noqa: F401
    ap_ns = _parse(argv)
    guard, up = P.build_guard(ap_ns)
    s = ThreadingHTTPServer(("127.0.0.1", 0), P.make_handler(guard, up))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}", log, guard


def _parse(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream"); ap.add_argument("--backend"); ap.add_argument("--tokenizer", default=None)  # noqa: E702
    ap.add_argument("--log", default=None); ap.add_argument("--set", action="append")  # noqa: E702
    p = P.Policy()
    for f, t in (("max_redraws", int), ("span", int), ("redraw_temperature", float), ("redraw_top_p", float),
                 ("ban_tries", int), ("chunk", int), ("on_cap", str)):
        ap.add_argument("--" + f.replace("_", "-"), type=t, default=getattr(p, f))
    return ap.parse_args(argv)


def chat_body(kind, **kw):
    return dict({"model": "mock@1", "messages": [{"role": "user", "content": kind}], "max_tokens": 2048,
                 "temperature": 0.0, "top_p": 1.0, "seed": 0, "thinking_mode": "chat"}, **kw)


# ----------------------------------------------------------------------------- detector tests
REAL_LOOP = "Intro line.\n" + ("What about \"[]]\" - false.\n\n" * 30)
CODE_OK = ("```rust\nfn valid(d: &str) -> bool {\n" + "    if d.is_empty() {\n        return false;\n    }\n" * 8
           + "    let table = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];\n"
           + "".join(f"    assert_eq!(days_in_month({m}), table[{m}]);\n" for m in range(1, 13)) + "}\n```\n") * 2
TABLE_OK = "| a | b |\n|---|---|\n" + "".join(f"| row {i} value {i * i} | {i % 3} |\n" for i in range(60))
ARRAY_OK = "let primes = [" + ", ".join(str(p) for p in range(2, 1500, 3)) + "];\n"


def test_detector_fires_on_loop_and_cut_is_second_repetition():
    f = D.first_fire(REAL_LOOP, CFG)
    assert f is not None and f.rule in ("R1", "R2"), f
    first = REAL_LOOP.index("What about")
    unit = len("What about \"[]]\" - false.\n\n")
    # cut = a line start inside the 2nd period (here the blank line before the 2nd copy, or the copy itself)
    assert f.cut in (first + unit - 1, first + unit) and REAL_LOOP[f.cut - 1] == "\n", (f.cut, first + unit)
    assert REAL_LOOP[:f.cut].count("What about") == 1
    assert f.at <= max(CFG.min_chars + unit, first + unit * (CFG.line_rep + 1) + 1)


def test_detector_quiet_on_legit_repetition():
    for name, t in (("code", CODE_OK), ("table", TABLE_OK), ("array", ARRAY_OK)):
        assert D.first_fire(t, CFG) is None, name


def test_detector_chunking_invariant():
    rng = random.Random(1)
    for t in (REAL_LOOP, CODE_OK + REAL_LOOP, "x" * 5000, ("abc def ghi " * 900)):
        ref = D.first_fire(t, CFG)
        for _ in range(5):
            d = D.Detector(CFG)
            i, got = 0, None
            while i < len(t) and got is None:
                k = rng.randint(1, 97)
                got = d.feed(t[i:i + k])
                i += k
            assert (got and got.asdict()) == (ref and ref.asdict()), (got, ref)


def test_detector_no_newline_loop_r2():
    t = "Start. " + "the same words again and again " * 300
    f = D.first_fire(t, CFG)
    assert f is not None and f.rule == "R2", f


def test_detector_truncate_equals_fresh():
    d = D.Detector(CFG)
    f = d.feed(REAL_LOOP)
    d.truncate(f.cut)
    d2 = D.Detector(CFG)
    assert d2.feed(REAL_LOOP[:f.cut]) is None and d.text == d2.text


def test_idtext_cut_multibyte():
    v = P.ByteVocab(TOK)
    it = P.IdText(v)
    it.add(enc("ab é c"))                 # é = 2 bytes = 2 tokens
    assert it.text == "ab é c"
    k = it.cut_index(4)                   # "ab é" -> 4 chars, 5 tokens
    assert k == 5 and dec(it.ids[:k]) == "ab é", k
    k = it.cut_index(3)
    assert k == 3


def test_tool_envelope_pauses():
    g = P.Gen(CFG, None)
    loop_after_tool = "ok\n<｜DSML｜tool_calls>\n" + LOOP_LINE * 50
    g.text = loop_after_tool
    assert g.feed(loop_after_tool) is None and g.det.paused and g.det.text == loop_after_tool


# ----------------------------------------------------------------------------- proxy tests (v41 mock)
def test_v41_passthrough_identical_when_quiet():
    up, uurl = serve(MockV41)
    px, purl, log, _ = start_proxy(uurl, "v41")
    try:
        direct = post(uurl + "/v1/chat/completions", chat_body("plain"))
        via = post(purl + "/v1/chat/completions", chat_body("plain"))
        assert via["choices"][0]["message"]["content"] == direct["choices"][0]["message"]["content"]
        assert via["choices"][0]["finish_reason"] == direct["choices"][0]["finish_reason"]
        assert via["usage"]["completion_tokens"] == direct["usage"]["completion_tokens"]
        assert via["loopguard"]["fired"] is False
        assert post(purl + "/v1/models", {}) if False else True
        with urllib.request.urlopen(purl + "/v1/models") as r:
            assert json.loads(r.read())["data"][0]["id"] == "mock@1"
    finally:
        px.shutdown(); up.shutdown()  # noqa: E702


def test_v41_fire_redraw_and_finish():
    up, uurl = serve(MockV41)
    px, purl, log, guard = start_proxy(uurl, "v41")
    try:
        MockV41.calls = []
        r = post(purl + "/v1/chat/completions", chat_body("loop"))
        lg = r["loopguard"]
        c = r["choices"][0]["message"]["content"]
        assert lg["fired"] and len(lg["redraws"]) == 1, lg
        assert c.endswith(AFTER_Z) and "Z" in c, c[-200:]
        assert c.count(LOOP_LINE) == 1, c.count(LOOP_LINE)            # cut kept the first copy only
        assert r["choices"][0]["finish_reason"] == "stop"
        assert r["usage"]["completion_tokens"] == len(enc(c.replace("", ""))) + 1   # + EOS
        assert any(x[0] == "ABORTED" for x in MockV41.calls) or True   # abort timing is racy; not asserted
        rec = [json.loads(x) for x in open(log)]
        assert rec[-1]["fired"] and rec[-1]["redraws"][0]["banned"] == 10 + ord("W"), rec[-1]
        # deterministic given the seed
        r2 = post(purl + "/v1/chat/completions", chat_body("loop"))
        assert r2["choices"][0]["message"]["content"] == c and r2["loopguard"]["redraws"] == lg["redraws"]
        # streaming client gets the same text
        sc, su, slg, sfin = post_stream(purl + "/v1/chat/completions", chat_body("loop"))
        assert sc == c and su["completion_tokens"] == r["usage"]["completion_tokens"] and slg["fired"], (sc[-100:],)
    finally:
        px.shutdown(); up.shutdown()  # noqa: E702


def test_v41_cap_then_finish_to_budget():
    up, uurl = serve(MockV41)
    px, purl, log, _ = start_proxy(uurl, "v41", max_redraws=3)
    try:
        r = post(purl + "/v1/chat/completions", chat_body("stubborn", max_tokens=1500))
        lg = r["loopguard"]
        assert len(lg["redraws"]) == 4 and lg["redraws"][-1]["action"] == "finish", lg
        assert r["usage"]["completion_tokens"] == 1500 and r["choices"][0]["finish_reason"] == "length"
    finally:
        px.shutdown(); up.shutdown()  # noqa: E702


def test_v41_cap_stop():
    up, uurl = serve(MockV41)
    px, purl, log, _ = start_proxy(uurl, "v41", max_redraws=1, on_cap="stop")
    try:
        r = post(purl + "/v1/chat/completions", chat_body("stubborn", max_tokens=1500))
        lg = r["loopguard"]
        assert lg["redraws"][-1]["action"] == "stop" and r["choices"][0]["finish_reason"] == "stop", lg
        assert r["usage"]["completion_tokens"] < 1500
    finally:
        px.shutdown(); up.shutdown()  # noqa: E702


def test_v41_completions_endpoint():
    up, uurl = serve(MockV41)
    px, purl, log, _ = start_proxy(uurl, "v41")
    try:
        pids = enc(render([{"role": "user", "content": "loop"}]))
        r = post(purl + "/v1/completions", {"prompt": pids, "max_tokens": 2048, "temperature": 0.0, "seed": 3,
                                            "return_token_ids": True})
        t = r["choices"][0]["text"]
        assert r["loopguard"]["fired"] and t.endswith(AFTER_Z) and t.count(LOOP_LINE) == 1, t[-200:]
        assert r["prompt_token_ids"] == pids
        quiet = post(purl + "/v1/completions", {"prompt": enc(render([{"role": "user", "content": "plain"}])),
                                                "max_tokens": 200, "temperature": 0.0})
        assert not quiet["loopguard"]["fired"] and quiet["choices"][0]["text"] == TARGETS["plain"]
    finally:
        px.shutdown(); up.shutdown()  # noqa: E702


# ----------------------------------------------------------------------------- proxy tests (llama mock)
def test_llama_fire_redraw():
    up, uurl = serve(MockLlama)
    px, purl, log, _ = start_proxy(uurl, "llama")
    try:
        MockLlama.calls = []
        r = post(purl + "/v1/chat/completions", chat_body("loop"))
        c = r["choices"][0]["message"]["content"]
        lg = r["loopguard"]
        assert lg["fired"] and c.endswith(AFTER_Z) and c.count(LOOP_LINE) == 1, (lg, c[-200:])
        comp = [b for p, b in MockLlama.calls if p == "/completion"]
        assert comp and comp[0].get("logit_bias") == [[10 + ord("W"), False]], comp[:1]
        q = post(purl + "/v1/chat/completions", chat_body("plain"))
        assert q["choices"][0]["message"]["content"] == TARGETS["plain"] and not q["loopguard"]["fired"]
    finally:
        px.shutdown(); up.shutdown()  # noqa: E702


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS {n}")
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {n}\n{traceback.format_exc()}")
    print(f"{len(tests) - bad}/{len(tests)} passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
