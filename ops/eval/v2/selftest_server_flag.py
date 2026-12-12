#!/usr/bin/env python3
"""Selftest (CPU, no model): common.Server sends `"return_token_ids": true` only when constructed with
return_token_ids=True (v41_server with the E2 patch), and the default request body is byte-identical to the
pre-flag body. A fake in-process HTTP handler on 127.0.0.1 records the raw request bytes; the v41-style reply is fed
through records.item_record to check the E2 id/timing fields land in the record.

    python3 -I ops/eval/v2/selftest_server_flag.py      # prints PASS lines, exit 0 on success
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from ops.eval import common as C  # noqa: E402
from ops.eval.v2 import records as R  # noqa: E402

SEEN: list[bytes] = []


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        SEEN.append(raw)
        body = json.loads(raw)
        ch = {"index": 0, "message": {"role": "assistant", "content": "Answer: B"}, "finish_reason": "stop"}
        out = {"id": "x", "model": body["model"], "choices": [ch], "usage": {"prompt_tokens": 3, "completion_tokens": 2},
               "timings": {"prefill_ms": 1.0, "decode_ms": 2.0}}
        if body.get("return_token_ids"):
            out["prompt_token_ids"] = [0, 11, 12]
            ch["token_ids"], ch["token_ms"] = [21, 1], [5.0, 1.0]
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> int:
    httpd = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}"
    msgs = [{"role": "user", "content": "q"}]
    gen = C.GenConfig(max_tokens=16, seed=7)
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"{name} {'PASS' if cond else 'FAIL'}")

    C.Server(url).chat(msgs, gen, model="m")
    legacy = json.dumps({"model": "m", "messages": msgs, **gen.body()}).encode()   # pre-flag body construction
    check("default_absent", b"return_token_ids" not in SEEN[-1])
    check("default_bytes_identical", SEEN[-1] == legacy)
    C.Server(url, return_token_ids=False).chat(msgs, gen, model="m", tools=[{"type": "function"}])
    check("explicit_off_absent", "return_token_ids" not in json.loads(SEEN[-1]))
    r = C.Server(url, return_token_ids=True).chat(msgs, gen, model="m")
    sent = json.loads(SEEN[-1])
    check("v41_present", sent.get("return_token_ids") is True)
    check("v41_rest_identical", {k: v for k, v in sent.items() if k != "return_token_ids"} == json.loads(legacy))
    rec = R.item_record(suite="s", item_id="i", sample=0, seed=7, messages=msgs, sampling=gen.asdict(), response=r,
                        identity_ref="h", at="t")
    check("e2_record_ids", rec["prompt_token_ids"] == [0, 11, 12] and rec["generated_token_ids"] == [21, 1]
          and rec["timings"]["per_token_ms"] == [5.0, 1.0] and rec["missing_e2"] == [])
    httpd.shutdown()
    print(f"selftest_server_flag {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
