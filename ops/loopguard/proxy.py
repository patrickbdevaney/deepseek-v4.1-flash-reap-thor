#!/usr/bin/env python3
"""Lever A1: loop-guard proxy (OpenAI-compatible, stdlib only, CPU only).

Sits in front of an upstream server and watches every generation with ops/loopguard/detector.py. When the
detector fires, the proxy cuts the generation back to the start of the loop (the start of the 2nd repetition),
redraws from there and continues; at most `--max-redraws` times per request.

  client --> proxy :PORT --> upstream (v41_server | llama-server)

Endpoints: POST /v1/chat/completions and /v1/completions (stream and non-stream); everything else (GET
/v1/models, /health, ...) is forwarded verbatim, so served-identity checks (ops/eval/run.py --expect-model) see the
upstream's own model id.

Backends (--backend):
  v41    ~/v41-s5 v41_server with the return_token_ids patch (db7558d). The proxy watches a streamed chat with
         return_token_ids, decodes the ids itself (byte-level BPE table from --tokenizer tokenizer.json), so the
         cut is token-exact; the continuation is /v1/completions with prompt = prompt ids + kept ids (G2 raw-token
         continuation, token-identical to an uncut greedy run). Prompt ids come from a 1-token chat request with
         return_token_ids. No logit_bias on v41: the "ban" is a rejection with re-seeding (see Policy.ban_tries).
  llama  llama-server. Watches the streamed chat deltas (reasoning + think-end marker + content = raw text);
         continuation renders the prompt with POST /apply-template, tokenizes prompt + kept text with /tokenize
         (add_special false, parse_special true; text, not id-exact) and calls POST /completion with logit_bias
         for the ban.

Redraw policy (deterministic given the request seed):
  1. cut at the detector's loop start (token boundary at or before it);
  2. ban the token that started the loop: sample the next `span` tokens at temperature `redraw_temperature`,
     top_p `redraw_top_p`, seed = derive(seed, redraw, attempt); v41 rejects a draw whose first token equals the
     banned token and re-seeds (<= ban_tries), llama passes logit_bias {banned: -inf} for the first token;
  3. continue with the request's own sampling (greedy for temperature 0) in `chunk`-token steps, detector on;
  4. after `max_redraws` redraws a new fire is handled by `on_cap`: finish (continue, detector off) or stop
     (cut at the loop start and end the turn, finish_reason "stop").
Requests where the detector never fires are the upstream's own response (non-stream client: the streamed
upstream turn re-assembled; see gate.sh's control check). Every redraw is recorded in the response field
`loopguard` and in the JSONL log (--log).

Limitations (stated): after a redraw the proxy parses the raw text itself: reasoning / content split on the
think-end marker; a DSML tool block after a redraw is returned unparsed in `loopguard.tool_block_raw` (the
detector is paused inside tool envelopes, so redraws happen only in text). A streaming client receives text with
a hold-back of 2 x detector window chars (text already sent is never retracted).

  .venv/bin/python -I ops/loopguard/proxy.py --upstream http://127.0.0.1:8000 --port 8001 --backend v41 \\
      --tokenizer $W/thor/KU312/tokenizer.json --log $W/loopguard/proxy.jsonl
"""
from __future__ import annotations

import argparse
import codecs
import dataclasses
import hashlib
import http.client
import json
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ops.loopguard import detector as D  # noqa: E402

VERSION = "a1-proxy-1"
THINK_END = "</think>"
DSML = "｜DSML｜"


# ----------------------------------------------------------------------------- policy
@dataclasses.dataclass(frozen=True)
class Policy:
    max_redraws: int = 3
    span: int = 16                    # tokens sampled at the redraw point before returning to the request's sampling
    redraw_temperature: float = 0.7
    redraw_top_p: float = 0.95
    ban_tries: int = 4                # v41: re-seed while the first redrawn token == the banned token
    chunk: int = 256                  # continuation step (tokens) between detector checks
    on_cap: str = "finish"            # finish | stop

    def asdict(self):
        return dataclasses.asdict(self)


def derive_seed(seed: int, redraw: int, attempt: int, chunk: int = 0) -> int:
    h = hashlib.sha256(f"loopguard:{seed}:{redraw}:{attempt}:{chunk}".encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def config_hash(cfg: D.Config, pol: Policy) -> str:
    return hashlib.sha256(json.dumps({"det": cfg.asdict(), "pol": pol.asdict(), "v": VERSION},
                                     sort_keys=True).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- tokenizer bytes (v41)
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class ByteVocab:
    """id -> raw bytes for a byte-level BPE tokenizer.json (added tokens -> their utf-8 content)."""

    def __init__(self, path: str, eos_token: str = "<｜end▁of▁sentence｜>"):
        t = json.load(open(path))
        inv = {v: k for k, v in _bytes_to_unicode().items()}
        self.pieces = {}
        for s, i in t["model"]["vocab"].items():
            self.pieces[i] = bytes(inv[ch] for ch in s) if all(ch in inv for ch in s) else s.encode()
        for a in t.get("added_tokens", []):
            self.pieces[a["id"]] = a["content"].encode()
        self.eos_id = next((a["id"] for a in t.get("added_tokens", []) if a["content"] == eos_token), None)

    def piece(self, i: int) -> bytes:
        if i == self.eos_id:
            return b""
        return self.pieces.get(i, b"")


class IdText:
    """Generated ids + their decoded text with per-token char ends (token-exact cut mapping)."""

    def __init__(self, vocab: ByteVocab):
        self.v = vocab
        self.ids: list[int] = []
        self.ends: list[int] = []        # len(text) after token i
        self.clean: list[bool] = []      # no partial utf-8 pending after token i
        self.text = ""
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.eos = False

    def add(self, ids) -> str:
        new = []
        for i in ids:
            if self.v.eos_id is not None and i == self.v.eos_id:
                self.eos = True
            s = self.dec.decode(self.v.piece(i))
            self.text += s
            new.append(s)
            self.ids.append(i)
            self.ends.append(len(self.text))
            self.clean.append(self.dec.getstate()[0] == b"")
        return "".join(new)

    def cut_index(self, char_cut: int) -> int:
        """Largest k such that ids[:k] decode to a clean prefix of length <= char_cut."""
        k = 0
        for j in range(len(self.ids)):
            if self.ends[j] <= char_cut and self.clean[j]:
                k = j + 1
            elif self.ends[j] > char_cut:
                break
        return k

    def truncate(self, k: int):
        self.ids, self.ends, self.clean = self.ids[:k], self.ends[:k], self.clean[:k]
        self.text = self.text[:self.ends[-1]] if k else ""
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.eos = False


# ----------------------------------------------------------------------------- upstream HTTP
class Upstream:
    def __init__(self, url: str, timeout: float = 3600.0):
        u = urllib.parse.urlparse(url)
        self.host, self.port = u.hostname, u.port or 80
        self.base = u.path.rstrip("/")
        self.timeout = timeout

    def conn(self):
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def post(self, path: str, body: dict) -> dict:
        c = self.conn()
        try:
            c.request("POST", self.base + path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            data = r.read()
            if r.status != 200:
                raise UpstreamError(r.status, data)
            return json.loads(data)
        finally:
            c.close()

    def raw(self, method: str, path: str, body: bytes | None, headers: dict):
        c = self.conn()
        c.request(method, self.base + path, body, headers)
        r = c.getresponse()
        return c, r

    def sse(self, path: str, body: dict):
        """Yields parsed SSE data objects; close the generator to abort the upstream generation."""
        c = self.conn()
        try:
            c.request("POST", self.base + path, json.dumps(body),
                      {"Content-Type": "application/json", "Accept": "text/event-stream"})
            r = c.getresponse()
            if r.status != 200:
                raise UpstreamError(r.status, r.read())
            while True:
                line = r.readline()
                if not line:
                    return
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                d = line[5:].strip()
                if d == b"[DONE]":
                    return
                o = json.loads(d)
                if "error" in o and "choices" not in o:
                    raise UpstreamError(500, d)
                yield o
        finally:
            c.close()       # closing mid-stream = the upstream sees the client hang up and stops generating


class UpstreamError(Exception):
    def __init__(self, status, body):
        super().__init__(f"upstream HTTP {status}: {body[:300]!r}")
        self.status, self.body = status, body


# ----------------------------------------------------------------------------- generation state
class Gen:
    """One request's generation: raw model text (+ ids for v41), detector, redraw records."""

    def __init__(self, cfg: D.Config, vocab: ByteVocab | None):
        self.det = D.Detector(cfg)
        self.it = IdText(vocab) if vocab else None
        self.text = ""                  # raw text (llama backend; v41 mirrors it.text)
        self.ntok = 0
        self.eos = False
        self.redraws: list[dict] = []
        self.paused = False

    def raw(self) -> str:
        return self.it.text if self.it else self.text

    def feed(self, new_text: str):
        """Feed newly generated text; the detector stops checking at a DSML tool envelope (A1: off in tool spans).
        Invariant: det.text == raw()."""
        det = self.det
        if not det.paused:
            full = self.raw()
            k = full.find(DSML, max(0, len(det.text) - len(DSML)))
            if k >= 0:
                head = full[len(det.text):k]
                f = det.feed(head) if head else None
                if f is not None:
                    return f
                det.paused = True
                return det.feed(full[len(det.text):])       # paused: appends only
        return det.feed(new_text)


def split_raw(raw: str, thinking: bool) -> dict:
    """Raw completion -> message (used only after a redraw)."""
    msg = {"role": "assistant", "content": "", "reasoning_content": ""}
    body = raw
    if thinking or THINK_END in raw:
        if THINK_END in raw:
            msg["reasoning_content"], body = raw.split(THINK_END, 1)
        else:
            msg["reasoning_content"], body = raw, ""
    k = body.find(DSML)
    if k >= 0:
        cut = k - 1 if k >= 1 and body[k - 1] == "<" else k
        msg["content"] = body[:cut].rstrip("\n")
        msg["_tool_block_raw"] = body[cut:]
    else:
        msg["content"] = body
    return msg


def v41_thinking(body: dict) -> bool:
    if isinstance(body.get("thinking_mode"), str):
        return body["thinking_mode"] != "chat"
    if "enable_thinking" in body:
        return bool(body["enable_thinking"])
    k = body.get("chat_template_kwargs") or {}
    if "thinking" in k:
        return bool(k["thinking"])
    return True


# ----------------------------------------------------------------------------- backends
class V41Backend:
    name = "v41"

    def __init__(self, up: Upstream, vocab: ByteVocab):
        self.up, self.vocab = up, vocab

    def watch_chat(self, body):
        """Stream the chat with return_token_ids. Yields ("ids", [..]) and finally ("final", info)."""
        b = dict(body, stream=True, return_token_ids=True)
        b.pop("stream_options", None)
        st = {"content": [], "reasoning": [], "tool_calls": None, "usage": None, "extra": {}, "fin": None,
              "model": None}
        src = self.up.sse("/v1/chat/completions", b)
        try:
            for o in src:
                if o.get("usage"):
                    st["usage"] = o["usage"]
                    st["extra"] = {k: o[k] for k in ("timings", "spec_profile", "prompt_token_ids") if k in o}
                for ch in o.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content"):
                        st["content"].append(d["content"])
                    if d.get("reasoning_content"):
                        st["reasoning"].append(d["reasoning_content"])
                    if d.get("tool_calls"):
                        st["tool_calls"] = (st["tool_calls"] or []) + d["tool_calls"]
                    if ch.get("finish_reason"):
                        st["fin"] = ch["finish_reason"]
                    if ch.get("token_ids"):
                        yield "ids", ch["token_ids"]
                st["model"] = o.get("model", st["model"])
        finally:
            src.close()                                  # abort = close the upstream connection now
        msg = {"role": "assistant", "content": "".join(st["content"])}
        if st["reasoning"]:
            msg["reasoning_content"] = "".join(st["reasoning"])
        if st["tool_calls"]:
            for tc in st["tool_calls"]:
                tc.pop("index", None)
            msg["tool_calls"] = st["tool_calls"]
        yield "final", {"message": msg, "usage": st["usage"], "finish_reason": st["fin"], "extra": st["extra"],
                        "model": st["model"]}

    def prompt_ids(self, body) -> list[int]:
        b = dict(body, stream=False, max_tokens=1, temperature=0.0, return_token_ids=True)
        b.pop("stream_options", None)
        return self.up.post("/v1/chat/completions", b)["prompt_token_ids"]

    def complete_ids(self, prompt_ids, n, temperature, top_p, seed, stop=None):
        b = {"prompt": prompt_ids, "max_tokens": n, "temperature": temperature, "top_p": top_p,
             "return_token_ids": True}
        if seed is not None:
            b["seed"] = seed
        if stop:
            b["stop"] = stop
        r = self.up.post("/v1/completions", b)
        return r["choices"][0]["token_ids"], r


class LlamaBackend:
    name = "llama"

    def __init__(self, up: Upstream):
        self.up = up

    def watch_chat(self, body):
        """Yields ("text", str) with the raw-text reconstruction, then ("final", info)."""
        b = dict(body, stream=True)
        b.setdefault("stream_options", {"include_usage": True})
        content, reasoning, tool_calls, usage, fin, model = [], [], None, None, None, None
        in_content = False
        for o in self.up.sse("/v1/chat/completions", b):
            model = o.get("model", model)
            if o.get("usage"):
                usage = o["usage"]
            for ch in o.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                    yield "text", d["reasoning_content"]
                if d.get("content"):
                    if reasoning and not in_content:
                        yield "text", THINK_END
                    in_content = True
                    content.append(d["content"])
                    yield "text", d["content"]
                if d.get("tool_calls"):
                    tool_calls = (tool_calls or []) + d["tool_calls"]
                    yield "tool", None
                if ch.get("finish_reason"):
                    fin = ch["finish_reason"]
        msg = {"role": "assistant", "content": "".join(content)}
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        if tool_calls:
            msg["tool_calls"] = tool_calls
        yield "final", {"message": msg, "usage": usage, "finish_reason": fin, "extra": {}, "model": model}

    def render(self, body) -> str:
        b = {k: body[k] for k in ("messages", "tools", "chat_template_kwargs") if k in body}
        return self.up.post("/apply-template", b)["prompt"]

    def tokenize(self, text: str) -> list[int]:
        r = self.up.post("/tokenize", {"content": text, "add_special": False, "parse_special": True})
        return [t if isinstance(t, int) else t["id"] for t in r["tokens"]]

    def complete_text(self, prompt_ids, n, temperature, top_p, seed, stop=None, ban=None):
        b = {"prompt": prompt_ids, "n_predict": n, "temperature": temperature, "top_p": top_p, "cache_prompt": True,
             "seed": seed if seed is not None else 0}
        if temperature <= 0:
            b["top_k"] = 1
        if stop:
            b["stop"] = stop
        if ban is not None:
            b["logit_bias"] = [[ban, False]]
        r = self.up.post("/completion", b)
        eos = r.get("stop_type") == "eos" or (r.get("stopped_eos") is True)
        word = r.get("stop_type") == "word" or (r.get("stopped_word") is True)
        return r.get("content", ""), int(r.get("tokens_predicted") or 0), eos, word


# ----------------------------------------------------------------------------- the guard
class Guard:
    def __init__(self, backend, cfg: D.Config, pol: Policy, log_path: str | None):
        self.b, self.cfg, self.pol = backend, cfg, pol
        self.log_path = log_path
        self.lock = threading.Lock()
        self.hash = config_hash(cfg, pol)

    def log(self, rec):
        if not self.log_path:
            return
        with self.lock, open(self.log_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- chat
    def chat(self, body: dict, emit=None) -> dict:
        """Run one chat request. emit(kind, text) streams safe text (kind reasoning|content) to a streaming
        client; returns the final response dict (OpenAI chat.completion shape + `loopguard`)."""
        t0 = time.time()
        rid = uuid.uuid4().hex[:16]
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        seed = int(body.get("seed") or 0)
        temp = float(body.get("temperature", 1.0) if body.get("temperature") is not None else 1.0)
        top_p = float(body.get("top_p", 1.0) if body.get("top_p") is not None else 1.0)
        stop = body.get("stop")
        stop = [stop] if isinstance(stop, str) else (stop or None)
        v41 = isinstance(self.b, V41Backend)
        g = Gen(self.cfg, self.b.vocab if v41 else None)
        out = _Emitter(emit, self.cfg.window * 2, v41_thinking(body) if v41 else None)
        final = None
        fire = None
        it = self.b.watch_chat(body)
        try:
            for kind, val in it:
                if kind == "final":
                    final = val
                    break
                if kind == "ids":
                    new = g.it.add(val)
                    g.ntok = len(g.it.ids)
                elif kind == "text":
                    g.text += val
                    new = val
                else:                                   # llama tool-call delta: pause the detector
                    g.paused = g.det.paused = True
                    continue
                fire = g.feed(new)
                if fire is not None:
                    break
                out.push(g.raw(), done=False)
        finally:
            it.close()                                  # aborts the upstream generation if we broke out
        if fire is None and final is not None:
            # never fired: the upstream's own turn
            resp = self._response(body, final["message"], final["usage"], final.get("model"), rid, max_tokens,
                                  fired=False, g=g, t0=t0, extra=final.get("extra"),
                                  upstream_fin=final.get("finish_reason"))
            out.finish_passthrough(final["message"])
            self.log({"t": _now(), "rid": rid, "kind": "chat", "fired": False, "seed": seed,
                      "completion_tokens": (final.get("usage") or {}).get("completion_tokens"), "hash": self.hash,
                      "wall_s": round(time.time() - t0, 3)})
            return resp
        if fire is None:
            raise UpstreamError(502, b"upstream stream ended without a final chunk")
        # ---- fired: continuation
        ctx = self._begin(body, g)
        self._continue(ctx, g, fire, max_tokens, temp, top_p, seed, stop, out)
        raw = g.raw()
        if stop:
            raw = _cut_stop(raw, stop)
        msg = split_raw(raw, v41_thinking(body) if v41 else (THINK_END in raw))
        usage = {"prompt_tokens": ctx["n_prompt"], "completion_tokens": g.ntok,
                 "total_tokens": ctx["n_prompt"] + g.ntok}
        out.push(raw, done=True)
        resp = self._response(body, msg, usage, final and final.get("model"), rid, max_tokens, fired=True, g=g,
                              t0=t0, extra=None)
        self.log({"t": _now(), "rid": rid, "kind": "chat", "fired": True, "seed": seed, "redraws": g.redraws,
                  "completion_tokens": g.ntok, "eos": g.eos, "hash": self.hash, "wall_s": round(time.time() - t0, 3)})
        return resp

    def _response(self, body, msg, usage, model, rid, max_tokens, fired, g, t0, extra, upstream_fin=None):
        ntok = (usage or {}).get("completion_tokens") or 0
        tool = msg.pop("_tool_block_raw", None)
        fin = "tool_calls" if msg.get("tool_calls") else ("length" if ntok >= max_tokens else "stop")
        if not fired and upstream_fin:
            fin = upstream_fin                          # pass the upstream's own value through untouched
        r = {"id": "chatcmpl-lg" + rid, "object": "chat.completion", "created": int(t0),
             "model": model or body.get("model"), "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
             "usage": usage,
             "loopguard": {"version": VERSION, "hash": self.hash, "fired": fired, "redraws": g.redraws,
                           "eos": g.eos if fired else None, "tool_block_raw": tool}}
        if extra:
            for k in ("timings", "spec_profile"):
                if k in extra:
                    r[k] = extra[k]
        if body.get("return_token_ids") and extra and "prompt_token_ids" in extra and g.it is not None:
            r["prompt_token_ids"] = extra["prompt_token_ids"]
            r["choices"][0]["token_ids"] = g.it.ids
        return r

    def _begin(self, body, g: Gen) -> dict:
        if isinstance(self.b, V41Backend):
            pids = self.b.prompt_ids(body)
            return {"prompt_ids": pids, "n_prompt": len(pids)}
        prompt = self.b.render(body)
        return {"prompt_text": prompt, "n_prompt": len(self.b.tokenize(prompt))}

    # ---- the redraw loop (shared by chat and completions)
    def _continue(self, ctx, g: Gen, fire, max_tokens, temp, top_p, seed, stop, out):
        pol = self.pol
        v41 = isinstance(self.b, V41Backend)
        chunk_i = 0
        while True:
            if fire is not None:
                redraw = len(g.redraws)
                cut_char = max(fire.cut, out.emitted)                  # never retract text already sent
                rec = {"redraw": redraw + 1, "rule": fire.rule, "at_char": fire.at, "cut_char": cut_char,
                       "unit": fire.unit[:120], "count": fire.count, "period": fire.period}
                if redraw >= pol.max_redraws:
                    rec["action"] = pol.on_cap
                    if pol.on_cap == "stop":
                        self._truncate(ctx, g, cut_char)
                        rec["kept_tokens"] = g.ntok
                        g.redraws.append(rec)
                        return
                    g.redraws.append(rec)
                    g.det.paused = True                                 # finish: no more checks
                    g.det.fired = None
                    g.det.feed(g.raw()[len(g.det.text):])              # keep det.text == raw (paused: append)
                    fire = None
                    continue
                banned = self._truncate(ctx, g, cut_char)
                rec.update({"kept_tokens": g.ntok, "banned": banned})
                budget = max_tokens - g.ntok
                if budget <= 0:
                    g.redraws.append(rec)
                    return
                n = min(pol.span, budget)
                rt, rp = max(pol.redraw_temperature, temp), pol.redraw_top_p
                if v41:
                    attempt = 0
                    while True:
                        sd = derive_seed(seed, redraw + 1, attempt)
                        ids, _ = self.b.complete_ids(ctx["prompt_ids"] + g.it.ids, n, rt, rp, sd, stop)
                        if not ids or ids[0] != banned or attempt + 1 >= pol.ban_tries:
                            break
                        attempt += 1
                    rec.update({"seed": sd, "attempts": attempt + 1, "first": ids[0] if ids else None})
                    new = g.it.add(ids)
                    g.ntok = len(g.it.ids)
                    g.eos = g.it.eos
                    word = False
                else:
                    sd = derive_seed(seed, redraw + 1, 0)
                    pid = self.b.tokenize(ctx["prompt_text"] + g.text)
                    t1, n1, eos, word = self.b.complete_text(pid, 1, rt, rp, sd, stop, ban=banned)
                    new, g.ntok, g.eos = t1, g.ntok + n1, eos
                    g.text += t1
                    if not eos and not word and n > 1:
                        pid = self.b.tokenize(ctx["prompt_text"] + g.text)
                        t2, n2, eos, word = self.b.complete_text(pid, n - 1, rt, rp, derive_seed(seed, redraw + 1, 1),
                                                                 stop)
                        g.text += t2
                        new += t2
                        g.ntok += n2
                        g.eos = eos
                    rec.update({"seed": sd, "attempts": 1})
                rec["redraw_text"] = new[:200]
                g.redraws.append(rec)
                fire = g.feed(new)
                out.push(g.raw(), done=False)
                if g.eos or word or (stop and _hit_stop(g.raw(), stop)):
                    return
                if fire is not None:
                    continue
            # request-sampling continuation, chunk by chunk
            budget = max_tokens - g.ntok
            if budget <= 0 or g.eos:
                return
            n = min(pol.chunk, budget)
            chunk_i += 1
            sd = seed if temp <= 0 else derive_seed(seed, len(g.redraws), 0, chunk_i)
            if v41:
                ids, _ = self.b.complete_ids(ctx["prompt_ids"] + g.it.ids, n, temp, top_p, sd, stop)
                new = g.it.add(ids)
                g.ntok = len(g.it.ids)
                g.eos = g.it.eos
                word = len(ids) < n and not g.eos
            else:
                pid = self.b.tokenize(ctx["prompt_text"] + g.text)
                new, k, g.eos, word = self.b.complete_text(pid, n, temp, top_p, sd, stop)
                g.text += new
                g.ntok += k
                if k == 0 and not g.eos:
                    word = True
            fire = g.feed(new)
            out.push(g.raw(), done=False)
            if g.eos or word:
                return

    def _truncate(self, ctx, g: Gen, cut_char: int):
        """Cut the generation at cut_char (token boundary at or before it); returns the banned (next) token."""
        if g.it is not None:
            k = g.it.cut_index(cut_char)
            banned = g.it.ids[k] if k < len(g.it.ids) else None
            g.it.truncate(k)
            g.ntok = k
            g.eos = False
            g.det.truncate(len(g.it.text))
            return banned
        tail = g.text[cut_char:cut_char + 64]
        banned = None
        if tail:
            tt = self.b.tokenize(tail)
            banned = tt[0] if tt else None
        g.text = g.text[:cut_char]
        g.ntok = len(self.b.tokenize(g.text)) if g.text else 0
        g.eos = False
        g.det.truncate(cut_char)
        return banned

    # ---- raw completions
    def completion(self, body: dict) -> dict:
        t0 = time.time()
        rid = uuid.uuid4().hex[:16]
        max_tokens = int(body.get("max_tokens") or 128)
        seed = int(body.get("seed") or 0)
        temp = float(body["temperature"]) if body.get("temperature") is not None else 1.0
        top_p = float(body["top_p"]) if body.get("top_p") is not None else 1.0
        stop = body.get("stop")
        stop = [stop] if isinstance(stop, str) else (stop or None)
        v41 = isinstance(self.b, V41Backend)
        g = Gen(self.cfg, self.b.vocab if v41 else None)
        if v41:
            p = body.get("prompt")
            if isinstance(p, list):
                ctx = {"prompt_ids": p, "n_prompt": len(p)}
            else:   # string prompt: let the upstream tokenize it (BOS + encode), 0-token probe for the ids
                r = self.b.up.post("/v1/completions", {"prompt": p or "", "max_tokens": 1, "temperature": 0.0,
                                                       "return_token_ids": True})
                ctx = {"prompt_ids": r["prompt_token_ids"], "n_prompt": len(r["prompt_token_ids"])}
        else:
            p = body.get("prompt")
            pt = p if isinstance(p, str) else ""
            ctx = {"prompt_text": pt, "n_prompt": len(self.b.tokenize(pt))}
        out = _Emitter(None, 0, False)
        self._continue(ctx, g, None, max_tokens, temp, top_p, seed, stop, out)
        raw = g.raw()
        if stop:
            raw = _cut_stop(raw, stop)
        fin = "length" if g.ntok >= max_tokens else "stop"
        resp = {"id": "cmpl-lg" + rid, "object": "text_completion", "created": int(t0), "model": body.get("model"),
                "choices": [{"index": 0, "text": raw, "finish_reason": fin, "logprobs": None}],
                "usage": {"prompt_tokens": ctx["n_prompt"], "completion_tokens": g.ntok,
                          "total_tokens": ctx["n_prompt"] + g.ntok},
                "loopguard": {"version": VERSION, "hash": self.hash, "fired": bool(g.redraws), "redraws": g.redraws,
                              "eos": g.eos}}
        if v41 and body.get("return_token_ids"):
            resp["prompt_token_ids"] = ctx["prompt_ids"]
            resp["choices"][0]["token_ids"] = g.it.ids
        self.log({"t": _now(), "rid": rid, "kind": "completion", "fired": bool(g.redraws), "seed": seed,
                  "redraws": g.redraws, "completion_tokens": g.ntok, "hash": self.hash,
                  "wall_s": round(time.time() - t0, 3)})
        return resp


def _hit_stop(raw, stop):
    return any(s and s in raw for s in stop)


def _cut_stop(raw, stop):
    ks = [raw.find(s) for s in stop if s and s in raw]
    return raw[:min(ks)] if ks else raw


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class _Emitter:
    """Streams raw text to a streaming client with a hold-back, split into reasoning/content."""

    def __init__(self, emit, holdback: int, thinking):
        self.emit, self.hold, self.thinking = emit, holdback, thinking
        self.emitted = 0                 # raw chars released
        self.sent_r = 0
        self.sent_c = 0

    def push(self, raw: str, done: bool):
        if self.emit is None:
            return
        upto = len(raw) if done else max(self.emitted, len(raw) - self.hold)
        if upto <= self.emitted:
            return
        self.emitted = upto
        msg = split_raw(raw[:upto], bool(self.thinking))
        r, c = msg["reasoning_content"], msg["content"]
        if len(r) > self.sent_r:
            self.emit("reasoning_content", r[self.sent_r:])
            self.sent_r = len(r)
        if len(c) > self.sent_c:
            self.emit("content", c[self.sent_c:])
            self.sent_c = len(c)

    def finish_passthrough(self, msg):
        """No fire: release the rest of the upstream's own parsed message."""
        if self.emit is None:
            return
        r, c = msg.get("reasoning_content") or "", msg.get("content") or ""
        if len(r) > self.sent_r:
            self.emit("reasoning_content", r[self.sent_r:])
        if len(c) > self.sent_c:
            self.emit("content", c[self.sent_c:])
        if msg.get("tool_calls"):
            self.emit("tool_calls", msg["tool_calls"])


# ----------------------------------------------------------------------------- HTTP front
def make_handler(guard: Guard, up: Upstream):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            sys.stderr.write("[loopguard] " + fmt % a + "\n")

        def _forward(self, method):
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else None
            hdr = {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "accept", "authorization")}
            try:
                c, r = up.raw(method, self.path, body, hdr)
                data = r.read()
                c.close()
            except Exception as e:
                return self._json(502, {"error": {"message": f"upstream: {e}"}})
            self.send_response(r.status)
            self.send_header("Content-Type", r.getheader("Content-Type") or "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _json(self, status, obj):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._forward("GET")

        def do_POST(self):
            path = self.path.split("?")[0]
            if path not in ("/v1/chat/completions", "/v1/completions"):
                return self._forward("POST")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception as e:
                return self._json(400, {"error": {"message": f"invalid JSON: {e}"}})
            try:
                if path == "/v1/completions":
                    if body.get("stream"):
                        return self._json(400, {"error": {"message": "loopguard: streaming /v1/completions is not "
                                                          "supported (v41_server has none either)"}})
                    return self._json(200, guard.completion(body))
                if not body.get("stream"):
                    return self._json(200, guard.chat(body))
                self._stream_chat(body)
            except UpstreamError as e:
                return self._json(e.status if e.status >= 400 else 502, {"error": {"message": str(e)}})
            except Exception as e:  # noqa: BLE001
                return self._json(500, {"error": {"message": f"loopguard: {type(e).__name__}: {e}"}})

        def _stream_chat(self, body):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            cid = "chatcmpl-lg" + uuid.uuid4().hex[:16]
            created = int(time.time())
            model = body.get("model")

            def chunk(obj):
                data = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode()
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            def emit(kind, val):
                d = {kind: val}
                chunk({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                       "choices": [{"index": 0, "delta": d, "finish_reason": None}]})

            chunk({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
            try:
                r = guard.chat(body, emit=emit)
                fin = r["choices"][0]["finish_reason"]
                chunk({"id": cid, "object": "chat.completion.chunk", "created": created, "model": r.get("model"),
                       "choices": [{"index": 0, "delta": {}, "finish_reason": fin}]})
                chunk({"id": cid, "object": "chat.completion.chunk", "created": created, "model": r.get("model"),
                       "choices": [], "usage": r.get("usage"), "loopguard": r.get("loopguard")})
            except Exception as e:  # noqa: BLE001
                chunk({"error": {"message": f"loopguard: {type(e).__name__}: {e}"}})
            data = b"data: [DONE]\n\n"
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n0\r\n\r\n")
            self.wfile.flush()

    return H


def build_guard(a) -> tuple[Guard, Upstream]:
    up = Upstream(a.upstream)
    cfg = D.FROZEN
    if a.set:
        kv = {}
        for x in a.set:
            k, v = x.split("=", 1)
            t = type(getattr(cfg, k))
            kv[k] = (v.lower() in ("1", "true", "yes")) if t is bool else t(v)
        cfg = dataclasses.replace(cfg, **kv)
    pol = Policy(max_redraws=a.max_redraws, span=a.span, redraw_temperature=a.redraw_temperature,
                 redraw_top_p=a.redraw_top_p, ban_tries=a.ban_tries, chunk=a.chunk, on_cap=a.on_cap)
    if a.backend == "v41":
        if not a.tokenizer:
            raise SystemExit("--backend v41 needs --tokenizer tokenizer.json")
        be = V41Backend(up, ByteVocab(a.tokenizer))
    else:
        be = LlamaBackend(up)
    return Guard(be, cfg, pol, a.log), up


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--backend", choices=["v41", "llama"], required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--log", default=None)
    ap.add_argument("--set", action="append", help="detector Config override k=v (not for the registered gate)")
    p = Policy()
    ap.add_argument("--max-redraws", type=int, default=p.max_redraws)
    ap.add_argument("--span", type=int, default=p.span)
    ap.add_argument("--redraw-temperature", type=float, default=p.redraw_temperature)
    ap.add_argument("--redraw-top-p", type=float, default=p.redraw_top_p)
    ap.add_argument("--ban-tries", type=int, default=p.ban_tries)
    ap.add_argument("--chunk", type=int, default=p.chunk)
    ap.add_argument("--on-cap", choices=["finish", "stop"], default=p.on_cap)
    a = ap.parse_args(argv)
    guard, up = build_guard(a)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(guard, up))
    print(f"[loopguard] {VERSION} hash {guard.hash} backend {a.backend} -> {a.upstream} on {a.host}:{a.port} "
          f"detector {json.dumps(guard.cfg.asdict())} policy {json.dumps(guard.pol.asdict())}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
