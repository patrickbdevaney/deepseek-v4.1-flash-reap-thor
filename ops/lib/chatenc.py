"""DeepSeek V4.1 chat encoding for ops/: render, tokenize and parse through the CHECKPOINT'S OWN encoding.py.

The checkpoint is selected by V41_SRC (ops/lib/env.py: ENCODING = SRC/"encoding"); unset = 1017. Nothing here
re-implements the prompt format: every rendered byte comes from that checkpoint's encode_messages.

What 1214 changed (G-ENC, ops/r1214/g_enc.py):
  * The prompt TEXT is byte-identical to 1017 for every input (same templates, same golden vectors).
  * encode_messages now returns a `_Prompt` (a str subclass) that records which character spans are control
    tokens. `tokenize_prompt(prompt, tokenizer)` gives those spans their added-token ids and encodes everything
    else as ORDINARY text, so "<think>", "｜DSML｜", "<｜User｜>" ... typed in user/system/tool text no longer
    become control tokens. The eight grounding markers (<｜ref｜> <｜box｜> <｜point｜> <｜polygon｜> and closers)
    stay control tokens only in assistant content, reasoning and tool-call arguments.
  * 1017 has no tokenize_prompt: the whole string is encoded with added tokens matched anywhere, which is
    what `tokenizer.encode(prompt)` / ops.lib.tok.Tok.encode always did. `tokenize()` below keeps exactly
    that for 1017, so 1017 token ids are unchanged.

TRAP: str(prompt), json round trips, f-strings, slicing and `prompt + completion_text` lose or do not extend the
spans; a 1214 prompt that lost its spans tokenizes every control token as plain text. Render the whole
conversation (including the assistant turn) with render(), then tokenize() the intact result. tokenize() raises
on a plain str under 1214 instead of silently producing broken ids.

Parsing: parse() is the reference parse_message_from_completion_text (unchanged 1017 -> 1214; it already loops
over every invoke in one calls block), with a tolerant fallback for drifted DSML that also returns every invoke
of the block, in order (Python twin of cuda/include/dsml_tolerant.h, simplified).
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

from ops.lib import env

_MODS: dict[str, ModuleType] = {}


def load(encoding_dir: Path | str | None = None) -> ModuleType:
    """The checkpoint's encoding.py as a module (default env.ENCODING, i.e. $V41_SRC/encoding).

    Each directory gets its own module name, so a 1017 and a 1214 encoder can coexist in one process (their
    _Prompt classes are distinct; always tokenize with the module that rendered)."""
    d = Path(encoding_dir or env.ENCODING).resolve()
    key = str(d)
    if key not in _MODS:
        name = "v41enc_" + re.sub(r"\W", "_", key)[-80:]
        spec = importlib.util.spec_from_file_location(name, d / "encoding.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _MODS[key] = mod
    return _MODS[key]


def has_spans(E: ModuleType) -> bool:
    """True for 1214+ encoders (control-token spans + tokenize_prompt)."""
    return hasattr(E, "tokenize_prompt") and hasattr(E, "_Prompt")


def render(messages: list[dict], thinking_mode: str = "chat", E: ModuleType | None = None, **kw) -> Any:
    """E.encode_messages verbatim (kw: context, drop_thinking, add_default_bos_token, reasoning_effort,
    return_multi_modal_data). Keep the result intact for tokenize()."""
    E = E or load()
    return E.encode_messages(messages, thinking_mode=thinking_mode, **kw)


def _backend(tok) -> Any:
    """A `tokenizers.Tokenizer` from: ops.lib.tok.Tok / HF fast tokenizer (.backend_tokenizer) / Tokenizer / path."""
    if isinstance(tok, (str, Path)):
        from tokenizers import Tokenizer
        p = Path(tok)
        return Tokenizer.from_file(str(p / "tokenizer.json" if p.is_dir() else p))
    return getattr(tok, "backend_tokenizer", tok)


def tokenize(prompt: str, tok, E: ModuleType | None = None) -> list[int]:
    """Token ids of a rendered prompt exactly as the checkpoint's inference path makes them.

    1214+: E.tokenize_prompt (span-aware; plain str rejected). 1017: backend.encode(prompt) with added tokens
    matched literally and no special tokens added -- byte-identical to Tok.encode / tokenizer.encode(prompt)."""
    E = E or load()
    be = _backend(tok)
    if has_spans(E):
        if not isinstance(prompt, E._Prompt):
            raise TypeError("1214 encoding: tokenize the intact prompt returned by render()/encode_messages "
                            "(a plain str has lost its control-token spans)")
        return E.tokenize_prompt(prompt, SimpleNamespace(backend_tokenizer=be))
    return be.encode(str(prompt), add_special_tokens=False).ids


def encode(messages: list[dict], tok, thinking_mode: str = "chat", E: ModuleType | None = None, **kw) -> list[int]:
    E = E or load()
    return tokenize(render(messages, thinking_mode, E=E, **kw), tok, E=E)


# ----------------------------------------------------------------------------------------------- parsing
_TAG = re.compile(r"<(/?)(｜DSML｜)?[ \t]*([A-Za-z_]+)([^<>\n]{0,1024})>")
_CALLS = {"calls", "tool_calls", "function_calls"}
_PARAM = {"parameter", "param"}
_CLOSERS = {"parameter", "param", "invoke", "function", "assistant", "calls", "tool_calls", "function_calls",
            "tool_call", "arguments", "args", "tool", "call"}


def _attr(attrs: str, key: str) -> str | None:
    m = re.search(rf'(?:^|\s){key}\s*=\s*(["\'])(.*?)\1', attrs)
    return m.group(2) if m else None


def _schema_types(tools) -> dict[str, dict[str, str]]:
    out = {}
    for t in tools or []:
        fn = t.get("function", t)
        props = ((fn.get("parameters") or {}).get("properties") or {})
        out[fn.get("name", "")] = {k: (v or {}).get("type") for k, v in props.items() if isinstance(v, dict)}
    return out


def _value(raw: str, string_attr: str | None, typ: str | None):
    if string_attr == "true" or (string_attr is None and typ == "string"):
        return raw
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return raw


def parse_tolerant(text: str, thinking_mode: str = "chat", tools=None) -> dict:
    """Every invoke after a calls opener, in order; drifted tags (no DSML token, generic </parameter>,
    missing closers) accepted. Content stops at the first ｜DSML｜. Arguments are JSON strings (OpenAI)."""
    E = load()
    eos, te, ts = E.eos_token, E.thinking_end_token, E.thinking_start_token
    body = text[len(ts):] if text.startswith(ts) else text
    reasoning = ""
    if thinking_mode == "thinking" and te in body:
        reasoning, body = body.split(te, 1)
    k = body.find(eos)
    if k >= 0:
        body = body[:k]
    opener = None
    for m in _TAG.finditer(body):
        if not m.group(1) and m.group(2) and m.group(3) in _CALLS:
            opener = m
            break
    cut = body.find("｜DSML｜")
    content = body[: cut if cut >= 0 else len(body)]
    if opener is not None:
        content = body[: opener.start()]
        content = content[:-2] if content.endswith("\n\n") else content
    calls = []
    if opener is not None:
        blk = body[opener.end():]
        types = _schema_types(tools)
        invs = [m for m in _TAG.finditer(blk) if not m.group(1) and m.group(3) == "invoke" and _attr(m.group(4), "name")]
        for j, inv in enumerate(invs):
            seg = blk[inv.end(): invs[j + 1].start() if j + 1 < len(invs) else len(blk)]
            qname = _attr(inv.group(4), "name")
            ns, name = (qname.split("::", 1) if "::" in qname else (None, qname))
            ps = [m for m in _TAG.finditer(seg) if not m.group(1) and m.group(3) in _PARAM and _attr(m.group(4), "name")]
            args = {}
            for i, p in enumerate(ps):
                end = ps[i + 1].start() if i + 1 < len(ps) else len(seg)
                vs = seg[p.end():end]
                # value runs to the FIRST param closer followed only by whitespace/closing tags (dsml_tolerant.h)
                val = None
                for c in [m for m in _TAG.finditer(vs) if m.group(1) and m.group(3) in _PARAM]:
                    rest = vs[c.end():]
                    if re.fullmatch(r"(?:\s|</(?:｜DSML｜)?[ \t]*[A-Za-z_]+\s*>)*", rest):
                        val = vs[: c.start()]
                        break
                if val is None:
                    val = re.sub(r"(?:\s|</(?:｜DSML｜)?[ \t]*[A-Za-z_]+\s*>)*$", "", vs)
                key = _attr(p.group(4), "name")
                args[key] = _value(val, _attr(p.group(4), "string"), types.get(qname, {}).get(key))
            call = {"type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
            if ns is not None:
                call["namespace"] = ns
            calls.append(call)
    return {"role": "assistant", "content": content, "reasoning_content": reasoning, "tool_calls": calls}


def parse(text: str, thinking_mode: str = "chat", tolerant: bool = True, tools=None, E: ModuleType | None = None) -> dict:
    """Reference parse (strict, every invoke of the calls block in order); tolerant fallback when it raises."""
    E = E or load()
    try:
        return E.parse_message_from_completion_text(text, thinking_mode=thinking_mode)
    except (AssertionError, ValueError):
        if not tolerant:
            raise
        return parse_tolerant(text, thinking_mode, tools)


def merge_tool_call_deltas(acc: list | None, deltas: list) -> list:
    """Accumulate OpenAI streaming `tool_calls` deltas. Fragments with an `index` merge into that call (name set
    once, `arguments` concatenated) -- llama-server streams parallel calls this way; a delta without `index`
    (or a whole call) is appended. Result is in index order, without `index` keys."""
    acc = list(acc or [])
    for d in deltas or []:
        i = d.get("index")
        if i is None:
            acc.append({k: v for k, v in d.items() if k != "index"})
            continue
        while len(acc) <= i:
            acc.append(None)
        cur = acc[i]
        if cur is None:
            acc[i] = {k: v for k, v in d.items() if k != "index"}
            acc[i]["function"] = dict(d.get("function") or {})
            continue
        for k, v in d.items():
            if k == "index":
                continue
            if k == "function":
                f = cur.setdefault("function", {})
                for fk, fv in (v or {}).items():
                    if fk == "arguments":
                        f["arguments"] = (f.get("arguments") or "") + (fv or "")
                    elif fv and not f.get(fk):
                        f[fk] = fv
            elif v and not cur.get(k):
                cur[k] = v
    return [c for c in acc if c is not None]
