#!/usr/bin/env python3
"""G-GGUF template / EOS / stop check (coordinator amendment (3), SPRINT_LOG dca4fa0).

Runs INSIDE the q_gguf.sh gpu-serve job against a llama-server that serves the converted GGUF with its EMBEDDED chat
template (no --chat-template-file) and --no-prefill-assistant (so a conversation ending in an assistant turn renders
complete, as the goldens do).

  template   the 5 goldens in $V41_SRC/encoding/tests + the ops/r1214/g_enc.py parallel-call conversation (thinking and
             chat): server /apply-template -> /tokenize (parse_special, no add_special) vs the checkpoint's
             encode_messages + tokenize_prompt (ops/lib/chatenc), token for token. Any mismatch = template_match false.
             Each case also records an OFFLINE jinja2 render of the same embedded template from the raw messages, so a
             mismatch is attributable: template wrong (offline differs too) vs llama-server's message conversion
             (offline matches, server differs: llama.cpp's common_chat_msg keeps only role/content/reasoning_content/
             tool_calls/tool_call_id/name, so per-message tools / task / mask never reach the template).
  served     /props chat_template == the 1214 chat_template.jinja bytes.
  eos_ids    GGUF header eos/eot/eom/bos ids; terminator_ok iff the turn terminator (encoding.py eos_token) is one of
             eos/eot/eom (only one eos id fits a GGUF header).
  stop       real generations end at the terminator: /completion on checkpoint-tokenized ids -> stop_type "eos";
             /v1/chat/completions chat + thinking -> finish_reason "stop", under max_tokens, no role token in the text.

Usage (python -I):  gguf_tmpl_check.py --base URL --gguf FILE --template JINJA --out JSON
Exit 0 iff template_match and terminator_ok and stop_ok.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import chatenc, env  # noqa: E402

ROLE_TOKENS = ("<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "<｜end▁of▁sentence｜>", "<｜begin▁of▁sentence｜>")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def post(base: str, path: str, body: dict, timeout: int = 600) -> tuple[int, dict | str]:
    req = urllib.request.Request(base.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:600]
    except Exception as e:  # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}"[:600]


def get(base: str, path: str) -> dict:
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=60) as r:
        return json.loads(r.read())


def first_diff(a, b) -> int:
    return next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))


def tok_diff(got: list[int], want: list[int], be) -> dict:
    i = first_diff(got, want)
    piece = lambda ids: [be.decode([t], skip_special_tokens=False) for t in ids]  # noqa: E731
    return {"at": i, "n_got": len(got), "n_want": len(want), "got": got[max(0, i - 6):i + 8],
            "want": want[max(0, i - 6):i + 8], "got_text": piece(got[max(0, i - 6):i + 8]),
            "want_text": piece(want[max(0, i - 6):i + 8])}


def text_diff(got: str, want: str) -> dict:
    i = first_diff(got, want)
    return {"at": i, "len_got": len(got), "len_want": len(want), "got": got[max(0, i - 60):i + 80],
            "want": want[max(0, i - 60):i + 80]}


def offline_env():
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def rx(msg):
        raise jinja2.exceptions.TemplateError(msg)
    e = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    e.globals["raise_exception"] = rx
    e.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, separators=None, sort_keys=False: \
        json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    return e


def obj_args(msgs: list[dict]) -> list[dict]:
    """llama.cpp hands templates object tool-call arguments; do the same offline."""
    msgs = copy.deepcopy(msgs)
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            a = tc.get("function", {}).get("arguments")
            if isinstance(a, str):
                tc["function"]["arguments"] = json.loads(a)
    return msgs


def request_for(messages: list[dict], tools, mode: str, effort) -> dict:
    """OpenAI request body for /apply-template: message-level tools lifted to the top level when exactly one message
    carries them (the only form the chat API has); everything else sent as is."""
    msgs = copy.deepcopy(messages)
    carried = [m for m in msgs if m.get("tools")]
    lifted = False
    if tools is None and len(carried) == 1:
        tools, lifted = carried[0]["tools"], True
    for m in msgs:
        m.pop("tools", None)
        for tc in m.get("tool_calls") or []:
            a = tc.get("function", {}).get("arguments")
            if a is not None and not isinstance(a, str):
                tc["function"]["arguments"] = json.dumps(a, ensure_ascii=False)
    kw = {"thinking_mode": mode}
    if effort is not None:
        kw["reasoning_effort"] = effort
    body = {"messages": msgs, "add_generation_prompt": msgs[-1]["role"] != "assistant",
            "chat_template_kwargs": kw, "enable_thinking": mode == "thinking"}
    if tools:
        body["tools"] = tools
    return body, lifted


_MEDIA_MARKER = None  # set from /props (owner amendment 2026-12-15)


def check_case(name, raw_msgs, raw_tools, mode, effort, ref_prompt, E, be, base, tpl_obj) -> dict:
    want_text = str(ref_prompt)
    want_ids = chatenc.tokenize(ref_prompt, be, E=E)
    body, lifted = request_for(raw_msgs, raw_tools, mode, effort)
    c = {"case": name, "mode": mode, "reasoning_effort": effort, "tools_lifted_to_top_level": lifted,
         "n_tokens_ref": len(want_ids)}
    st, r = post(base, "/apply-template", body)
    if st != 200 or not isinstance(r, dict) or "prompt" not in r:
        c.update(ok=False, error=f"/apply-template {st}: {r if isinstance(r, str) else json.dumps(r)[:300]}")
    else:
        got_text = r["prompt"]
        # OWNER AMENDMENT 2026-12-15 (SPRINT_LOG): llama-server renders each image as its random media marker (mtmd puts
        # the embeddings there); map it back to DeepSeek's image token before tokenizing, so the comparison is token-exact.
        if _MEDIA_MARKER and _MEDIA_MARKER in got_text:
            got_text = got_text.replace(_MEDIA_MARKER, "<｜deepseek_image｜>")
            c["media_marker_mapped"] = True
        # 12-16 (fork f40d8b978): the server tokenizes 1214 prompts by control spans (user text stays ordinary text, as
        # encoding.py tokenize_prompt); /apply-template returns those served ids as "tokens" (text-only prompts).
        # Prefer them: /tokenize with parse_special re-creates the pre-fix tokenization and is kept as a cross-check.
        st2, t = post(base, "/tokenize", {"content": got_text, "add_special": False, "parse_special": True})
        tok_ids = t.get("tokens") if st2 == 200 and isinstance(t, dict) else None
        if isinstance(r.get("tokens"), list) and not c.get("media_marker_mapped"):
            got_ids, c["ids_source"] = r["tokens"], "apply-template served tokens (control spans)"
            c["ids_equal_tokenize_parse_special"] = tok_ids == want_ids
        else:
            got_ids, c["ids_source"] = tok_ids, "/tokenize parse_special"
        c["text_equal"] = got_text == want_text
        c["ids_equal"] = got_ids == want_ids
        c["ok"] = bool(c["ids_equal"])
        if got_ids is None:
            c["error"] = f"/tokenize {st2}: {str(t)[:300]}"
        elif not c["ids_equal"]:
            c["token_diff"] = tok_diff(got_ids, want_ids, be)
        if not c["text_equal"]:
            c["text_diff"] = text_diff(got_text, want_text)
    # attribution: the same embedded template rendered offline from the RAW messages (all fields kept)
    try:
        off = tpl_obj.render(messages=obj_args(raw_msgs), tools=raw_tools, add_generation_prompt=raw_msgs[-1]["role"] != "assistant",
                             thinking_mode=mode, thinking=mode == "thinking", enable_thinking=mode == "thinking",
                             reasoning_effort=effort, bos_token=E.bos_token, eos_token=E.eos_token)
        c["offline_template_equal"] = off == want_text
        if not c["offline_template_equal"]:
            c["offline_diff"] = text_diff(off, want_text)
    except Exception as e:  # noqa: BLE001
        c["offline_template_equal"], c["offline_error"] = False, f"{type(e).__name__}: {str(e)[:200]}"
    if not c.get("ok"):
        c["cause"] = ("server_message_conversion" if c.get("offline_template_equal") else "template")
    return c


API_CASES = {"golden_1", "golden_2", "golden_5", "parallel_plain"}


def plain_parallel(conv: list[dict]) -> list[dict]:
    """g_enc's parallel-call conversation with every namespace removed (tool defs and calls)."""
    conv = copy.deepcopy(conv)
    for m in conv:
        for t in m.get("tools") or []:
            t.pop("namespace", None)
        for tc in m.get("tool_calls") or []:
            tc.pop("namespace", None)
    assert conv[0]["role"] == "system" and conv[0].get("tools"), "tools must sit on the leading system message"
    assert sum(len(m.get("tool_calls") or []) >= 2 for m in conv) >= 1, "needs a 2+ invoke calls block"
    return conv


def rule_a(res: dict) -> bool:
    """REGISTERED (SPRINT_LOG dca4fa0): the 5 goldens + parallel_rt (thinking, chat) token-identical on the server."""
    cases = res.get("template_cases") or []
    return bool(len(cases) == 7 and all(c.get("ok") for c in cases) and res.get("served_template_equal")
                and all(c.get("ref_equals_golden_file", True) for c in cases))


def rule_b(res: dict) -> bool:
    """Option (b), DECIDED by the coordinator 12-14 12:54 (SPRINT_LOG) -- the G-GGUF template rule: the embedded template byte-exact offline on all 7 (+ parallel_plain)
    AND token-identical on the server for the API-expressible cases (goldens 1, 2, 5 + parallel_plain x2)."""
    cases, extra = res.get("template_cases") or [], res.get("template_extra_cases") or []
    allc = cases + extra
    api = [c for c in allc if c["case"] in API_CASES]
    return bool(len(cases) == 7 and len(extra) == 2 and res.get("served_template_equal")
                and all(c.get("offline_template_equal") for c in allc) and len(api) == 5 and all(c.get("ok") for c in api)
                and all(c.get("ref_equals_golden_file", True) for c in cases))


def stop_tests(base: str, model: str, E, be) -> list[dict]:
    out = []
    msgs = [{"role": "user", "content": "Reply with exactly one word: hello."}]
    ids = chatenc.encode(msgs, be, "chat", E=E)
    t0 = time.time()
    st, r = post(base, "/completion", {"prompt": ids, "n_predict": 512, "temperature": 0, "cache_prompt": False}, 1800)
    c = {"test": "completion_ids_chat", "http": st, "s": round(time.time() - t0, 1)}
    if st == 200 and isinstance(r, dict):
        txt = r.get("content", "")
        c.update(stop_type=r.get("stop_type"), stopped_eos=r.get("stopped_eos"), n_predicted=r.get("tokens_predicted"),
                 text=txt[:200], role_token_in_text=any(x in txt for x in ROLE_TOKENS))
        c["ok"] = (r.get("stop_type") == "eos" or r.get("stopped_eos") is True) and not c["role_token_in_text"]
    else:
        c.update(ok=False, error=str(r)[:300])
    out.append(c)
    for mode, mx, q in (("chat", 1024, "Name three primary colors, comma separated."),
                        ("thinking", 8192, "What is 17 * 23? Answer with the number.")):
        t0 = time.time()
        st, r = post(base, "/v1/chat/completions",
                     {"model": model, "messages": [{"role": "user", "content": q}], "max_tokens": mx, "temperature": 0,
                      "chat_template_kwargs": {"thinking_mode": mode}, "enable_thinking": mode == "thinking"}, 3600)
        c = {"test": f"chat_{mode}", "http": st, "max_tokens": mx, "s": round(time.time() - t0, 1)}
        if st == 200 and isinstance(r, dict) and r.get("choices"):
            ch = r["choices"][0]
            msg = ch.get("message") or {}
            txt = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
            ntok = (r.get("usage") or {}).get("completion_tokens")
            c.update(finish_reason=ch.get("finish_reason"), completion_tokens=ntok, text=(msg.get("content") or "")[:200],
                     role_token_in_text=any(x in txt for x in ROLE_TOKENS) or "\nUser:" in txt)
            c["ok"] = ch.get("finish_reason") == "stop" and ntok is not None and ntok < mx and not c["role_token_in_text"]
        else:
            c.update(ok=False, error=str(r)[:300])
        out.append(c)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--model", default="model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    hfrel = _load("hfrel_r1214", REPO / "ops" / "r1214" / "hfrel.py")
    g_enc = _load("g_enc_r1214", REPO / "ops" / "r1214" / "g_enc.py")
    E = chatenc.load()
    if not chatenc.has_spans(E):
        raise SystemExit(f"{env.ENCODING}: not a 1214 encoder")
    be = chatenc._backend(Path(os.environ["V41_SRC"]) / "tokenizer.json")
    tpl_text = Path(a.template).read_text()
    res: dict = {"gguf": a.gguf, "base": a.base}

    # ---- header ids
    def kv(k):
        try:
            return hfrel.gguf_kv(a.gguf, k)
        except KeyError:
            return None
    term = be.token_to_id(E.eos_token)
    ids = {k: kv(f"tokenizer.ggml.{k}") for k in ("eos_token_id", "eot_token_id", "eom_token_id", "bos_token_id",
                                                   "add_bos_token", "add_eos_token")}
    ids["terminator"] = E.eos_token
    ids["terminator_id"] = term
    ids["terminator_ok"] = term is not None and term in {ids["eos_token_id"], ids["eot_token_id"], ids["eom_token_id"]}
    ids["header_template_equal"] = kv("tokenizer.chat_template") == tpl_text
    res["eos_ids"] = ids

    # ---- served template
    try:
        props = get(a.base, "/props")
        # OWNER AMENDMENT 2026-12-15: the jinja lexer drops ONE trailing newline (as Jinja2's keep_trailing_newline=False),
        # so /props returns the template minus it; the GGUF header copy stays byte-exact (header_template_equal).
        res["served_template_equal"] = props.get("chat_template") in (tpl_text, tpl_text.removesuffix("\n"))
        res["served_template_exact"] = props.get("chat_template") == tpl_text
        global _MEDIA_MARKER
        _MEDIA_MARKER = props.get("media_marker")
        res["media_marker_present"] = bool(_MEDIA_MARKER)
    except Exception as e:  # noqa: BLE001
        res["served_template_equal"], res["props_error"] = False, f"{type(e).__name__}: {e}"[:300]

    tpl_obj = offline_env().from_string(tpl_text)
    cases = []
    tests = Path(os.environ["V41_SRC"]) / "encoding" / "tests"
    for inp in sorted(tests.glob("test_input_*.json"), key=lambda p: int(p.stem.split("_")[-1])):
        n = int(inp.stem.split("_")[-1])
        raw = json.loads(inp.read_text())
        raw_msgs, raw_tools = (raw, None) if isinstance(raw, list) else (raw["messages"], raw.get("tools"))
        case = E.load_cases(str(inp))[0]
        mode = case.get("thinking_mode") or "chat"
        effort = case.get("reasoning_effort")
        ref, _ = chatenc.render(case["messages"], mode, E=E, context=case.get("context"), reasoning_effort=effort,
                                return_multi_modal_data=True)
        want_file = (tests / f"test_output_{n}.txt").read_text()
        c = check_case(f"golden_{n}", raw_msgs, raw_tools, mode, effort, ref, E, be, a.base, tpl_obj)
        c["ref_equals_golden_file"] = str(ref) == want_file
        cases.append(c)
    conv = g_enc.parallel_conversations()
    for mode in ("thinking", "chat"):
        ref = chatenc.render(conv, mode, E=E)
        cases.append(check_case("parallel_rt", conv, None, mode, None, ref, E, be, a.base, tpl_obj))
    # REPORTED separately (not in the registered 7): the same parallel-call conversation without namespaces
    # (plain tool names, tools on the leading system message), i.e. expressible in the OpenAI chat API
    plain = plain_parallel(conv)
    extra = []
    for mode in ("thinking", "chat"):
        ref = chatenc.render(plain, mode, E=E)
        extra.append(check_case("parallel_plain", plain, None, mode, None, ref, E, be, a.base, tpl_obj))
    res["template_cases"] = cases
    res["template_extra_cases"] = extra
    res["template_n"] = len(cases)
    res["template_n_ok"] = sum(bool(c.get("ok")) for c in cases)
    res["template_match"] = rule_a(res)
    res["template_match_rule_b"] = rule_b(res)

    res["stop"] = stop_tests(a.base, a.model, E, be)
    res["stop_ok"] = len(res["stop"]) == 3 and all(c.get("ok") for c in res["stop"])
    res["ok"] = bool(res["template_match"] and ids["terminator_ok"] and res["stop_ok"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"template {res['template_n_ok']}/{res['template_n']} served_equal={res['served_template_equal']} "
          f"terminator_ok={ids['terminator_ok']} (eos={ids['eos_token_id']} eot={ids['eot_token_id']} "
          f"eom={ids['eom_token_id']}) stop_ok={res['stop_ok']}")
    print(f"rule (b) template_match={res['template_match_rule_b']}; parallel_plain: "
          + ", ".join(f"{c['mode']} {'ok' if c.get('ok') else 'MISMATCH ' + str(c.get('cause'))}" for c in extra))
    for c in cases:
        if not c.get("ok"):
            print(f"  MISMATCH {c['case']} {c['mode']}: cause={c.get('cause')} {c.get('error', '')}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
