#!/usr/bin/env python3
"""G-ENC (registered in docs/SPRINT_LOG.md): our prompt renderer + DSML tool-call parser are ported to the 1214
encoding.py, pass its 5 golden tests (encoding/tests) and a parallel-tool-call round trip.

CPU only, no model, no server. Run:
    CUDA_VISIBLE_DEVICES="" V41_SRC=~/models/DeepSeek-V4.1-Flash-1214 .venv/bin/python -I ops/r1214/g_enc.py
Writes $V41_WORK/1214/gates/g_enc.json  {"verdict": "PASS"|"FAIL", ...}.

GATING checks
  golden_ckpt      the 5 goldens through the checkpoint's encoding.py (a scratch COPY, never the checkpoint dir)
  golden_ours      the same 5 through ops/lib/chatenc (V41_SRC-selected), text AND token ids == tokenize_prompt
  parallel_rt      conversations with >= 2 invokes in one calls block + tool results (chat and thinking):
                   our render == checkpoint render, our ids == checkpoint tokenize_prompt ids, decode(ids) == text,
                   every assistant turn parsed back by chatenc.parse (strict) AND chatenc.parse_tolerant gives the
                   source calls/args in order; a drifted 2-invoke completion parses tolerant to both calls
  parity_1017      1017 untouched: chatenc on the 1017 checkpoint renders its goldens byte-exact and tokenizes
                   exactly like the old Tok.encode; 1017 text == 1214 text on all smoke prompts
REPORTED (not gating; compiled servers are not rebuilt here)
  smoke_tokens     per smoke prompt: 1214 tokenize_prompt ids vs 1017-style literal encode (= CUDA server
                   tokenizer_dsv4.h and llama.cpp parse_special=true)
  cpp_encoder      cuda/build/gate_encoding_v41 (prebuilt, host-only) on the 1214 goldens and on the smoke prompts
  jinja            1214 chat_template.jinja and our GGUF template rendered by jinja2 vs encoding.py on the smoke set
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CKPT = Path(os.environ.get("G_ENC_CKPT", Path.home() / "models" / "DeepSeek-V4.1-Flash-1214"))
CKPT_1017 = Path(os.environ.get("G_ENC_CKPT_1017", Path.home() / "models" / "DeepSeek-V4.1-Flash-1017"))
os.environ.setdefault("V41_SRC", str(CKPT))
sys.path.insert(0, str(REPO))
from ops.lib import chatenc, env  # noqa: E402

OUT = env.WORK / "1214" / "gates" / "g_enc.json"
SCRATCH = env.WORK / "1214" / "gates" / "g_enc_scratch"
SMOKE = REPO / "ops" / "r1214" / "smoke_prompts.json"
CPP_GATE = REPO / "cuda" / "build" / "gate_encoding_v41"
GGUF_TEMPLATE = REPO / "llamacpp" / "fork-pub" / "models" / "templates" / "deepseek-ai-DeepSeek-V4.1-Flash.jinja"


def _norm_calls(calls):
    out = []
    for c in calls or []:
        a = c["function"].get("arguments")
        a = json.loads(a) if isinstance(a, str) else a
        out.append((c.get("namespace"), c["function"]["name"], json.dumps(a, sort_keys=True, ensure_ascii=False)))
    return out


def server_messages(p: dict) -> list[dict]:
    """cuda/include/openai_api.h parse_chat_request: tools -> first system message, else a new empty system."""
    msgs = copy.deepcopy(p["messages"])
    if p.get("tools"):
        for m in msgs:
            if m.get("role") == "system":
                m["tools"] = p["tools"]
                break
        else:
            msgs.insert(0, {"role": "system", "content": "", "tools": p["tools"]})
    return msgs


# ------------------------------------------------------------------------------------------------ golden
def golden(E, tests: Path, tok=None, use_ours=False) -> dict:
    res = {"n": 0, "pass": 0, "fail": []}
    for inp in sorted(tests.glob("test_input_*.json"), key=lambda p: int(p.stem.split("_")[-1])):
        n = int(inp.stem.split("_")[-1])
        want = (tests / f"test_output_{n}.txt").read_text()
        res["n"] += 1
        try:
            case = E.load_cases(str(inp))[0]
            if use_ours:
                prompt, _ = chatenc.render(case["messages"], case.get("thinking_mode") or "chat", E=E,
                                           context=case.get("context"), reasoning_effort=case.get("reasoning_effort"),
                                           return_multi_modal_data=True)
            else:
                prompt, _ = E.encode_case(case, thinking_mode="chat")
            ok = prompt == want
            if ok and tok is not None:
                ids = chatenc.tokenize(prompt, tok, E=E)
                ok = (not chatenc.has_spans(E) or ids == E.tokenize_prompt(prompt, tok)) and \
                    tok.backend_tokenizer.decode(ids, skip_special_tokens=False) == want
        except Exception as e:  # noqa: BLE001
            ok = False
            res["fail"].append(f"{n}: {type(e).__name__}: {str(e)[:160]}")
            continue
        if ok:
            res["pass"] += 1
        else:
            res["fail"].append(f"{n}: mismatch")
    res["ok"] = res["n"] == 5 and res["pass"] == 5
    return res


# ------------------------------------------------------------------------------------------------ parallel
W = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                                     "detail": {"type": "object"}}, "required": ["city"]}}}
T = {"type": "function", "namespace": "clock", "function": {"name": "get_time", "description": "Local time.",
     "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}, "required": ["timezone"]}}}


def parallel_conversations():
    calls1 = [
        {"id": "c0", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Tokyo", "days": 2})}},
        {"id": "c1", "type": "function", "function": {"name": "get_weather",
                                                      "arguments": json.dumps({"city": "Oslo <b>&</b>\nline2", "detail": {"wind": True, "uv": [1, 2]}}, ensure_ascii=False)}},
        {"id": "c2", "type": "function", "namespace": "clock", "function": {"name": "get_time", "arguments": json.dumps({"timezone": "Asia/Tokyo"})}},
    ]
    calls2 = [
        {"id": "d0", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Lima"})}},
        {"id": "d1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Quito"})}},
    ]
    base = [
        {"role": "system", "content": "You are a helpful assistant.", "tools": [W, T]},
        {"role": "user", "content": "Weather in Tokyo and Oslo, and the time in Tokyo, all at once please."},
        {"role": "assistant", "content": "Looking these up in parallel.", "reasoning_content": "Three independent lookups.",
         "tool_calls": calls1},
        # results deliberately out of call order: the encoder sorts them by call order
        {"role": "tool", "tool_call_id": "c2", "content": "09:15 JST"},
        {"role": "tool", "tool_call_id": "c0", "content": json.dumps({"temp_c": 18})},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"temp_c": 3})},
        {"role": "assistant", "content": "Tokyo 18C, Oslo 3C, 09:15 in Tokyo.", "reasoning_content": "Summarise."},
        {"role": "user", "content": "Now Lima and Quito."},
        {"role": "assistant", "content": "", "reasoning_content": "Two more.", "tool_calls": calls2},
        {"role": "tool", "tool_call_id": "d0", "content": "warm"},
        {"role": "tool", "tool_call_id": "d1", "content": "mild"},
        {"role": "assistant", "content": "Lima is warm, Quito is mild.", "reasoning_content": "Done."},
    ]
    return base


DRIFTED = ("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<parameter name=\"city\" string=\"true\">Paris</parameter>\n"
           "</invoke>\n<｜DSML｜ invoke name=\"clock::get_time\">\n<parameter name=\"timezone\" string=\"true\">Europe/Paris</parameter>\n"
           "</parameter>\n</function>\n</assistant><｜end▁of▁sentence｜>")


def parallel_rt(E_ours, E_ckpt, tok) -> dict:
    res = {"cases": [], "ok": True}
    msgs = parallel_conversations()
    for mode in ("thinking", "chat"):
        c = {"mode": mode}
        p_ours = chatenc.render(msgs, mode, E=E_ours)
        p_ck = E_ckpt.encode_messages(copy.deepcopy(msgs), thinking_mode=mode)
        ids = chatenc.tokenize(p_ours, tok, E=E_ours)
        ids_ck = E_ckpt.tokenize_prompt(p_ck, tok)
        dec = tok.backend_tokenizer.decode(ids, skip_special_tokens=False)
        c["text_equal"] = str(p_ours) == str(p_ck)
        c["ids_equal"] = ids == ids_ck
        c["n_tokens"] = len(ids)
        c["decode_equal"] = dec == str(p_ours)
        dsml_id = tok.backend_tokenizer.token_to_id(E_ours.dsml_token)
        c["dsml_tokens"] = ids.count(dsml_id)
        # parse every assistant turn of the DECODED text
        src = [m for m in msgs if m["role"] == "assistant"]
        segs = dec.split(E_ours.ASSISTANT_SP_TOKEN)[1:]
        c["turns"] = len(segs)
        got_all, strict_ok, tol_ok = [], True, True
        for seg, m in zip(segs, src):
            comp = seg[: seg.find(E_ours.eos_token) + len(E_ours.eos_token)]
            if comp.startswith(E_ours.thinking_start_token):
                comp, pm = comp[len(E_ours.thinking_start_token):], "thinking"
            else:
                comp, pm = comp[len(E_ours.thinking_end_token):], "chat"
            want = _norm_calls(m.get("tool_calls"))
            p = chatenc.parse(comp, pm, tolerant=False, E=E_ours)
            pt = chatenc.parse_tolerant(comp, pm, tools=[W, T])
            strict_ok &= _norm_calls(p["tool_calls"]) == want
            tol_ok &= _norm_calls(pt["tool_calls"]) == want and pt["content"] == p["content"]
            got_all.append(len(p["tool_calls"]))
        c["calls_per_turn"] = got_all
        c["strict_parse_equal"] = strict_ok
        c["tolerant_parse_equal"] = tol_ok
        c["n_turns_ok"] = len(segs) == len(src)
        c["ok"] = all(c[k] for k in ("text_equal", "ids_equal", "decode_equal", "strict_parse_equal",
                                     "tolerant_parse_equal", "n_turns_ok")) and max(got_all) >= 2
        res["cases"].append(c)
        res["ok"] &= c["ok"]
    # drifted 2-invoke completion: strict must fail, tolerant must return both calls in order
    try:
        chatenc.parse(DRIFTED, "chat", tolerant=False, E=E_ours)
        strict_rejects = False
    except (AssertionError, ValueError):
        strict_rejects = True
    t = chatenc.parse(DRIFTED, "chat", tools=[W, T], E=E_ours)
    want = [(None, "get_weather", json.dumps({"city": "Paris"})), ("clock", "get_time", json.dumps({"timezone": "Europe/Paris"}))]
    d = {"strict_rejects": strict_rejects, "tolerant_calls": _norm_calls(t["tool_calls"]), "ok": _norm_calls(t["tool_calls"]) == want}
    res["drifted"] = d
    res["ok"] &= d["ok"]
    # streaming accumulation of parallel calls (llama-server style fragments)
    deltas = [[{"index": 0, "id": "a", "type": "function", "function": {"name": "get_weather", "arguments": ""}}],
              [{"index": 0, "function": {"arguments": "{\"city\": "}}],
              [{"index": 1, "id": "b", "type": "function", "function": {"name": "get_time", "arguments": "{\"timezone\""}}],
              [{"index": 0, "function": {"arguments": "\"Tokyo\"}"}}, {"index": 1, "function": {"arguments": ": \"Asia/Tokyo\"}"}}]]
    acc = None
    for dl in deltas:
        acc = chatenc.merge_tool_call_deltas(acc, dl)
    whole = chatenc.merge_tool_call_deltas(None, [{"index": 0, "id": "a", "type": "function", "function": {"name": "x", "arguments": "{}"}},
                                                  {"index": 1, "id": "b", "type": "function", "function": {"name": "y", "arguments": "{}"}}])
    sm = {"fragments": [(c["function"]["name"], c["function"]["arguments"]) for c in acc],
          "ok": [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in acc]
          == [("get_weather", {"city": "Tokyo"}), ("get_time", {"timezone": "Asia/Tokyo"})]
          and [c["function"]["name"] for c in whole] == ["x", "y"] and all("index" not in c for c in whole)}
    res["stream_merge"] = sm
    res["ok"] &= sm["ok"]
    return res


# ------------------------------------------------------------------------------------------------ 1017 parity
def parity_1017(E17, E14, tok, smoke) -> dict:
    from ops.lib.tok import Tok
    old = Tok(CKPT_1017)
    g = golden(E17, CKPT_1017 / "encoding" / "tests", tok=old, use_ours=True)
    tok_same, text_same, bad = 0, 0, []
    for p in smoke:
        for mode in ("chat", "thinking"):
            m = server_messages(p)
            t17 = chatenc.render(copy.deepcopy(m), mode, E=E17)
            t14 = chatenc.render(copy.deepcopy(m), mode, E=E14)
            if chatenc.tokenize(t17, old, E=E17) == old.encode(t17):
                tok_same += 1
            if str(t17) == str(t14):
                text_same += 1
            else:
                bad.append(f"{p['id']}/{mode}")
    n = 2 * len(smoke)
    return {"golden_1017": g, "tokenize_equals_old_Tok_encode": f"{tok_same}/{n}", "text_1017_eq_1214": f"{text_same}/{n}",
            "text_diff": bad, "ok": g["ok"] and tok_same == n and text_same == n}


def smoke_tokens(E14, tok, smoke) -> dict:
    rows, differ = [], []
    for p in smoke:
        for mode in ("chat", "thinking"):
            pr = chatenc.render(server_messages(p), mode, E=E14)
            a = E14.tokenize_prompt(pr, tok)
            b = tok.backend_tokenizer.encode(str(pr), add_special_tokens=False).ids
            if a != b:
                differ.append({"id": p["id"], "mode": mode, "n_1214": len(a), "n_literal": len(b),
                               "control_ids_only_in_literal": sorted(set(b) - set(a))})
            rows.append(a == b)
    return {"n": len(rows), "identical": sum(rows), "differ": differ}


# ------------------------------------------------------------------------------------------------ compiled
def cpp_encoder(E14, smoke, tests: Path) -> dict:
    if not CPP_GATE.exists():
        return {"skipped": f"{CPP_GATE} missing"}
    fx = []
    for p in smoke:
        for mode in ("chat", "thinking"):
            m = server_messages(p)
            fx.append({"messages": m, "thinking_mode": mode, "context": None, "drop_thinking": True,
                       "reasoning_effort": None, "expected": str(chatenc.render(copy.deepcopy(m), mode, E=E14))})
    f = SCRATCH / "smoke_fixtures.json"
    f.write_text(json.dumps(fx, ensure_ascii=False))
    r = subprocess.run([str(CPP_GATE), str(tests), str(f)], capture_output=True, text=True, timeout=120,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return {"binary": str(CPP_GATE), "rc": r.returncode, "out": r.stdout.strip().splitlines()[-12:]}


def jinja(E14, smoke) -> dict:
    try:
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError:
        return {"skipped": "jinja2 missing"}

    def rx(msg):
        raise jinja2.exceptions.TemplateError(msg)

    out = {}
    for name, path in (("ckpt_1214", CKPT / "chat_template.jinja"), ("gguf_ours", GGUF_TEMPLATE)):
        if not path.exists():
            out[name] = {"skipped": f"{path} missing"}
            continue
        envj = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        envj.globals["raise_exception"] = rx
        envj.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, separators=None, sort_keys=False: \
            json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        try:
            tpl = envj.from_string(path.read_text())
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            continue
        same, bad = 0, []
        for p in smoke:
            for mode in ("chat", "thinking"):
                want = str(chatenc.render(server_messages(p), mode, E=E14))
                msgs = copy.deepcopy(p["messages"])
                for m in msgs:          # llama.cpp hands templates object arguments (the 1214 template requires them)
                    for tc in m.get("tool_calls") or []:
                        if isinstance(tc["function"].get("arguments"), str):
                            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
                try:
                    got = tpl.render(messages=msgs, tools=p.get("tools"), add_generation_prompt=True,
                                     thinking_mode=mode, thinking=mode == "thinking", enable_thinking=mode == "thinking",
                                     bos_token=E14.bos_token, eos_token=E14.eos_token)
                except Exception as e:  # noqa: BLE001
                    got = f"ERROR {type(e).__name__}: {e}"
                if got == want:
                    same += 1
                else:
                    i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
                    bad.append({"id": p["id"], "mode": mode, "at": i, "want": want[max(0, i - 40):i + 60],
                                "got": got[max(0, i - 40):i + 60]})
        out[name] = {"identical": f"{same}/{2 * len(smoke)}", "diff": bad[:6], "n_diff": len(bad)}
    return out


def main() -> int:
    shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True)
    shutil.copytree(CKPT / "encoding", SCRATCH / "encoding", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(CKPT / "tokenizer.json", SCRATCH / "tokenizer.json")
    tests = SCRATCH / "encoding" / "tests"
    E_ckpt = chatenc.load(SCRATCH / "encoding")          # the checkpoint's own file, from the scratch copy
    E_ours = chatenc.load()                              # what every ops/ caller gets: $V41_SRC/encoding
    E17 = chatenc.load(CKPT_1017 / "encoding")
    from ops.lib.tok import Tok
    tok = Tok(SCRATCH)
    smoke = json.loads(SMOKE.read_text())["prompts"]
    v = {"gate": "G-ENC", "ts": env.now(), "ckpt": str(CKPT), "V41_SRC": str(env.SRC),
         "ours_is_1214": chatenc.has_spans(E_ours) and Path(E_ours.__file__).read_bytes() == (CKPT / "encoding" / "encoding.py").read_bytes()}
    v["golden_ckpt"] = golden(E_ckpt, tests, tok=tok)
    v["golden_ours"] = golden(E_ours, tests, tok=tok, use_ours=True)
    v["parallel_rt"] = parallel_rt(E_ours, E_ckpt, tok)
    v["parity_1017"] = parity_1017(E17, E_ours, tok, smoke)
    v["smoke_tokens"] = smoke_tokens(E_ours, tok, smoke)
    v["cpp_encoder"] = cpp_encoder(E_ours, smoke, tests)
    v["jinja"] = jinja(E_ours, smoke)
    ok = v["ours_is_1214"] and all(v[k]["ok"] for k in ("golden_ckpt", "golden_ours", "parallel_rt", "parity_1017"))
    v["verdict"] = "PASS" if ok else "FAIL"
    v["counts"] = {"golden_ckpt": f'{v["golden_ckpt"]["pass"]}/{v["golden_ckpt"]["n"]}',
                   "golden_ours": f'{v["golden_ours"]["pass"]}/{v["golden_ours"]["n"]}',
                   "parallel_rt_cases": f'{sum(c["ok"] for c in v["parallel_rt"]["cases"])}/{len(v["parallel_rt"]["cases"])}',
                   "parallel_drifted": v["parallel_rt"]["drifted"]["ok"], "stream_merge": v["parallel_rt"]["stream_merge"]["ok"],
                   "golden_1017": f'{v["parity_1017"]["golden_1017"]["pass"]}/{v["parity_1017"]["golden_1017"]["n"]}',
                   "smoke_tokens_identical": f'{v["smoke_tokens"]["identical"]}/{v["smoke_tokens"]["n"]}'}
    env.atomic_json(OUT, v)
    print(json.dumps({"verdict": v["verdict"], **v["counts"]}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
