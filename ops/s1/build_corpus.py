#!/usr/bin/env python3
"""S1 data, step 2: build the S1 calibration corpora from the fetched slices (CPU only).

Outputs (each a corpus directory in the s03 format: tokens.npy uint32, types.npy int8, valid.npy uint8, rows.jsonl,
manifest.json; plus flags.npy uint8, the S1 per-token decision flags below):
  $V41_WORK/s1/corpus_dsml50k        ~50k tokens of DSML tool-call transcripts, every row heldout (never calibrates);
                                     documents come from a hash stratum that the main corpus never reads.
  $V41_WORK/s1/corpus_full_{a,b,c}   the ~1.5M-token teacher-pass corpus, cut into passes of equal mix (NVMe scratch
                                     of s03 is ~55 KB/token, so one pass of 1.5M would need ~83 GB).

Every chat document is rendered by the checkpoint's own encoding/encoding.py (encode_messages) and tokenized with its
tokenizer.json. Tool-calling documents are checked by a strict round trip: every assistant turn of the rendered
prompt is parsed back with encoding.parse_message_from_completion_text and must reproduce the source's tool calls
(name and JSON-normalised arguments, in order); a document that fails is dropped and counted. The decode of the token
ids must equal the prompt string exactly.

flags.npy (per token; the logit at position t predicts token t+1, so a scorer reads flags[t+1]):
  1 assistant-generated (from after <｜Assistant｜> up to and including its EOS)
  2 inside a <｜DSML｜ calls> ... </｜DSML｜ calls> block
  4 tool name value          8 parameter key          16 parameter value
  32 DSML structure (tags, quotes, closers)           64 EOS that ends an assistant turn
  128 knowledge answer span (assistant content of a knowledge QA document)

Run with `python -I` under the CPU memory scope:
  systemd-run --user --scope -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/s1/build_corpus.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
SRC = Path(os.environ.get("V41_SRC", Path.home() / "models" / "DeepSeek-V4.1-Flash-1017"))
S1 = WORK / "s1"
DL = S1 / "dl"

BUCKETS = ["toolcall", "multilingual", "longsession", "knowledge", "general"]
TARGET = {"toolcall": 600_000, "multilingual": 400_000, "longsession": 300_000, "knowledge": 150_000, "general": 50_000}
SLICE_TARGET = 50_000
ROW = 8192
LONG_MIN, LONG_MAX = 32_768, 131_072
HOLD_STRATUM = 10                      # sha1(source:doc_id) % 10 == 0 -> reserved for the DSML held-out slice
EFFORT = "max"                         # V4.1 reasoning effort used for thinking-mode documents (owner pins max)

# Source weights inside each bucket (smooth weighted round-robin over documents).
W = {
    "toolcall": {"nemo2_tool": .30, "nemo2_agent": .25, "nemo2_search": .15, "nemo1_tool": .18, "nemo1_agent": .12},
    "slice": {"nemo2_tool": .28, "nemo2_agent": .22, "nemo2_search": .15, "nemo1_tool": .15, "nemo1_agent": .10,
              "swe_rebench": .10},
    "multilingual": {"fw2_cmn_Hani": .30, "fw2_jpn_Jpan": .07, "fw2_kor_Hang": .05, "aya": .25},
    "longsession": {"swe_rebench": .75, "composed": .25},
    "knowledge": {"mintaka": .5, "fineweb_edu": .5},
    "general": {"fineweb": 1.0},
}
_OTHER_FW2 = ["rus_Cyrl", "ukr_Cyrl", "arb_Arab", "fas_Arab", "heb_Hebr", "hin_Deva", "ben_Beng", "tha_Thai", "vie_Latn",
              "ind_Latn", "tur_Latn", "deu_Latn", "fra_Latn", "spa_Latn", "por_Latn", "ita_Latn", "pol_Latn"]
for _l in _OTHER_FW2:
    W["multilingual"][f"fw2_{_l}"] = .33 / len(_OTHER_FW2)

# Licence and generator per source (manifest; fetch_manifest.json carries the pinned revisions and live licences).
LICENCE = {
    "nemo2_tool": ("nvidia/Nemotron-SFT-Agentic-v2:tool_calling", "CC-BY-4.0", "synthetic (DeepSeek-V3.2 / GPT-OSS-120B / GLM-4.6, per-row sdg_model)"),
    "nemo2_agent": ("nvidia/Nemotron-SFT-Agentic-v2:interactive_agent", "CC-BY-4.0", "synthetic (DeepSeek-V3.2)"),
    "nemo2_search": ("nvidia/Nemotron-SFT-Agentic-v2:search", "CC-BY-4.0", "synthetic web-search trajectories (NVIDIA pipeline)"),
    "nemo1_tool": ("nvidia/Nemotron-Agentic-v1:tool_calling", "CC-BY-4.0 (per-row licence field checked)", "synthetic (Qwen3-235B-A22B-2507)"),
    "nemo1_agent": ("nvidia/Nemotron-Agentic-v1:interactive_agent", "CC-BY-4.0 (per-row licence field checked)", "synthetic"),
    "swe_rebench": ("nebius/SWE-rebench-openhands-trajectories", "CC-BY-4.0", "real agent runs (Qwen3-Coder-480B in OpenHands on real GitHub issues)"),
    "composed": ("composition of nvidia/Nemotron-SFT-Agentic-v2:interactive_agent sessions", "CC-BY-4.0", "SYNTHETIC COMPOSITION: several public sessions joined into one long multi-task session (mid-conversation <｜System｜> switches)"),
    "composed_swe": ("composition of nebius/SWE-rebench-openhands-trajectories sessions", "CC-BY-4.0", "SYNTHETIC COMPOSITION: several real agent runs joined into one multi-issue session"),
    "aya": ("CohereLabs/aya_dataset", "Apache-2.0", "human-written"),
    "mintaka": ("amazon-science/mintaka@b6146ff data/mintaka_train.json", "CC-BY-4.0", "human-written QA (answer labels from Wikidata)"),
    "fineweb_edu": ("HuggingFaceFW/fineweb-edu sample-10BT", "ODC-By-1.0", "human (web)"),
    "fineweb": ("HuggingFaceFW/fineweb sample-10BT", "ODC-By-1.0", "human (web)"),
}
for _l in ["cmn_Hani", "jpn_Jpan", "kor_Hang"] + _OTHER_FW2:
    LICENCE[f"fw2_{_l}"] = (f"HuggingFaceFW/fineweb-2:{_l}", "ODC-By-1.0", "human (web)")

# Generators we refuse wherever a row names one (terms restrict training on outputs).
GEN_DENY = re.compile(r"gpt-?[345]|gpt-4o|\bo[134]\b|claude|gemini|anthropic|openai/(?!gpt-oss)", re.I)
ALLOWED_ROW_LICENCES = {"cc-by-4.0", "apache-2.0", "mit", "odc-by"}

TOOL_SOURCES = {"nemo2_tool", "nemo2_agent", "nemo2_search", "nemo1_tool", "nemo1_agent", "swe_rebench", "composed"}
F_ASSIST, F_BLOCK, F_NAME, F_KEY, F_VAL, F_STRUCT, F_EOS, F_ANSWER = 1, 2, 4, 8, 16, 32, 64, 128
NOT_STRUCT = np.uint8(0xFF ^ 32)


def h10(name: str, doc_id: str) -> int:
    return int(hashlib.sha1(f"{name}:{doc_id}".encode()).hexdigest()[:8], 16) % HOLD_STRATUM


# ----------------------------------------------------------------------------- rendering
class Renderer:
    def __init__(self):
        sys.path.insert(0, str(SRC / "encoding"))
        import encoding as E  # the checkpoint's own prompt-format reference
        from tokenizers import Tokenizer
        self.E = E
        self.tok = Tokenizer.from_file(str(SRC / "tokenizer.json"))
        self.dsml_id = self.tok.token_to_id(E.dsml_token)
        self.eos = E.eos_token
        self.stats = Counter()
        # 1214+ encoders (encoding.tokenize_prompt + _Prompt special spans): a rendered prompt is tokenized with control
        # ids ONLY inside the template's control spans; literal special spellings in user/system/tool text become
        # ordinary text (ops/lib/chatenc.py). 1017 has neither, and keeps the whole-string encode below unchanged.
        self.spans = hasattr(E, "tokenize_prompt") and hasattr(E, "_Prompt")

    def encode(self, text: str):
        if self.spans and isinstance(text, self.E._Prompt):
            return self._encode_spans(text)
        enc = self.tok.encode(text, add_special_tokens=False)
        return enc.ids, enc.offsets

    def _encode_spans(self, p):
        """E.tokenize_prompt with character offsets (for the decision flags); asserted equal to the reference ids."""
        from types import SimpleNamespace
        be = self.tok
        plain, special_ids = self.E._literal_tokenizer(be, be.get_vocab_size(with_added_tokens=False),
                                                       len(be.get_added_tokens_decoder()))
        ids, offs, cur = [], [], 0

        def seg(a, b):
            enc = plain.encode(str(p[a:b]), add_special_tokens=False)
            ids.extend(enc.ids)
            offs.extend((x + a, y + a) for x, y in enc.offsets)
        for a, b in p.special_spans:
            if a > cur:
                seg(cur, a)
            ids.append(special_ids[str(p[a:b])]); offs.append((a, b))
            cur = b
        if cur < len(p):
            seg(cur, len(p))
        ref = self.E.tokenize_prompt(p, SimpleNamespace(backend_tokenizer=be))
        assert ids == ref, "span tokenization differs from encoding.tokenize_prompt"
        return ids, offs

    def render(self, msgs, thinking: bool) -> str:
        return self.E.encode_messages(msgs, thinking_mode="thinking" if thinking else "chat",
                                      reasoning_effort=EFFORT if thinking else None)

    # --- strict DSML round trip ---------------------------------------------------------------------------------
    def roundtrip(self, prompt: str, msgs, thinking: bool) -> tuple[bool, int, str]:
        """Parse every assistant turn of the prompt back and compare tool calls with the source, in order."""
        E = self.E
        src_turns = [m for m in msgs if m["role"] == "assistant"]
        parts = prompt.split(E.ASSISTANT_SP_TOKEN)[1:]
        if len(parts) != len(src_turns):
            return False, 0, f"assistant turns {len(parts)} != {len(src_turns)}"
        n_calls = 0
        for seg, m in zip(parts, src_turns):
            k = seg.find(self.eos)
            if k < 0:
                return False, n_calls, "assistant turn without EOS"
            comp = seg[:k + len(self.eos)]
            if comp.startswith(E.thinking_start_token):
                comp, mode = comp[len(E.thinking_start_token):], "thinking"
            elif comp.startswith(E.thinking_end_token):
                comp, mode = comp[len(E.thinking_end_token):], "chat"
            else:
                return False, n_calls, "assistant turn without think token"
            try:
                parsed = E.parse_message_from_completion_text(comp, thinking_mode=mode)
            except Exception as e:  # noqa: BLE001
                return False, n_calls, f"parse: {str(e)[:120]}"
            want = [(c["function"]["name"], _norm_args(c["function"].get("arguments"))) for c in (m.get("tool_calls") or [])]
            got = [(c["function"]["name"], _norm_args(c["function"].get("arguments"))) for c in parsed["tool_calls"]]
            if want != got:
                return False, n_calls, f"calls differ: {str(want)[:120]} vs {str(got)[:120]}"
            n_calls += len(got)
        return True, n_calls, ""

    # --- decision flags ------------------------------------------------------------------------------------------
    def flags(self, prompt: str, offsets, knowledge: bool) -> np.ndarray:
        E = self.E
        cf = np.zeros(len(prompt) + 1, np.uint8)
        A, EOS = E.ASSISTANT_SP_TOKEN, self.eos
        d = re.escape(E.dsml_token)
        blk = re.compile(rf"\n\n<{d} calls>.*?</{d} calls>", flags=re.S)
        for m in re.finditer(re.escape(A), prompt):
            s = m.end()
            k = prompt.find(EOS, s)
            if k < 0:
                continue
            cf[s:k + len(EOS)] |= F_ASSIST
            cf[k:k + len(EOS)] |= F_EOS
            if knowledge:
                body = prompt[s:k]
                skip = len(E.thinking_end_token) if body.startswith(E.thinking_end_token) else 0
                cf[s + skip:k] |= F_ANSWER
            # DSML blocks only inside assistant turns (the tools section of the system prompt has an example block)
            for b in blk.finditer(prompt, s, k):
                b0 = b.start() + 2
                cf[b0:b.end()] |= F_BLOCK | F_STRUCT
                for mm in re.finditer(rf'<{d} invoke name="([^"]*)">', b.group(0)):
                    s1, e1 = b.start() + mm.start(1), b.start() + mm.end(1)
                    cf[s1:e1] = (cf[s1:e1] & NOT_STRUCT) | F_NAME
                for mm in re.finditer(rf'<{d} parameter name="([^"]*)" string="(?:true|false)">(.*?)</{d} parameter>',
                                      b.group(0), flags=re.S):
                    s1, e1 = b.start() + mm.start(1), b.start() + mm.end(1)
                    cf[s1:e1] = (cf[s1:e1] & NOT_STRUCT) | F_KEY
                    s1, e1 = b.start() + mm.start(2), b.start() + mm.end(2)
                    cf[s1:e1] = (cf[s1:e1] & NOT_STRUCT) | F_VAL
        out = np.zeros(len(offsets), np.uint8)
        for i, (s, e) in enumerate(offsets):
            if e > s:
                out[i] = np.bitwise_or.reduce(cf[s:e])
        return out

    def chat_doc(self, msgs, thinking: bool, cap: int, tool: bool, knowledge=False, min_len=0):
        """Render; if longer than cap, keep the longest prefix that ends on an assistant turn and fits."""
        ends = [i + 1 for i, m in enumerate(msgs) if m["role"] == "assistant"]
        if not ends:
            return None, "no assistant turn"
        best = None
        lo, hi = 0, len(ends) - 1
        cache = {}

        def build(k):
            if k not in cache:
                p = self.render(msgs[:ends[k]], thinking)
                ids, off = self.encode(p)
                cache[k] = (p, ids, off)
            return cache[k]
        p, ids, off = build(hi)
        if len(ids) <= cap:
            best = hi
        else:
            while lo <= hi:                      # largest k whose render fits
                mid = (lo + hi) // 2
                if len(build(mid)[1]) <= cap:
                    best, lo = mid, mid + 1
                else:
                    hi = mid - 1
        if best is None:
            return None, "first assistant turn exceeds cap"
        p, ids, off = build(best)
        if len(ids) < min_len:
            return None, "too short"
        if self.tok.decode(ids, skip_special_tokens=False) != p:
            return None, "decode(encode(prompt)) != prompt"
        used = msgs[:ends[best]]
        if self.spans:   # how often the 1017 whole-string encode of the same prompt text would give other ids
            self.stats["chat_docs_1214"] += 1
            self.stats["chat_docs_ids_differ_vs_1017_encode"] += int(
                self.tok.encode(str(p), add_special_tokens=False).ids != list(ids))
        n_calls = 0
        if tool:
            ok, n_calls, why = self.roundtrip(p, used, thinking)
            if not ok:
                return None, "roundtrip: " + why
            if n_calls == 0:
                return None, "no tool call in kept prefix"
        fl = self.flags(p, off, knowledge)
        return {"ids": ids, "flags": fl, "n_calls": n_calls, "truncated": best < len(ends) - 1,
                "n_dsml": int(sum(1 for t in ids if t == self.dsml_id))}, ""

    def text_doc(self, text: str):
        ids, _ = self.encode(self.E.bos_token + text)
        return {"ids": ids, "flags": np.zeros(len(ids), np.uint8), "n_calls": 0, "truncated": False, "n_dsml": 0}


def _norm_args(a):
    if isinstance(a, str):
        for _ in range(2):
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except Exception:  # noqa: BLE001
                    break
    if not isinstance(a, dict):
        a = {"arguments": a}
    return json.dumps(a, sort_keys=True, ensure_ascii=False)


# ----------------------------------------------------------------------------- source readers
def _clean_msgs(raw, tools=None):
    """OpenAI messages -> the fields encoding.py renders; tools go on the leading system message."""
    out = []
    for m in raw or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict) and x.get("type", "text") == "text")
        c = c if isinstance(c, str) else ""
        msg = {"role": role, "content": c}
        if role == "assistant":
            tcs = []
            for tc in m.get("tool_calls") or []:
                f = (tc or {}).get("function") or {}
                if not f.get("name"):
                    continue
                args = f.get("arguments")
                if args is None:
                    args = "{}"
                tcs.append({"id": tc.get("id") or "", "type": "function", "function": {"name": f["name"], "arguments": args}})
            if tcs:
                msg["tool_calls"] = tcs
            if m.get("reasoning_content"):
                msg["reasoning_content"] = m["reasoning_content"]
            if not c.strip() and not tcs and not msg.get("reasoning_content"):
                continue
        if role == "tool" and m.get("tool_call_id"):
            msg["tool_call_id"] = m["tool_call_id"]
        out.append(msg)
    if tools:
        tl = [t if "function" in t else {"type": "function", "function": t} for t in tools if isinstance(t, dict)]
        tl = [_strip_nulls(t) for t in tl]
        if out and out[0]["role"] == "system":
            out[0]["tools"] = tl
        else:
            out.insert(0, {"role": "system", "content": "", "tools": tl})
    return out


def _strip_nulls(x):
    if isinstance(x, dict):
        return {k: _strip_nulls(v) for k, v in x.items() if v is not None}
    if isinstance(x, list):
        return [_strip_nulls(v) for v in x]
    return x


def _jsonl(name):
    for f in sorted((DL / name).glob("w*.jsonl")):
        for line in open(f, encoding="utf-8"):
            try:
                yield json.loads(line)
            except Exception:  # noqa: BLE001
                continue


def read_nemo(name, rej: Counter):
    for r in _jsonl(name):
        md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
        gen = " ".join(str(x) for x in (md.get("sdg_model"), r.get("model")) if x)
        if gen and GEN_DENY.search(gen):
            rej[f"{name}: denied generator"] += 1
            continue
        lic = str(r.get("license") or "cc-by-4.0").lower()
        if lic not in ALLOWED_ROW_LICENCES:
            rej[f"{name}: row licence {lic}"] += 1
            continue
        tools = r.get("tools")
        if isinstance(tools, str):
            try:
                tools = json.loads(tools)
            except Exception:  # noqa: BLE001
                tools = None
        msgs = _clean_msgs(r.get("messages"), tools)
        if not tools or not any(m.get("tool_calls") for m in msgs):
            rej[f"{name}: no tool calls"] += 1
            continue
        did = str(r.get("uuid") or md.get("uuid") or hashlib.sha1(json.dumps(r.get("messages"))[:4096].encode()).hexdigest())
        thinking = any(m.get("reasoning_content") for m in msgs)
        yield {"src": name, "id": did, "kind": "chat", "msgs": msgs, "thinking": thinking, "tool": True,
               "gen": gen or LICENCE[name][2]}


def read_swe(rej: Counter):
    import pyarrow.parquet as pq
    tools = json.load(open(DL / "swe_rebench" / "tools.json"))
    for f in sorted((DL / "swe_rebench").glob("rg*.parquet")):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=16):
            for r in batch.to_pylist():
                msgs = _clean_msgs(r["trajectory"], tools)
                if not any(m.get("tool_calls") for m in msgs):
                    rej["swe_rebench: no tool calls"] += 1
                    continue
                yield {"src": "swe_rebench", "id": r["trajectory_id"], "kind": "chat", "msgs": msgs, "thinking": False,
                       "tool": True, "gen": "Qwen3-Coder-480B-A35B-Instruct", "repo": r.get("repo"),
                       "resolved": r.get("resolved")}


def read_parquet_text(name, col="text", min_chars=300, filt=None):
    import pyarrow.parquet as pq
    for f in sorted((DL / name).glob("rg*.parquet")):
        t = pq.read_table(f)
        for r in t.to_pylist():
            if filt and not filt(r):
                continue
            x = r.get(col) or ""
            if len(x) >= min_chars:
                yield {"src": name, "id": str(r.get("id") or hashlib.sha1(x[:2000].encode()).hexdigest()), "kind": "text",
                       "text": x, "tool": False}


def read_aya(rej: Counter):
    import pyarrow.parquet as pq
    t = pq.read_table(next((DL / "aya").rglob("train-*.parquet")))
    rows = [r for r in t.to_pylist() if r["language"] != "English" and r["inputs"] and r["targets"]]
    rng = random.Random(11)
    rng.shuffle(rows)
    # Chinese first: put the zh rows at a 3x rate in the visiting order.
    zh = [r for r in rows if "Chinese" in r["language"]]
    other = [r for r in rows if "Chinese" not in r["language"]]
    i = j = 0
    while i < len(zh) or j < len(other):
        for _ in range(3):
            if i < len(zh):
                r = zh[i]; i += 1
                yield _aya_doc(r)
        if j < len(other):
            r = other[j]; j += 1
            yield _aya_doc(r)


def _aya_doc(r):
    msgs = [{"role": "user", "content": r["inputs"]}, {"role": "assistant", "content": r["targets"]}]
    return {"src": "aya", "id": hashlib.sha1((r["inputs"] + r["targets"]).encode()).hexdigest(), "kind": "chat",
            "msgs": msgs, "thinking": False, "tool": False, "lang": r["language"]}


def read_mintaka():
    data = json.load(open(DL / "mintaka" / "mintaka_train.json"))
    rng = random.Random(7)
    rng.shuffle(data)
    langs = ["ar", "de", "ja", "hi", "pt", "es", "it", "fr"]
    for k in range(0, len(data) - 8, 8):
        group = data[k:k + 8]
        lang = "en" if rng.random() < 0.5 else rng.choice(langs)
        msgs = []
        for q in group:
            qt = q["question"] if lang == "en" else (q.get("translations") or {}).get(lang) or q["question"]
            msgs += [{"role": "user", "content": qt}, {"role": "assistant", "content": _mintaka_answer(q, lang)}]
        yield {"src": "mintaka", "id": ":".join(q["id"] for q in group), "kind": "chat", "msgs": msgs,
               "thinking": False, "tool": False, "knowledge": True, "lang": lang}


def _mintaka_answer(q, lang):
    a = q.get("answer") or {}
    items = a.get("answer")
    if a.get("answerType") == "entity" and items:
        names = []
        for it in items:
            lab = it.get("label") or {}
            names.append(lab.get(lang) or lab.get("en") or str(it.get("name")))
        return ", ".join(names)
    if a.get("answerType") == "boolean" and items:
        return {"en": "Yes.", "de": "Ja.", "fr": "Oui.", "es": "Sí.", "it": "Sì.", "pt": "Sim.", "ja": "はい。",
                "ar": "نعم.", "hi": "हाँ।"}[lang] if items[0] else {"en": "No.", "de": "Nein.", "fr": "Non.", "es": "No.",
                                                                     "it": "No.", "pt": "Não.", "ja": "いいえ。",
                                                                     "ar": "لا.", "hi": "नहीं।"}[lang]
    if items:
        return ", ".join(str(x) for x in items)
    return str(a.get("mention") or "")


def weighted_merge(gens: dict, weights: dict):
    """Smooth weighted round-robin over document generators; a dry source drops out."""
    live = {k: iter(v) for k, v in gens.items()}
    credit = defaultdict(float)
    while live:
        tot = sum(weights[k] for k in live)
        for k in live:
            credit[k] += weights[k] / tot
        k = max(live, key=lambda x: credit[x])
        credit[k] -= 1
        try:
            yield next(live[k])
        except StopIteration:
            del live[k]


# ----------------------------------------------------------------------------- packing
class Packer:
    def __init__(self, bucket, R: Renderer, cap=ROW, lookahead=8):
        self.bucket, self.R, self.cap, self.look = bucket, R, cap, lookahead
        self.rows, self.cur, self.buf = [], None, []
        self.reject = Counter()

    def _new(self):
        self.cur = {"ids": [], "flags": [], "docs": []}
        self.rows.append(self.cur)

    def tokens(self):
        return sum(len(r["ids"]) for r in self.rows)

    def add(self, doc, rd):
        if self.cur is None:
            self._new()
        room = self.cap - len(self.cur["ids"])
        ids, fl = rd["ids"], rd["flags"]
        if len(ids) > room:
            if doc["kind"] == "text" and room >= 256:
                ids, fl = ids[:room], fl[:room]
            else:
                self._new()
                if len(ids) > self.cap:
                    if doc["kind"] != "text":
                        self.reject["doc longer than row"] += 1
                        return
                    ids, fl = ids[:self.cap], fl[:self.cap]
        self.cur["ids"] += ids
        self.cur["flags"].append(np.asarray(fl, np.uint8))
        self.cur["docs"].append({"source": doc["src"], "id": doc["id"], "tokens": len(ids), "tool": doc["tool"],
                                 "n_calls": rd["n_calls"], "n_dsml": rd["n_dsml"], "truncated": rd["truncated"],
                                 "synthetic": doc["src"] == "composed" or doc["src"].startswith("nemo"),
                                 **({"lang": doc["lang"]} if doc.get("lang") else {})})
        if len(self.cur["ids"]) >= self.cap - 64:
            self.cur = None


def render_doc(R: Renderer, doc, cap, min_len=0):
    if doc["kind"] == "text":
        return R.text_doc(doc["text"]), ""
    return R.chat_doc(doc["msgs"], doc["thinking"], cap, doc["tool"], doc.get("knowledge", False), min_len)


def fill_bucket(bucket, R, docs, target, cap, rej: Counter, used: set, doc_cap=None):
    P = Packer(bucket, R, cap)
    for doc in docs:
        if P.tokens() >= target:
            break
        key = (doc["src"], doc["id"])
        if key in used:
            continue
        dc = doc_cap.get(doc["src"], cap) if isinstance(doc_cap, dict) else (doc_cap or cap)
        rd, why = render_doc(R, doc, dc)
        if rd is None:
            rej[f"{doc['src']}: {why.split(':')[0]}"] += 1
            continue
        used.add(key)
        R.stats[f"{bucket}/{doc['src']}/docs"] += 1
        P.add(doc, rd)
    rej.update({f"{bucket}: {k}": v for k, v in P.reject.items()})
    return [r for r in P.rows if r["ids"]]


def fill_bucket_tok(bucket, R, gens: dict, weights: dict, target, cap, rej: Counter, used: set):
    """Token-weighted: always draw from the source furthest below its token share (full corpus only; the slice keeps
    the document-weighted fill_bucket so it stays byte-reproducible)."""
    P = Packer(bucket, R, cap)
    live = {k: iter(v) for k, v in gens.items()}
    got = Counter()
    while live and P.tokens() < target:
        k = min(live, key=lambda s: got[s] / weights[s])
        try:
            doc = next(live[k])
        except StopIteration:
            del live[k]
            continue
        key = (doc["src"], doc["id"])
        if key in used:
            continue
        rd, why = render_doc(R, doc, cap)
        if rd is None:
            rej[f"{doc['src']}: {why.split(':')[0]}"] += 1
            continue
        used.add(key)
        R.stats[f"{bucket}/{doc['src']}/docs"] += 1
        before = P.tokens()
        P.add(doc, rd)
        got[k] += P.tokens() - before
    rej.update({f"{bucket}: {k}": v for k, v in P.reject.items()})
    return [r for r in P.rows if r["ids"]]


def _compose(parts_msgs: list[list[dict]], switch_note: str):
    """Join sessions into one: union of tools on the first system turn; each later session's own system text becomes a
    mid-conversation <｜System｜> turn (V4.1 supports these)."""
    tools, names, msgs = [], set(), []
    for k, m in enumerate(parts_msgs):
        sys_msg = m[0] if m and m[0]["role"] == "system" else {"role": "system", "content": ""}
        for t in sys_msg.get("tools", []):
            if t["function"]["name"] not in names:
                names.add(t["function"]["name"]); tools.append(t)
        body = m[1:] if m and m[0]["role"] == "system" else m
        if k == 0:
            msgs.append({"role": "system", "content": sys_msg.get("content", "")})
        elif sys_msg.get("content") and sys_msg["content"] != parts_msgs[0][0].get("content"):
            msgs.append({"role": "system", "content": switch_note + sys_msg["content"]})
        msgs += body
    msgs[0]["tools"] = tools
    return msgs


def _est_tokens(msgs):
    return sum(len(x.get("content", "")) + len(x.get("reasoning_content", "")) + len(json.dumps(x.get("tool_calls", "")))
               for x in msgs) // 3 + 1500


def long_rows(R, swe_docs, agent_docs, target, rej, used, rng):
    """Long sessions (32k-128k): real SWE-rebench trajectories, prefix-fit at an assistant turn; one multi-issue SWE
    session of >= 96k (several real trajectories in one session, SYNTHETIC COMPOSITION); composed customer-service
    sessions (several interactive-agent sessions joined, SYNTHETIC COMPOSITION)."""
    rows, tok = [], 0
    swe_iter = iter(swe_docs)
    # 1. one multi-issue SWE session >= 96k tokens
    for attempt in range(4):
        parts, est = [], 0
        for d in swe_iter:
            if (d["src"], d["id"]) in used:
                continue
            parts.append(d); est += _est_tokens(d["msgs"])
            if est >= 125_000:
                break
        if not parts:
            break
        msgs = _compose([p["msgs"] for p in parts], "")
        rd, why = R.chat_doc(msgs, False, LONG_MAX, True, min_len=96_000)
        if rd is None:
            rej[f"composed_swe: {why.split(':')[0]}"] += 1
            continue
        for p in parts:
            used.add((p["src"], p["id"]))
        rows.append(_one_row({"src": "composed_swe", "id": "+".join(p["id"] for p in parts)}, rd))
        tok += len(rd["ids"])
        break
    # 2. composed customer-service sessions
    want = int(target * W["longsession"]["composed"])
    comp, agent_iter = 0, iter(agent_docs)
    while comp < want:
        goal = rng.choice([48_000, 64_000, 80_000])
        parts, est = [], 0
        for d in agent_iter:
            if (d["src"], d["id"]) in used or not d["thinking"]:
                continue
            parts.append(d); used.add((d["src"], d["id"])); est += _est_tokens(d["msgs"])
            if est >= goal:
                break
        if not parts:
            break
        msgs = _compose([p["msgs"] for p in parts], "New task. ")
        rd, why = R.chat_doc(msgs, True, LONG_MAX, True, min_len=LONG_MIN)
        if rd is None:
            rej[f"composed: {why.split(':')[0]}"] += 1
            continue
        rows.append(_one_row({"src": "composed", "id": "+".join(p["id"] for p in parts)}, rd))
        comp += len(rd["ids"]); tok += len(rd["ids"])
    # 3. single real trajectories
    for d in swe_iter:
        if tok >= target:
            break
        if (d["src"], d["id"]) in used:
            continue
        rd, why = R.chat_doc(d["msgs"], d["thinking"], LONG_MAX, True, min_len=LONG_MIN)
        if rd is None:
            rej[f"swe_rebench(long): {why.split(':')[0]}"] += 1
            continue
        used.add((d["src"], d["id"]))
        rows.append(_one_row(d, rd))
        tok += len(rd["ids"])
    return rows


def _one_row(doc, rd):
    return {"ids": list(rd["ids"]), "flags": [np.asarray(rd["flags"], np.uint8)],
            "docs": [{"source": doc["src"], "id": doc["id"][:200], "tokens": len(rd["ids"]), "tool": True,
                      "n_calls": rd["n_calls"], "n_dsml": rd["n_dsml"], "truncated": rd["truncated"],
                      "synthetic": doc["src"] != "swe_rebench"}]}


# ----------------------------------------------------------------------------- output
def interleave(by_bucket: dict) -> list[tuple[str, dict]]:
    """Smooth interleave by tokens so every prefix of the corpus keeps the bucket mix (never domain-blocked)."""
    queues = {b: list(rs) for b, rs in by_bucket.items() if rs}
    tot = {b: sum(len(r["ids"]) for r in rs) for b, rs in queues.items()}
    done = defaultdict(int)
    out = []
    while queues:
        b = min(queues, key=lambda x: (done[x] + len(queues[x][0]["ids"]) / 2) / tot[x])
        r = queues[b].pop(0)
        done[b] += len(r["ids"])
        out.append((b, r))
        if not queues[b]:
            del queues[b]
    return out


def write_corpus(d: Path, rows: list[tuple[str, dict]], heldout_all: bool, extra: dict):
    # never rewrite a corpus in place: s03 memory-maps tokens.npy, and open_memmap(w+) truncates the same inode
    if (d / "manifest.json").exists():
        raise SystemExit(f"{d} exists; refusing to overwrite (move it aside first)")
    d.mkdir(parents=True, exist_ok=True)
    T = sum(len(r["ids"]) for _, r in rows)
    tokens = np.lib.format.open_memmap(d / "tokens.npy", mode="w+", dtype=np.uint32, shape=(T,))
    flags = np.lib.format.open_memmap(d / "flags.npy", mode="w+", dtype=np.uint8, shape=(T,))
    np.save(d / "types.npy", np.full(T, -1, np.int8))
    np.save(d / "valid.npy", np.ones(T, np.uint8))
    off = 0
    per_bucket = defaultdict(lambda: Counter())
    with open(d / "rows.jsonl", "w") as fh:
        for i, (b, r) in enumerate(rows):
            n = len(r["ids"])
            tokens[off:off + n] = np.asarray(r["ids"], np.uint32)
            fl = np.concatenate(r["flags"]) if r["flags"] else np.zeros(n, np.uint8)
            assert fl.size == n, (fl.size, n)
            flags[off:off + n] = fl
            held = heldout_all or r.get("heldout", False)
            rec = {"row": i, "bucket": b, "bucket_id": BUCKETS.index(b), "offset": off, "length": n, "heldout": held,
                   "n_valid": n, "images": [], "docs": r["docs"]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            c = per_bucket[b]
            c["rows"] += 1; c["tokens"] += n; c["heldout_rows"] += int(held); c["heldout_tokens"] += n * int(held)
            c["tool_doc_tokens"] += sum(x["tokens"] for x in r["docs"] if x["tool"])
            c["dsml_block_tokens"] += int(((fl & F_BLOCK) > 0).sum())
            c["dsml_special_tokens"] += sum(x["n_dsml"] for x in r["docs"])
            c["tool_calls"] += sum(x["n_calls"] for x in r["docs"])
            c["decision_tokens"] += int(((fl & (F_NAME | F_KEY | F_VAL | F_EOS)) > 0).sum())
            c["answer_span_tokens"] += int(((fl & F_ANSWER) > 0).sum())
            c["assistant_tokens"] += int(((fl & F_ASSIST) > 0).sum())
            c["docs"] += len(r["docs"])
            for x in r["docs"]:
                c[f"src:{x['source']}"] += x["tokens"]
            off += n
    tokens.flush(); flags.flush()
    tot = Counter()
    for c in per_bucket.values():
        tot.update(c)
    man = {"buckets": BUCKETS, "rows": len(rows), "tokens_total": T, "tokens_valid": T,
           "max_row_len": max(len(r["ids"]) for _, r in rows), "per_bucket": {b: dict(c) for b, c in per_bucket.items()},
           "totals": dict(tot), "dsml_share_tool_docs": tot["tool_doc_tokens"] / T,
           "dsml_share_block_tokens": tot["dsml_block_tokens"] / T,
           "tokens_sha256": hashlib.sha256(np.load(d / "tokens.npy").tobytes()).hexdigest(),
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **extra}
    (d / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    return man


def verify_official_tests(R: Renderer) -> dict:
    """The checkpoint's own encoding test cases: input json -> expected prompt text."""
    tdir = SRC / "encoding" / "tests"
    res = {}
    for inp in sorted(tdir.glob("test_input_*.json")):     # exactly test_encoding.test_examples_encoding_golden_outputs
        k = inp.stem.split("_")[-1]
        case = R.E.load_cases(str(inp))[0]
        prompt, _ = R.E.encode_case(case, thinking_mode="chat")
        res[inp.name] = prompt == (tdir / f"test_output_{k}.txt").read_text()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--only-slice", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply bucket targets (dry runs)")
    a = ap.parse_args()
    t0 = time.time()
    R = Renderer()
    rej, used = Counter(), set()
    rng = random.Random(1017)
    official = verify_official_tests(R)
    print("[s1] official encoding tests:", official, flush=True)
    fetch = json.load(open(DL / "fetch_manifest.json"))
    licences = {k: {"source": v[0], "licence": v[1], "generator": v[2],
                    "revision": (fetch.get(k) or {}).get("revision") or (fetch.get(k) or {}).get("url"),
                    "licence_live": (fetch.get(k) or {}).get("licence_live")} for k, v in LICENCE.items()}
    extra_common = {"licences": licences, "official_encoding_tests": official, "effort_thinking_docs": EFFORT,
                    "encoding_sha256": hashlib.sha256((SRC / "encoding" / "encoding.py").read_bytes()).hexdigest(),
                    "tokenizer_sha256": hashlib.sha256((SRC / "tokenizer.json").read_bytes()).hexdigest(),
                    "flags": {"1": "assistant", "2": "dsml block", "4": "tool name", "8": "param key", "16": "param value",
                              "32": "dsml structure", "64": "assistant EOS", "128": "knowledge answer span"}}

    def tool_gen(name, stratum: bool):
        it = read_swe(rej) if name == "swe_rebench" else read_nemo(name, rej)
        for d in it:
            if (h10(name, d["id"]) == 0) == stratum:
                yield d

    # --- 1. the held-out DSML slice (hash stratum 0 only) ---------------------------------------------------------
    slice_gens = {k: tool_gen(k, True) for k in W["slice"]}
    srows = fill_bucket("toolcall", R, weighted_merge(slice_gens, W["slice"]), SLICE_TARGET, ROW, rej, used,
                        doc_cap={**{k: 4096 for k in W["slice"]}, "swe_rebench": ROW})   # short docs: more sessions
    sd = S1 / "corpus_dsml50k"
    if (sd / "manifest.json").exists():
        # the slice exists (and may be in use by s03): only reserve its documents and check it is reproduced exactly
        old = np.load(sd / "tokens.npy")
        new = np.concatenate([np.asarray(r["ids"], np.uint32) for r in srows])
        assert np.array_equal(old, new), "the existing DSML slice is not reproduced by this build; stop"
        man = json.load(open(sd / "manifest.json"))
        print(f"[s1] dsml50k exists and is reproduced exactly ({man['tokens_total']} tokens); its documents are reserved",
              flush=True)
    else:
        man = write_corpus(sd, [("toolcall", r) for r in srows], True,
                           {**extra_common, "role": "S1 held-out DSML slice (all rows heldout; hash stratum 0)",
                            "rejections": dict(rej)})
        print(f"[s1] dsml50k: {man['rows']} rows, {man['tokens_total']} tokens, dsml block share "
              f"{man['dsml_share_block_tokens']:.3f}", flush=True)
    if a.only_slice:
        return

    # --- 2. the full corpus (stratum != 0 for tool sources) --------------------------------------------------------
    tgt = {b: int(v * a.scale) for b, v in TARGET.items()}
    by = {}
    tool_gens = {k: tool_gen(k, False) for k in W["toolcall"]}
    agent_for_long = tool_gen("nemo2_agent", False)
    by["toolcall"] = fill_bucket_tok("toolcall", R, tool_gens, W["toolcall"], tgt["toolcall"], ROW, rej, used)
    by["longsession"] = long_rows(R, tool_gen("swe_rebench", False), agent_for_long, tgt["longsession"], rej, used, rng)
    ml = {k: read_parquet_text(k, min_chars=200) for k in W["multilingual"] if k.startswith("fw2_")}
    ml["aya"] = read_aya(rej)
    by["multilingual"] = fill_bucket_tok("multilingual", R, ml, W["multilingual"], tgt["multilingual"], ROW, rej, used)
    kn = {"mintaka": read_mintaka(),
          "fineweb_edu": read_parquet_text("fineweb_edu", filt=lambda r: (r.get("int_score") or 0) >= 3)}
    by["knowledge"] = fill_bucket_tok("knowledge", R, kn, W["knowledge"], tgt["knowledge"], ROW, rej, used)
    by["general"] = fill_bucket_tok("general", R, {"fineweb": read_parquet_text("fineweb")}, W["general"],
                                    tgt["general"], ROW, rej, used)
    # held-out rows inside the full corpus: every 10th row per bucket (the shortest long row), for S6 accept tests
    for b, rs in by.items():
        if b == "longsession":
            if len(rs) > 2:
                min(rs, key=lambda r: len(r["ids"]))["heldout"] = True
        else:
            for i, r in enumerate(rs):
                r["heldout"] = (i % 10 == 9)
    order = interleave(by)
    # passes: greedy token balance in interleaved order, long rows first so each pass gets its share
    P = a.passes
    passes = [[] for _ in range(P)]
    load = [0] * P
    for b, r in sorted(order, key=lambda x: -len(x[1]["ids"]) if x[0] == "longsession" else 0):
        k = min(range(P), key=lambda i: load[i])
        passes[k].append((b, r)); load[k] += len(r["ids"])
    pos = {id(r): i for i, (_, r) in enumerate(order)}
    mans = {}
    for k in range(P):
        rows = sorted(passes[k], key=lambda x: pos[id(x[1])])
        tag = "abcdefgh"[k]
        mans[tag] = write_corpus(S1 / f"corpus_full_{tag}", rows, False,
                                 {**extra_common, "role": f"S1 full teacher pass, part {tag} of {P}",
                                  "rejections": dict(rej), "targets": tgt})
        m = mans[tag]
        print(f"[s1] full_{tag}: {m['rows']} rows, {m['tokens_total']} tokens, max row {m['max_row_len']}, "
              f"tool-doc share {m['dsml_share_tool_docs']:.3f}, dsml-block share {m['dsml_share_block_tokens']:.3f}",
              flush=True)
    summary = {"slice": {k: man[k] for k in ("rows", "tokens_total", "per_bucket", "dsml_share_block_tokens")},
               "full": {t: {k: m[k] for k in ("rows", "tokens_total", "max_row_len", "per_bucket",
                                              "dsml_share_tool_docs", "dsml_share_block_tokens")} for t, m in mans.items()},
               "rejections": dict(rej), "render_stats": dict(R.stats), "official_encoding_tests": official,
               "licences": licences, "seconds": round(time.time() - t0)}
    (S1 / "corpus_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"[s1] done in {time.time() - t0:.0f}s; rejections {dict(rej)}", flush=True)


if __name__ == "__main__":
    main()
