#!/usr/bin/env python3
"""1214 SHIP: build the ONE calibration corpus $V41_WORK/s1/corpus_x1214 (14 buckets, one S1-format teacher pass).

Families (manifest `families`; rows.jsonl `family`; ops/r1214/split_bank.py splits the merged bank on them):
  s1   s1_toolcall / s1_multilingual / s1_longsession / s1_knowledge / s1_general: the S1 recipe (ops/s1/build_corpus.py)
       re-rendered with the 1214 checkpoint's own encoding.py + tokenizer, scaled to ~1/1.6 of 1017's 1.53M, plus
         * a PARALLEL slice inside s1_toolcall: multi-step nemo tool traces whose consecutive tool calls are independent
           (no later argument value first appears in an earlier call's tool result; no user turn in between) folded
           into ONE assistant turn with several invokes in one DSML calls block, followed by all the results;
         * the held-out DSML slice (hash stratum 0, ~50k, every row heldout, >= 3 parallel docs; rows `slice`: true).
  old  general / multilingual / agentic / code / vision / math / science / finance / longctx: whole rows of the 1017
       s02 corpus $W/corpus (read-only), ~55k tokens per bucket. Its pools keep token ids only (no messages), so a row
       is kept only if every chat piece in it passes the control-token grammar check (no control id outside a
       template position: those are the only places 1214's span-aware tokenizer gives other ids than 1017's whole-
       string encode); complete simple chat docs are also re-rendered by the 1214 encoder and compared id for id.
       Raw-text and image docs are copied as-is (no template; identical under both).

Held out: every 10th row per bucket (s1_longsession: the shortest row), plus every slice row. Deterministic: run twice
and compare (--check-rebuild does it and refuses to leave a corpus that is not byte-identical).

  V41_SRC=~/models/DeepSeek-V4.1-Flash-1214 V41_WORK=~/models/v41-work/1214 CUDA_VISIBLE_DEVICES= \
      .venv/bin/python -I ops/r1214/corpus_x1214.py [--out DIR] [--scale 0.62] [--check-rebuild]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ["V41_WORK"])
SRC = Path(os.environ["V41_SRC"])
OLD_CORPUS = Path(os.environ.get("X1214_OLD_CORPUS", WORK.parent / "corpus"))   # $W/corpus (1017 s02), read-only
assert WORK.name == "1214" and "1214" in SRC.name, (WORK, SRC)

_spec = importlib.util.spec_from_file_location("build_corpus", REPO / "ops" / "s1" / "build_corpus.py")
bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bc)
assert bc.WORK == WORK and bc.SRC == SRC

OLD_BUCKETS = ["general", "multilingual", "agentic", "code", "vision", "math", "science", "finance", "longctx"]
S1_BUCKETS = ["s1_" + b for b in bc.BUCKETS]
BUCKETS = OLD_BUCKETS + S1_BUCKETS
TOKEN_CAP = 1_533_566                    # the 1017 S1 pass size: the 1214 budget for ONE teacher pass
OLD_PER_BUCKET = 55_000
PAR_SHARE = 0.07                         # parallel slice: ~7% of s1_toolcall tokens
PAR_SLICE_MIN = 3
LONG_EXTRA_RESERVE = 1_490_000           # tokens of everything else at scale 0.60 (1,479,441) + margin: the extra
                                         # real SWE row gets at most TOKEN_CAP - this
NEMO = ["nemo2_tool", "nemo2_agent", "nemo2_search", "nemo1_tool", "nemo1_agent"]
W_PAR = {k: bc.W["toolcall"][k] for k in NEMO}


# ----------------------------------------------------------------------------- parallel restructuring
def _leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from _leaves(v)
    elif x is not None:
        yield x if isinstance(x, str) else json.dumps(x)


def _args(c):
    a = c["function"].get("arguments")
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except Exception:  # noqa: BLE001
            pass
    return a


def _msg_text(m):
    parts = [m.get("content") or "", m.get("reasoning_content") or ""]
    parts += [json.dumps(c["function"], ensure_ascii=False) for c in m.get("tool_calls") or []]
    if m.get("tools"):
        parts.append(json.dumps(m["tools"], ensure_ascii=False))
    return "\n".join(parts)


def parallelize(msgs):
    """First run of >= 2 consecutive independent tool-call turns -> one turn with every call, then every result, then
    the next assistant turn. Returns (new_msgs, calls_in_merged_turn, turns_merged) or None."""
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if m["role"] != "assistant" or not m.get("tool_calls"):
            i += 1
            continue
        turns, j = [], i
        while j < len(msgs) and msgs[j]["role"] == "assistant" and msgs[j].get("tool_calls"):
            n = len(msgs[j]["tool_calls"])
            res = msgs[j + 1:j + 1 + n]
            if len(res) != n or any(r["role"] != "tool" for r in res):
                break
            turns.append((j, msgs[j]["tool_calls"], res))
            j += 1 + n
        if len(turns) >= 2:
            ctx = "\n".join(_msg_text(x) for x in msgs[:i])
            group = [turns[0]]
            seen_calls = {(c["function"]["name"], bc._norm_args(c["function"].get("arguments"))) for c in turns[0][1]}
            for t in turns[1:]:
                gctx = ctx + "\n" + "\n".join(json.dumps(c["function"], ensure_ascii=False) for g in group for c in g[1])
                results = "\n".join(str(r.get("content") or "") for g in group for r in g[2])
                dep = False
                for c in t[1]:
                    key = (c["function"]["name"], bc._norm_args(c["function"].get("arguments")))
                    if key in seen_calls:
                        dep = True                      # a repeated call is a retry, not a parallel call
                    for v in _leaves(_args(c)):
                        v = v.strip()
                        if v and v in results and v not in gctx:
                            dep = True                  # the value first appears in an earlier result
                if dep:
                    break
                group.append(t)
                seen_calls |= {(c["function"]["name"], bc._norm_args(c["function"].get("arguments"))) for c in t[1]}
            if len(group) >= 2:
                first = copy.deepcopy(msgs[group[0][0]])
                calls, results = [], []
                for k, (_, cs, rs) in enumerate(group):
                    for q, (c, r) in enumerate(zip(cs, rs)):
                        cid = f"call_p{k}_{q}"
                        c = copy.deepcopy(c); c["id"] = cid
                        r = copy.deepcopy(r); r["tool_call_id"] = cid
                        calls.append(c); results.append(r)
                first["tool_calls"] = calls
                end = group[-1][0] + 1 + len(group[-1][1])
                nxt = next((k for k in range(end, len(msgs)) if msgs[k]["role"] == "assistant"), None)
                if nxt is None:
                    return None
                return msgs[:i] + [first] + results + msgs[end:nxt + 1], len(calls), len(group)
        i = max(j, i + 1)
    return None


def parallel_rows(R, gens, target, rej, used, min_docs=0):
    P = bc.Packer("s1_toolcall", R, bc.ROW)
    st = Counter()
    for doc in bc.weighted_merge(gens, W_PAR):
        if P.tokens() >= target and st["docs"] >= min_docs:
            break
        key = (doc["src"], doc["id"])
        if key in used:
            continue
        pz = parallelize(doc["msgs"])
        if pz is None:
            st["no_independent_run"] += 1
            continue
        msgs, n_par, n_turns = pz
        rd, why = R.chat_doc(msgs, doc["thinking"], bc.ROW, True)
        if rd is None or rd["truncated"]:
            rej[f"parallel/{doc['src']}: {(why or 'truncated').split(':')[0]}"] += 1
            st["rejected"] += 1
            continue
        used.add(key)
        P.add({**doc, "src": doc["src"]}, rd)
        d = P.rows[-1]["docs"][-1]
        d.update(parallel=True, parallel_calls=n_par, parallel_turns_merged=n_turns)
        st["docs"] += 1; st["calls_in_parallel_turns"] += n_par; st["turns_merged"] += n_turns
        st["tool_calls_total"] += rd["n_calls"]; st["tokens"] += len(rd["ids"])
        st[f"src:{doc['src']}"] += 1
        st["max_calls_in_one_turn"] = max(st["max_calls_in_one_turn"], n_par)
    return [r for r in P.rows if r["ids"]], dict(st)


def spread(base, extra):
    """Insert `extra` rows evenly among `base` (deterministic)."""
    out, k = list(base), 0
    for e, r in enumerate(extra):
        pos = round((e + 0.5) * len(base) / max(1, len(extra))) + k
        out.insert(min(pos, len(out)), r); k += 1
    return out


# ----------------------------------------------------------------------------- old corpus rows
class OldCheck:
    """Control-token grammar over 1017-rendered chat pieces (template positions only) + 1214 re-render of simple docs."""

    def __init__(self, R):
        self.R, E, tok = R, R.E, R.tok
        tid = tok.token_to_id
        self.bos, self.eos = tid(E.bos_token), tid(E.eos_token)
        self.user, self.asst, self.sys = tid(E.USER_SP_TOKEN), tid(E.ASSISTANT_SP_TOKEN), tid(E.SYSTEM_SP_TOKEN)
        self.think, self.unthink, self.dsml = tid(E.thinking_start_token), tid(E.thinking_end_token), tid(E.dsml_token)
        self.rem = tid(E.LATEST_REMINDER_SP_TOKEN)
        self.task = {tid(t) for t in E.DS_TASK_SP_TOKENS.values()}
        self.added = set(tok.get_added_tokens_decoder())
        self.stats = Counter()

    def grammar(self, ids) -> str:
        """'' if every control id sits at a template position, else the first violation."""
        state, prev, in_think = ("start" if ids and ids[0] == self.bos else "unk"), None, False
        for i, t in enumerate(ids):
            if t in self.added:
                if t == self.bos:
                    if i:
                        return "bos mid-doc"
                elif t in (self.sys, self.user, self.rem):
                    if state == "assist":
                        return "user/system token inside assistant"
                    state = "sys" if t == self.sys else "user"
                elif t == self.asst:
                    if state == "assist":
                        return "assistant token inside assistant"
                    nx = ids[i + 1] if i + 1 < len(ids) else None
                    if nx not in (self.think, self.unthink, None) and nx not in self.task:
                        return "assistant token not followed by think token"
                    state, in_think = "assist", False
                elif t == self.think:
                    if state == "assist" and prev == self.asst:
                        in_think = True
                    elif state not in ("sys", "unk"):
                        return "<think> outside template position"
                elif t == self.unthink:
                    if state == "assist" and (prev == self.asst or in_think):
                        in_think = False
                    elif state not in ("sys", "unk"):
                        return "</think> outside template position"
                elif t == self.dsml:
                    if state not in ("assist", "sys", "unk") or in_think:
                        return "DSML outside assistant/tools section"
                elif t == self.eos:
                    if state not in ("assist", "unk"):
                        return "EOS outside assistant"
                    state = "out"
                elif t in self.task:
                    pass
                else:
                    return f"other control id {t}"
            prev = t
        return ""

    def rerender(self, ids) -> str:
        """Complete simple chat doc (BOS..EOS, no DSML): parse the 1017 text back to messages, render + tokenize with the
        1214 encoder, compare ids. Returns 'same' / 'differs' / 'skip'."""
        E = self.R.E
        if not ids or ids[0] != self.bos or ids[-1] != self.eos or self.dsml in ids:
            return "skip"
        text = self.R.tok.decode(ids, skip_special_tokens=False)
        import re
        marks = re.compile("(" + "|".join(re.escape(x) for x in (E.SYSTEM_SP_TOKEN, E.USER_SP_TOKEN, E.ASSISTANT_SP_TOKEN,
                                                                   E.eos_token)) + ")")
        parts = marks.split(text[len(E.bos_token):])
        if parts[0]:
            return "skip"
        msgs, k = [], 1
        while k < len(parts):
            m, body = parts[k], parts[k + 1] if k + 1 < len(parts) else ""
            if m == E.SYSTEM_SP_TOKEN:
                msgs.append({"role": "system", "content": body})
            elif m == E.USER_SP_TOKEN:
                msgs.append({"role": "user", "content": body})
            elif m == E.ASSISTANT_SP_TOKEN:
                if body.startswith(E.thinking_start_token) and E.thinking_end_token in body:
                    rc, c = body[len(E.thinking_start_token):].split(E.thinking_end_token, 1)
                    msgs.append({"role": "assistant", "content": c, "reasoning_content": rc})
                elif body.startswith(E.thinking_end_token):
                    msgs.append({"role": "assistant", "content": body[len(E.thinking_end_token):]})
                else:
                    return "skip"
            elif m == E.eos_token:
                if body:
                    return "skip"
            k += 2
        mode = "thinking" if any(m.get("reasoning_content") is not None for m in msgs) else "chat"
        try:
            p = E.encode_messages(msgs, thinking_mode=mode)
        except Exception:  # noqa: BLE001
            return "skip"
        if str(p) != text:
            return "skip"                 # parse ambiguity (not a rendering difference): the text itself differs
        new, _ = self.R.encode(p)
        return "same" if list(new) == list(ids) else "differs"


def old_rows(R, rng_budget=OLD_PER_BUCKET):
    """Whole rows of the 1017 s02 corpus: evenly spaced over each pool in visit order, skipping rows whose chat
    pieces fail the grammar check or whose re-render differs."""
    oc = OldCheck(R)
    rows = [json.loads(l) for l in open(OLD_CORPUS / "rows.jsonl")]
    tok = np.load(OLD_CORPUS / "tokens.npy", mmap_mode="r")
    typ = np.load(OLD_CORPUS / "types.npy", mmap_mode="r")
    val = np.load(OLD_CORPUS / "valid.npy", mmap_mode="r")
    by = defaultdict(list)
    for r in rows:
        by[r["bucket"]].append(r)
    out, stats = {}, {}
    for b in OLD_BUCKETS:
        cand = by[b]
        st = Counter()

        def row_ok(r):
            o = r["offset"]
            ids = np.asarray(tok[o:o + r["length"]]).tolist()
            ty, va = np.asarray(typ[o:o + r["length"]]), np.asarray(val[o:o + r["length"]])
            pos, ok = 0, True
            for d in r["docs"]:
                piece = ids[pos:pos + d["tokens"]]
                m = (ty[pos:pos + d["tokens"]] == -1) & (va[pos:pos + d["tokens"]] == 1)
                pos += d["tokens"]
                piece = [t for t, k in zip(piece, m) if k]
                if not any(t in (oc.user, oc.asst) for t in piece):
                    st["text_pieces"] += 1
                    continue
                st["chat_pieces"] += 1
                why = oc.grammar(piece)
                if why:
                    st[f"grammar_fail: {why}"] += 1
                    ok = False
                    continue
                if b != "vision":
                    rr = oc.rerender(piece)
                    st[f"rerender_{rr}"] += 1
                    if rr == "differs":
                        ok = False
            return ok
        if b == "longctx":
            pick = [min(cand, key=lambda r: (abs(r["length"] - rng_budget), r["row"]))]
            for r in pick:
                assert row_ok(r)
        else:
            n = max(1, round(rng_budget / 8192))
            pick, used = [], set()
            for k in range(n):
                i0 = int((k + 0.5) * len(cand) / n)
                for i in list(range(i0, len(cand))) + list(range(0, i0)):
                    if i in used:
                        continue
                    if row_ok(cand[i]):
                        pick.append(cand[i]); used.add(i)
                        break
                    st["rows_skipped"] += 1
        res = []
        for r in pick:
            o = r["offset"]
            res.append({"ids": np.asarray(tok[o:o + r["length"]]).tolist(),
                        "types": np.asarray(typ[o:o + r["length"]], np.int8),
                        "valid": np.asarray(val[o:o + r["length"]], np.uint8),
                        "flags": [np.zeros(r["length"], np.uint8)], "images": r["images"],
                        "docs": [{**d, "old_row": r["row"]} for d in r["docs"]], "old_row": r["row"],
                        "old_heldout": r["heldout"]})
        out[b] = res
        st["rows"] = len(res); st["tokens"] = sum(len(x["ids"]) for x in res)
        stats[b] = dict(st)
    return out, stats


# ----------------------------------------------------------------------------- writer
def write(d: Path, order, extra: dict):
    if (d / "manifest.json").exists():
        raise SystemExit(f"{d} exists; refusing to overwrite")
    d.mkdir(parents=True, exist_ok=True)
    T = sum(len(r["ids"]) for _, r in order)
    assert T <= TOKEN_CAP, (T, TOKEN_CAP)
    arr = {"tokens": np.zeros(T, np.uint32), "flags": np.zeros(T, np.uint8), "types": np.full(T, -1, np.int8),
           "valid": np.ones(T, np.uint8)}
    off = 0
    pb = defaultdict(Counter)
    with open(d / "rows.jsonl", "w") as fh:
        for i, (b, r) in enumerate(order):
            n = len(r["ids"])
            arr["tokens"][off:off + n] = np.asarray(r["ids"], np.uint32)
            fl = np.concatenate(r["flags"]) if r["flags"] else np.zeros(n, np.uint8)
            assert fl.size == n
            arr["flags"][off:off + n] = fl
            if "types" in r:
                arr["types"][off:off + n] = r["types"]; arr["valid"][off:off + n] = r["valid"]
            fam = "old" if b in OLD_BUCKETS else "s1"
            held = bool(r.get("heldout", False))
            nv = int(arr["valid"][off:off + n].sum())
            rec = {"row": i, "bucket": b, "bucket_id": BUCKETS.index(b), "family": fam, "offset": off, "length": n,
                   "heldout": held, "slice": bool(r.get("slice", False)), "n_valid": nv,
                   "images": r.get("images", []), "docs": r["docs"]}
            if fam == "old":
                rec["old_row"] = r["old_row"]
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            c = pb[b]
            c["rows"] += 1; c["tokens"] += n; c["valid_tokens"] += nv
            c["heldout_rows"] += int(held); c["heldout_tokens"] += n * int(held)
            c["slice_rows"] += int(bool(r.get("slice"))); c["slice_tokens"] += n * int(bool(r.get("slice")))
            c["tool_doc_tokens"] += sum(x["tokens"] for x in r["docs"] if x.get("tool"))
            c["dsml_block_tokens"] += int(((fl & bc.F_BLOCK) > 0).sum())
            c["dsml_special_tokens"] += int((np.asarray(r["ids"]) == bc.Renderer.DSML_ID).sum())
            c["tool_calls"] += sum(x.get("n_calls", 0) for x in r["docs"])
            c["decision_tokens"] += int(((fl & (bc.F_NAME | bc.F_KEY | bc.F_VAL | bc.F_EOS)) > 0).sum())
            c["assistant_tokens"] += int(((fl & bc.F_ASSIST) > 0).sum())
            c["answer_span_tokens"] += int(((fl & bc.F_ANSWER) > 0).sum())
            c["docs"] += len(r["docs"])
            c["parallel_docs"] += sum(1 for x in r["docs"] if x.get("parallel"))
            c["parallel_doc_tokens"] += sum(x["tokens"] for x in r["docs"] if x.get("parallel"))
            for x in r["docs"]:
                c[f"src:{x['source']}"] += x["tokens"]
            off += n
    for k, v in arr.items():
        np.save(d / f"{k}.npy", v)
    tot = Counter()
    for c in pb.values():
        tot.update(c)
    man = {"buckets": BUCKETS, "families": {"old": OLD_BUCKETS, "s1": S1_BUCKETS},
           "s1_bucket_names": {b: b[3:] for b in S1_BUCKETS},
           "rows": len(order), "tokens_total": T, "tokens_valid": int(arr["valid"].sum()),
           "max_row_len": max(len(r["ids"]) for _, r in order),
           "per_bucket": {b: dict(pb[b]) for b in BUCKETS if b in pb}, "totals": dict(tot),
           "dsml_share_tool_docs": tot["tool_doc_tokens"] / T, "dsml_share_block_tokens": tot["dsml_block_tokens"] / T,
           "tokens_sha256": hashlib.sha256(arr["tokens"].tobytes()).hexdigest(), **extra}
    (d / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    return man


# ----------------------------------------------------------------------------- build
def build(out: Path, scale: float):
    t0 = time.time()
    R = bc.Renderer()
    assert R.spans, "not a span-aware (1214+) encoder"
    bc.Renderer.DSML_ID = R.dsml_id
    rej, used = Counter(), set()
    rng = __import__("random").Random(1017)
    official = bc.verify_official_tests(R)
    assert all(official.values()), official
    fetch = json.load(open(bc.DL / "fetch_manifest.json"))
    licences = {k: {"source": v[0], "licence": v[1], "generator": v[2],
                    "revision": (fetch.get(k) or {}).get("revision") or (fetch.get(k) or {}).get("url"),
                    "licence_live": (fetch.get(k) or {}).get("licence_live")} for k, v in bc.LICENCE.items()}

    def tool_gen(name, stratum):
        it = bc.read_swe(rej) if name == "swe_rebench" else bc.read_nemo(name, rej)
        for d in it:
            if (bc.h10(name, d["id"]) == 0) == stratum:
                yield d

    # 1. held-out DSML slice (stratum 0): parallel docs first, then the 1017 slice recipe for the rest
    sl_par, sl_par_st = parallel_rows(R, {k: tool_gen(k, True) for k in NEMO}, 0, rej, used, min_docs=PAR_SLICE_MIN)
    sl_tok = sum(len(r["ids"]) for r in sl_par)
    sl_rest = bc.fill_bucket("toolcall", R, bc.weighted_merge({k: tool_gen(k, True) for k in bc.W["slice"]},
                                                              bc.W["slice"]),
                             bc.SLICE_TARGET - sl_tok, bc.ROW, rej, used,
                             doc_cap={**{k: 4096 for k in bc.W["slice"]}, "swe_rebench": bc.ROW})
    slice_rows = spread(sl_rest, sl_par)
    for r in slice_rows:
        r["heldout"] = r["slice"] = True

    # 2. S1 recipe at `scale` (stratum != 0), with the parallel slice inside s1_toolcall
    tgt = {b: int(v * scale) for b, v in bc.TARGET.items()}
    par_rows, par_st = parallel_rows(R, {k: tool_gen(k, False) for k in NEMO}, int(PAR_SHARE * tgt["toolcall"]),
                                     rej, used)
    par_tok = sum(len(r["ids"]) for r in par_rows)
    by = {}
    tc = bc.fill_bucket_tok("toolcall", R, {k: tool_gen(k, False) for k in bc.W["toolcall"]}, bc.W["toolcall"],
                            tgt["toolcall"] - par_tok, bc.ROW, rej, used)
    by["s1_toolcall"] = spread(tc, par_rows)
    by["s1_longsession"] = bc.long_rows(R, tool_gen("swe_rebench", False), tool_gen("nemo2_agent", False),
                                        tgt["longsession"], rej, used, rng)
    # At 0.6x the 127.5k multi-issue SWE session + one composed session already fill s1_longsession, which then has
    # no real single SWE run and (<= 2 rows) no held-out row. Add one real run (32k .. the room left under the cap),
    # as 1017 had (its 34.1k real run was the held-out long row).
    if len(by["s1_longsession"]) <= 2:
        room = TOKEN_CAP - LONG_EXTRA_RESERVE
        for d in tool_gen("swe_rebench", False):
            if (d["src"], d["id"]) in used:
                continue
            rd, why = R.chat_doc(d["msgs"], d["thinking"], min(bc.LONG_MAX, room), True, min_len=bc.LONG_MIN)
            if rd is None:
                rej[f"swe_rebench(long extra): {why.split(':')[0]}"] += 1
                continue
            used.add((d["src"], d["id"]))
            by["s1_longsession"].append(bc._one_row(d, rd))
            break
    ml = {k: bc.read_parquet_text(k, min_chars=200) for k in bc.W["multilingual"] if k.startswith("fw2_")}
    ml["aya"] = bc.read_aya(rej)
    by["s1_multilingual"] = bc.fill_bucket_tok("multilingual", R, ml, bc.W["multilingual"], tgt["multilingual"],
                                               bc.ROW, rej, used)
    kn = {"mintaka": bc.read_mintaka(),
          "fineweb_edu": bc.read_parquet_text("fineweb_edu", filt=lambda r: (r.get("int_score") or 0) >= 3)}
    by["s1_knowledge"] = bc.fill_bucket_tok("knowledge", R, kn, bc.W["knowledge"], tgt["knowledge"], bc.ROW, rej, used)
    by["s1_general"] = bc.fill_bucket_tok("general", R, {"fineweb": bc.read_parquet_text("fineweb")}, bc.W["general"],
                                          tgt["general"], bc.ROW, rej, used)

    # 3. old 9 buckets
    old, old_st = old_rows(R)
    by.update(old)

    # held out: every 10th row per bucket (longsession: the shortest), same rule as 1017; then the slice rows
    for b, rs in by.items():
        if b == "s1_longsession":
            if len(rs) > 2:
                min(rs, key=lambda r: len(r["ids"]))["heldout"] = True
        else:
            for i, r in enumerate(rs):
                r["heldout"] = i % 10 == 9
    by["s1_toolcall"] = spread(by["s1_toolcall"], slice_rows)
    order = bc.interleave({b: by[b] for b in BUCKETS if by.get(b)})
    extra = {"role": "1214 SHIP calibration corpus: S1 recipe (1214 render) + parallel-call slice + held-out DSML "
                     "slice + 1017 s02 old-bucket subsample; ONE teacher pass",
             "checkpoint": {"src": str(SRC), "revision": os.environ.get("V41_REV"),
                            "base_repo": os.environ.get("V41_BASE_REPO")},
             "encoding_sha256": hashlib.sha256((SRC / "encoding" / "encoding.py").read_bytes()).hexdigest(),
             "tokenizer_sha256": hashlib.sha256((SRC / "tokenizer.json").read_bytes()).hexdigest(),
             "tokenizer_1017_identical": (SRC / "tokenizer.json").read_bytes() ==
                                         (WORK.parent.parent / "DeepSeek-V4.1-Flash-1017" / "tokenizer.json").read_bytes(),
             "official_encoding_tests": official, "effort_thinking_docs": bc.EFFORT, "scale": scale, "targets": tgt,
             "old_corpus": str(OLD_CORPUS), "old_per_bucket_target": OLD_PER_BUCKET, "old_rows_check": old_st,
             "parallel": {"slice": sl_par_st, "main": par_st, "share_target": PAR_SHARE,
                          "rule": "consecutive assistant tool-call turns, only tool results in between; a later call "
                                  "joins only if none of its argument leaf values appears in an earlier result of the "
                                  "group without appearing in the context before the run (and it repeats no call); "
                                  "folded into one turn (first turn's content/reasoning) + all results in call order "
                                  "+ the next assistant turn; strict DSML round trip required"},
             "render_stats": dict(R.stats), "rejections": dict(rej), "licences": licences,
             "flags": {"1": "assistant", "2": "dsml block", "4": "tool name", "8": "param key", "16": "param value",
                       "32": "dsml structure", "64": "assistant EOS", "128": "knowledge answer span"},
             "heldout_rule": "every 10th row per bucket (s1_longsession: shortest row) + every slice row (stratum 0)"}
    man = write(out, order, extra)
    print(f"[x1214] {out}: {man['rows']} rows, {man['tokens_total']} tokens in {time.time() - t0:.0f}s", flush=True)
    return man


def file_hashes(d: Path):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir()) if p.is_file()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "s1" / "corpus_x1214"))
    ap.add_argument("--scale", type=float, default=0.62)
    ap.add_argument("--check-rebuild", action="store_true", help="build a second copy, require byte identity, delete it")
    a = ap.parse_args()
    out = Path(a.out)
    man = build(out, a.scale)
    if a.check_rebuild:
        tmp = out.parent / (out.name + ".rebuild")
        if tmp.exists():
            shutil.rmtree(tmp)
        build(tmp, a.scale)
        h1, h2 = file_hashes(out), file_hashes(tmp)
        same = h1 == h2
        (out / "rebuild_check.json").write_text(json.dumps({"byte_identical": same, "files": h1}, indent=1))
        print(f"[x1214] rebuild byte-identical: {same}", flush=True)
        if not same:
            raise SystemExit(f"rebuild differs: {[k for k in h1 if h1[k] != h2.get(k)]}")
        shutil.rmtree(tmp)
    print(json.dumps({b: man["per_bucket"][b]["tokens"] for b in man["per_bucket"]}), flush=True)


if __name__ == "__main__":
    main()
