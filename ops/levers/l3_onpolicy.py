#!/usr/bin/env python3
"""Lever 3 on-policy data builder (FP-3/FP-4 DRAFT; lever 3 is NOT registered -- see LEVER3_PLAN.md
"Gate text DRAFT"). CPU except `drive` (one gpuq job, no other engine resident).

  select    held-in code-gen prompts from $W/corpus (heldout == false), licence-verified sources only:
            nvidia/OpenCodeInstruct:train, nvidia/OpenCodeReasoning-2/train:{python,cpp} ($W/corpus/sources.json
            licence_live_ok true, cc-by-4.0). EXCLUDED: GPUMODE/KernelBook (live licence "other": UNVERIFIED);
            SakanaAI/AI-CUDA-Engineer-Archive (level_1 = KernelBench L1 tasks = L2 suite mlsys.kernelbench_l1).
            Prompt = a doc's tokens up to and including the Assistant tag (128804) and, if next, </think> (128822,
            chat mode), only for docs containing a User tag (128803) before it (complete prompts only).
            Disjointness (asserted, as lever 1 but finer): (a) whole-prompt sha256 not equal to any L1/L1b row
            (l1_gptq_overlay.heldout_hashes); (b) no token N-gram (default 13) shared with any L1/L1b row;
            (c) no word N-gram (default 13) of the decoded prompt shared with any L2 item text (every string in
            every item of every A192p.e2 suite, ops/eval/run.py resolve(...).load()). Any hit -> the prompt is dropped
            and counted; the final manifest is re-asserted clean.
            -> $W/lever3/onpolicy/manifest.json + prompts.jsonl ({id, domain, ids, source, doc})
  drive     sends the manifest to the engine at the L2 setting (chat, greedy, max 4,096 new tokens, seqmax 65536):
            ONE v41_decode load, `--chat-file prompts.jsonl` (lines carry "ids": v41_decode.cu reads q["ids"]),
            `--n 4096 --seqmax 65536 --json out.json`, no spec. Generated ids are the engine's own ("ids" per row).
            [tick 168: replaced by v41_server raw-ids, see cmd_drive.] Hook: --client batch is reserved for the FP-4 batch client (raises until it exists).
  pack      generated stream -> S1 corpus $W/s1/corpus_<tag> for the s03 teacher pass (V41_S1=<tag>);
            --chunk-tokens N splits into <tag>_c0.. corpora (FP-5 fallback).
  selftest  CPU, synthetic only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
USER, ASSIST, ENDTHINK, EOS = 128803, 128804, 128822, 1
SOURCES_OK = ("nvidia/OpenCodeInstruct:train", "nvidia/OpenCodeReasoning-2/train:python",
              "nvidia/OpenCodeReasoning-2/train:cpp")
SOURCES_EXCLUDED = {"GPUMODE/KernelBook:train": "UNVERIFIED licence (live 'other')",
                    "SakanaAI/AI-CUDA-Engineer-Archive:level_1": "KernelBench-L1-derived = L2 suite contamination"}
CAP, SEQMAX = 4096, 65536
L2_GEN = {"thinking_mode": "chat", "max_tokens": 4096, "temperature": 0.0, "top_p": 1.0, "seed": 0}


# ----------------------------------------------------------------------------- pure helpers (selftested)
def extract_prompt(doc: np.ndarray):
    """-> prompt ids (np.int64) or None"""
    a = np.flatnonzero(doc == ASSIST)
    if not len(a):
        return None
    e = int(a[0]) + 1
    if not (doc[:e] == USER).any():
        return None
    if e < len(doc) and doc[e] == ENDTHINK:
        e += 1
    return np.asarray(doc[:e], np.int64)


def tok_ngrams(t: np.ndarray, n: int) -> set:
    t = np.asarray(t, np.int64)
    if len(t) < n:
        return set()
    w = np.lib.stride_tricks.sliding_window_view(t, n)
    return {hashlib.blake2b(r.tobytes(), digest_size=8).digest() for r in w}


def word_ngrams(text: str, n: int) -> set:
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


class Disjoint:
    """reference sets: token n-grams + whole-row sha256 (L1/L1b), word n-grams (L2 texts)"""

    def __init__(self, n_tok: int = 13, n_word: int = 13):
        self.n_tok, self.n_word = n_tok, n_word
        self.tok, self.word, self.sha = set(), set(), set()

    def add_row(self, toks):
        self.tok |= tok_ngrams(toks, self.n_tok)
        self.sha.add(hashlib.sha256(np.ascontiguousarray(np.asarray(toks, np.uint32)).tobytes()).hexdigest())

    def add_text(self, text: str):
        self.word |= word_ngrams(text, self.n_word)

    def hits(self, ids, text: str) -> list:
        why = []
        if hashlib.sha256(np.ascontiguousarray(np.asarray(ids, np.uint32)).tobytes()).hexdigest() in self.sha:
            why.append("row_sha")
        if tok_ngrams(ids, self.n_tok) & self.tok:
            why.append("tok_ngram")
        if word_ngrams(text, self.n_word) & self.word:
            why.append("l2_word_ngram")
        return why

    def assert_clean(self, items):
        bad = [(it["id"], self.hits(it["ids"], it.get("text", ""))) for it in items]
        bad = [b for b in bad if b[1]]
        if bad:
            raise AssertionError(f"on-policy prompts overlap held-out/L2: {bad[:10]} ({len(bad)} total)")


def pack(seqs: list[dict], out: Path, tag: str, chunk_tokens: int | None = None) -> list[Path]:
    """seqs: [{id, ids (prompt+generated), prompt_tokens, source}] -> S1 corpus dir(s) (s03 V41_S1 layout)"""
    groups, cur, n = [], [], 0
    for s in seqs:
        L = len(s["ids"])
        if chunk_tokens and cur and n + L > chunk_tokens:
            groups.append(cur); cur, n = [], 0
        cur.append(s); n += L
    if cur:
        groups.append(cur)
    dirs = []
    for gi, g in enumerate(groups):
        d = out / (f"corpus_{tag}" if len(groups) == 1 else f"corpus_{tag}_c{gi}")
        d.mkdir(parents=True, exist_ok=False)
        tok = np.concatenate([np.asarray(s["ids"], np.uint32) for s in g])
        T = len(tok)
        np.save(d / "tokens.npy", tok)
        np.save(d / "types.npy", np.full(T, -1, np.int8))
        np.save(d / "valid.npy", np.ones(T, np.uint8))
        np.save(d / "flags.npy", np.zeros(T, np.uint8))
        off = 0
        with open(d / "rows.jsonl", "w") as f:
            for r, s in enumerate(g):
                L = len(s["ids"])
                f.write(json.dumps({"row": r, "bucket": "code", "bucket_id": 0, "offset": off, "length": L,
                                    "heldout": False, "n_valid": L, "images": [],
                                    "policy": s.get("policy", "on"), "role": s.get("role", "train"),
                                    "src_bucket": s.get("bucket", "code"), "prompt_tokens": int(s["prompt_tokens"]),
                                    "docs": [{"source": s.get("source", ""), "id": str(s["id"]), "tokens": L,
                                              "prompt_tokens": int(s["prompt_tokens"])}]}) + "\n")
                off += L
        man = {"buckets": ["code"], "rows": len(g), "tokens_total": T, "tokens_valid": T,
               "max_row_len": max(len(s["ids"]) for s in g), "tokens_sha256": hashlib.sha256(tok.tobytes()).hexdigest(),
               "panel": "lever3_onpolicy", "builder": "ops/levers/l3_onpolicy.py pack"}
        json.dump(man, open(d / "manifest.json", "w"), indent=1)
        dirs.append(d)
    return dirs


# ----------------------------------------------------------------------------- real-data commands (CPU)
def W():
    sys.path.insert(0, str(REPO))
    from ops.lib import env
    return env.WORK


def build_disjoint(w, a) -> "Disjoint":
    """reference sets for the registered disjointness asserts: L1 held-out + every L1b row (token n-grams, row sha),
    every A192p.e2 L2 item text (word n-grams)"""
    D = Disjoint(a.n_tok, a.n_word)
    sys.path.insert(1, str(REPO / "ops" / "levers"))
    import l1_gptq_overlay as L1
    for p in L1.L1_PANELS:                                       # L1 held-out rows + every L1b row
        d = w / "corpus" if p == "old_confirm" else w / "s1" / f"corpus_{p}"
        rows = [json.loads(l) for l in open(d / "rows.jsonl")]
        tk_ = np.load(d / "tokens.npy", mmap_mode="r")
        for R in rows:
            if R.get("heldout") or p == "dsml50k":
                D.add_row(np.asarray(tk_[R["offset"]:R["offset"] + R["length"]]))
    for d in sorted((w / "s1").glob("corpus_l1b_*")):
        tk_ = np.load(d / "tokens.npy", mmap_mode="r")
        for R in (json.loads(l) for l in open(d / "rows.jsonl")):
            D.add_row(np.asarray(tk_[R["offset"]:R["offset"] + R["length"]]))
    from ops.eval import run as ER                                # L2 item texts (all items, not just --n)
    ref = w / "eval_results" / "A192p.e2"
    for f in sorted(ref.glob("*.jsonl")):
        if ".rescored" in f.name:
            continue
        for s in ER.resolve(f.stem):
            for it in s.load():
                D.add_text(" ".join(x for x in _strings(it)))
    return D


def cmd_select(a):
    w = W()
    src = json.load(open(w / "corpus" / "sources.json"))
    for s in SOURCES_OK:
        if not src[s].get("licence_live_ok"):
            raise SystemExit(f"{s}: licence_live_ok is not true in sources.json")
    from ops.lib import tok as T
    from ops.lib import env
    tk = T.Tok(env.SRC)
    D = build_disjoint(w, a)
    rows = [json.loads(l) for l in open(w / "corpus" / "rows.jsonl")]
    toks = np.load(w / "corpus" / "tokens.npy", mmap_mode="r")
    items, dropped = [], {}
    for R in rows:
        if R["bucket"] != "code" or R.get("heldout"):
            continue
        off = R["offset"]
        for di, doc in enumerate(R["docs"]):
            sl = slice(off, off + doc["tokens"]); off += doc["tokens"]
            if doc["source"] not in SOURCES_OK:
                continue
            p = extract_prompt(np.asarray(toks[sl]))
            if p is None or len(p) + CAP > SEQMAX:
                continue
            if p[-1] != ENDTHINK:                    # L2 setting is chat mode: the template ends <Assistant></think>
                p = np.append(p, ENDTHINK)
            it = {"id": f"r{R['row']}d{di}", "domain": "code", "ids": p.tolist(), "source": doc["source"],
                  "text": tk.decode(p.tolist())}
            why = D.hits(it["ids"], it["text"])
            if why:
                for x in why:
                    dropped[x] = dropped.get(x, 0) + 1
                continue
            items.append(it)
    rng = np.random.default_rng(a.seed)
    items = [items[i] for i in sorted(rng.permutation(len(items))[:a.max_prompts])]
    D.assert_clean(items)
    out = w / "lever3" / "onpolicy"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "prompts.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps({k: it[k] for k in ("id", "domain", "ids", "source")}) + "\n")
    man = {"n": len(items), "prompt_tokens": sum(len(i["ids"]) for i in items), "dropped": dropped,
           "sources": list(SOURCES_OK), "excluded": SOURCES_EXCLUDED, "n_tok": a.n_tok, "n_word": a.n_word,
           "gen": L2_GEN, "seqmax": SEQMAX, "seed": a.seed, "prompts_sha256": hashlib.sha256(
               open(out / "prompts.jsonl", "rb").read()).hexdigest(), "ts": env.now()}
    json.dump(man, open(out / "manifest.json", "w"), indent=1)
    print(json.dumps(man, indent=1))


def _strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _strings(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _strings(v)


def cmd_drive(a):
    """tick 168 (2026-12-07): the drafted `v41_decode --chat-file` path was WRONG (that mode reads q["content"] and
    re-encodes text; it never reads "ids"). Drive now uses v41_server's raw-ids /v1/completions (the G2 path,
    E-G2 c1 10/10 token-identical): prompt ids verbatim (asserted), temperature 0, max_tokens 4096; the server is
    launched by ops/levers/l3_onpolicy.sh inside gpuq (seqmax 65536, spec 3: greedy spec == AR). Resumable: one
    line per prompt appended to gen.jsonl, done ids skipped."""
    if a.client == "batch":
        raise SystemExit("FP-4 batch client not built yet: hook reserved (same prompts.jsonl, same L2 gen)")
    if a.client != "server" or not a.url or not a.expect_model:
        raise SystemExit("drive needs --client server --url URL --expect-model NAME (launched by l3_onpolicy.sh)")
    import time
    sys.path.insert(1, str(REPO / "ops" / "engine"))
    import g2_continuation as G
    w = W()
    out = w / "lever3" / "onpolicy"
    cl = G.Client(a.url)
    ident = G.identity(cl, a.expect_model)
    done = set()
    gp = out / "gen.jsonl"
    if gp.exists():
        done = {json.loads(l)["id"] for l in open(gp) if l.strip()}
    prompts = [json.loads(l) for l in open(out / "prompts.jsonl")]
    t0, ntok = time.time(), 0
    with open(gp, "a") as f:
        for i, p in enumerate(prompts):
            if p["id"] in done:
                continue
            ids = list(p["ids"])
            r = cl.complete(ids, CAP)
            ntok += len(r["ids"])
            f.write(json.dumps({"id": p["id"], "ids": r["ids"], "n": len(r["ids"]), "truncated": len(r["ids"]) >= CAP,
                                "timings": r["timings"], "served_model": a.expect_model}) + "\n")
            f.flush()
            print(f"[l3-onpolicy] {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {i + 1}/{len(prompts)} {p['id']} "
                  f"gen {len(r['ids'])} ({ntok / max(time.time() - t0, 1e-9):.1f} tok/s cum)", flush=True)
    G.identity(cl, a.expect_model)                      # same server answered throughout
    json.dump({"served": ident, "engine": G.engine_info(), "gen": L2_GEN, "seqmax": SEQMAX, "ts": time.strftime(
        "%Y-%m-%dT%H:%M:%S%z")}, open(out / "gen_meta.json", "w"), indent=1)


ON_CAP = 150_000          # registered (c), tick 168: on-policy loss tokens <= 150k, off-policy tokens <= on-policy, total <= 300k
N_EVAL = 12               # registered (b): the 12 on-policy rows with the lowest sha256(id) = early-stop eval rows
OFF_BUCKETS_EXCLUDED = ("vision", "longctx")   # implementation of (c), tick 168: text rows only (pack writes types -1,
                                               # no image tensors) and 8,192-token rows (longctx rows are 65,536)


def sha_id(i: str) -> str:
    return hashlib.sha256(i.encode()).hexdigest()


def plan_mix(on: list[dict], off: list[dict], seed: int):
    """on: [{id, ids, prompt_tokens, ...}], off: candidate off-policy [{id, ids, ...}] (already disjoint-checked).
    -> (eval rows, on-policy train rows, off-policy train rows). Loss tokens of an on-policy row = generated tokens;
    of an off-policy row = all tokens. Whole rows only, seeded order, stop BEFORE exceeding a cap."""
    order = sorted(on, key=lambda r: sha_id(r["id"]))
    ev, rest = order[:N_EVAL], order[N_EVAL:]
    rng = np.random.default_rng(seed)
    rest = [rest[i] for i in rng.permutation(len(rest))]
    tr_on, n_on = [], 0
    for r in rest:
        k = len(r["ids"]) - r["prompt_tokens"]
        if n_on + k > ON_CAP:
            continue
        tr_on.append(r); n_on += k
    off = [off[i] for i in np.random.default_rng(seed).permutation(len(off))]
    tr_off, n_off = [], 0
    for r in off:
        if n_off + len(r["ids"]) > n_on:
            continue
        tr_off.append(r); n_off += len(r["ids"])
    return ev, tr_on, tr_off


def cmd_pack(a):
    """registered mix (SPRINT_LOG tick 168 (b)/(c)) -> ONE S1 corpus $W/s1/corpus_<tag>: on-policy rows (eval + train)
    then off-policy held-in rows; rows.jsonl carries policy/role/prompt_tokens (loss mask: generated tokens only for
    on-policy rows, every token for off-policy rows; eval rows never trained on)."""
    w = W()
    out = w / "lever3" / "onpolicy"
    pr = {json.loads(l)["id"]: json.loads(l) for l in open(out / "prompts.jsonl")}
    rows = [json.loads(l) for l in open(out / "gen.jsonl") if l.strip()]
    assert len({r["id"] for r in rows}) == len(rows) == len(pr), "gen.jsonl incomplete or duplicated"
    on = []
    for r in rows:
        p = pr[r["id"]]
        on.append({"id": r["id"], "ids": p["ids"] + list(r["ids"]), "prompt_tokens": len(p["ids"]),
                   "source": p["source"], "policy": "on"})
    from ops.lib import tok as T
    from ops.lib import env
    tk = T.Tok(env.SRC)
    D = build_disjoint(w, a)
    crow = [json.loads(l) for l in open(w / "corpus" / "rows.jsonl")]
    ctok = np.load(w / "corpus" / "tokens.npy", mmap_mode="r")
    off, dropped = [], {}
    for R in crow:
        if R.get("heldout") or R["bucket"] in OFF_BUCKETS_EXCLUDED or R.get("images") or R["n_valid"] != R["length"]:
            continue
        ids = np.asarray(ctok[R["offset"]:R["offset"] + R["length"]], np.int64)
        why = D.hits(ids, tk.decode(ids.tolist()))
        if why:
            for x in why:
                dropped[x] = dropped.get(x, 0) + 1
            continue
        off.append({"id": f"corpus_r{R['row']}", "ids": ids.tolist(), "prompt_tokens": 0, "bucket": R["bucket"],
                    "source": ";".join(sorted({d["source"] for d in R["docs"]})), "policy": "off"})
    ev, tr_on, tr_off = plan_mix(on, off, a.seed)
    for r in ev:
        r["role"] = "eval"
    for r in tr_on + tr_off:
        r["role"] = "train"
    seqs = ev + tr_on + tr_off
    dirs = pack(seqs, w / "s1", a.tag, a.chunk_tokens)
    n_on = sum(len(r["ids"]) - r["prompt_tokens"] for r in tr_on)
    n_off = sum(len(r["ids"]) for r in tr_off)
    mix = {"eval_ids": [r["id"] for r in ev], "train_on_rows": len(tr_on), "train_off_rows": len(tr_off),
           "train_on_loss_tokens": n_on, "train_off_tokens": n_off, "on_share": n_on / max(n_on + n_off, 1),
           "unused_on_rows": len(on) - len(ev) - len(tr_on), "off_candidates": len(off), "off_dropped": dropped,
           "off_buckets": {b: sum(r.get("bucket") == b for r in tr_off) for b in sorted({r.get("bucket") for r in tr_off})},
           "seed": a.seed, "dirs": [str(d) for d in dirs], "ts": env.now()}
    assert n_on <= ON_CAP and n_off <= n_on and n_on + n_off <= 300_000
    json.dump(mix, open(out / "mix.json", "w"), indent=1)
    print(json.dumps(mix, indent=1))


# ----------------------------------------------------------------------------- selftest
def selftest(a) -> bool:
    import tempfile
    ok = True
    rng = np.random.default_rng(0)
    # 1. prompt extraction
    doc = np.array([0, USER, 5, 6, 7, ASSIST, ENDTHINK, 9, 9, EOS])
    p1 = extract_prompt(doc)
    r = (p1 is not None and p1.tolist() == [0, USER, 5, 6, 7, ASSIST, ENDTHINK]
         and extract_prompt(np.array([5, 6, ASSIST, 9])) is None and extract_prompt(np.array([USER, 5, 6])) is None)
    print(f"[l3-onpolicy] selftest extract {'PASS' if r else 'FAIL'}", flush=True)
    ok &= r
    # 2. disjointness: synthetic held-out rows + L2 text; a clean prompt passes, planted overlaps are caught
    D = Disjoint(n_tok=13, n_word=6)
    held = [rng.integers(1000, 100000, 500) for _ in range(5)]
    for h in held:
        D.add_row(h)
    D.add_text("Write a Verilog module that implements a frequency divider by an even number N with reset")
    clean = {"id": "c", "ids": rng.integers(200000, 300000, 300).tolist(), "text": "write a python function that sorts"}
    tokhit = {"id": "t", "ids": np.concatenate([rng.integers(200000, 300000, 50), held[2][100:113]]).tolist(),
              "text": "unrelated"}
    tok12 = {"id": "t12", "ids": np.concatenate([rng.integers(200000, 300000, 50), held[2][100:112]]).tolist(),
             "text": "unrelated"}
    shahit = {"id": "s", "ids": held[0].tolist(), "text": ""}
    l2hit = {"id": "l", "ids": rng.integers(200000, 300000, 30).tolist(),
             "text": "Please: write a VERILOG module that implements a   frequency divider, thanks"}
    got = {it["id"]: D.hits(it["ids"], it["text"]) for it in (clean, tokhit, tok12, shahit, l2hit)}
    r = (got["c"] == [] and got["t"] == ["tok_ngram"] and got["t12"] == [] and "row_sha" in got["s"]
         and got["l"] == ["l2_word_ngram"])
    try:
        D.assert_clean([clean, tokhit]); r_assert = False
    except AssertionError:
        r_assert = True
    D.assert_clean([clean, tok12])
    r &= r_assert
    print(f"[l3-onpolicy] selftest disjoint {'PASS' if r else 'FAIL'} hits={got} assert_raises={r_assert}", flush=True)
    ok &= r
    # 3. pack: layout, offsets, round trip, chunk fallback
    seqs = [{"id": f"q{i}", "ids": rng.integers(0, 129280, int(n)).tolist(), "prompt_tokens": 7, "source": "x"}
            for i, n in enumerate([30, 50, 20, 40])]
    with tempfile.TemporaryDirectory() as td:
        d1 = pack(seqs, Path(td), "t")
        dc = pack(seqs, Path(td), "u", chunk_tokens=80)
        d = d1[0]
        man = json.load(open(d / "manifest.json"))
        rows = [json.loads(l) for l in open(d / "rows.jsonl")]
        tok = np.load(d / "tokens.npy")
        rt = all(tok[R["offset"]:R["offset"] + R["length"]].tolist() == s["ids"] for R, s in zip(rows, seqs))
        lay = (man["tokens_total"] == 140 == len(tok) and man["max_row_len"] == 50 and tok.dtype == np.uint32
               and np.load(d / "types.npy").dtype == np.int8 and len(np.load(d / "valid.npy")) == 140
               and man["tokens_sha256"] == hashlib.sha256(tok.tobytes()).hexdigest())
        sizes = [json.load(open(x / "manifest.json"))["tokens_total"] for x in dc]
        ch = [x.name for x in dc] == ["corpus_u_c0", "corpus_u_c1"] and sizes == [80, 60]   # greedy fill, rows never split
    r = rt and lay and ch
    print(f"[l3-onpolicy] selftest pack {'PASS' if r else 'FAIL'} roundtrip={rt} layout={lay} chunks={sizes}", flush=True)
    ok &= r
    # 4. registered mix: 12 eval rows by lowest sha256(id), on-policy loss tokens <= ON_CAP, off <= on, whole rows
    on = [{"id": f"p{i}", "ids": [0] * (100 + 4000 * (i % 3)), "prompt_tokens": 100} for i in range(128)]
    off = [{"id": f"c{i}", "ids": [0] * 8192, "prompt_tokens": 0} for i in range(300)]
    ev, tr_on, tr_off = plan_mix(on, off, 0)
    n_on = sum(len(x["ids"]) - x["prompt_tokens"] for x in tr_on); n_off = sum(len(x["ids"]) for x in tr_off)
    want_ev = sorted(on, key=lambda x: sha_id(x["id"]))[:N_EVAL]
    ev2, _, _ = plan_mix(list(reversed(on)), off, 0)
    r = (len(ev) == N_EVAL and [x["id"] for x in ev] == [x["id"] for x in want_ev] == [x["id"] for x in ev2]
         and not ({x["id"] for x in ev} & {x["id"] for x in tr_on}) and n_on <= ON_CAP and n_off <= n_on
         and n_on > ON_CAP - 8000 and n_off > n_on - 8192)
    print(f"[l3-onpolicy] selftest mix {'PASS' if r else 'FAIL'} on {n_on} off {n_off} rows {len(tr_on)}/{len(tr_off)}", flush=True)
    ok &= r
    print(f"[l3-onpolicy] selftest {'PASS' if ok else 'FAIL'}", flush=True)
    return bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "select", "drive", "pack"])
    ap.add_argument("--n-tok", type=int, default=13)
    ap.add_argument("--n-word", type=int, default=13)
    ap.add_argument("--max-prompts", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--client", choices=["server", "batch"], default="server")
    ap.add_argument("--url")
    ap.add_argument("--expect-model")
    ap.add_argument("--ckpt")
    ap.add_argument("--keepset")
    ap.add_argument("--tag", default="l3op")
    ap.add_argument("--chunk-tokens", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest(a) else 1)
    {"select": cmd_select, "drive": cmd_drive, "pack": cmd_pack}[a.cmd](a)


if __name__ == "__main__":
    main()
