#!/usr/bin/env python3
"""PROTOCOL_V2 section 3 scheduler: staged caps with exact raw-id continuation, loop detector, pilot, forced answer.

    staged.py run SUITE --phase {pilot,A,B,forced} --url U --expect-model M --out F.jsonl [--c-op N] [--n N]
    staged.py plan F.jsonl --budget-mtok X --n-planned N [--floor N]   # after the pilot: C_op, mean tokens, n, loop FP
    staged.py selftest                                                 # CPU, fake server

One append-only jsonl per suite. Every server request is a "stage" record (ids, seed, sampling, timings); an item's
state is rebuilt from its stage records, so a killed run resumes. A finished item also gets one "item" record
(records.py schema). Stage 0 goes through /v1/chat/completions (the server's own template); later stages send
prompt ids + generated ids to /v1/completions. The final text is decoded from ids, never glued from text pieces.

Continuation seeds (PROTOCOL_V2 amendment 2026-12-09b): stage k >= 1 uses crc32("suite/item/sample/ck"). Reusing the
stage-0 seed would replay the same random stream from its start, so the resumed draws would repeat earlier draws.
Image and tool suites cannot continue (raw ids carry no pixels, and the raw endpoint has no tool parser): they run at
C_op = C_max.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from ops.eval import common as C  # noqa: E402
from ops.eval import l2_loops as L  # noqa: E402
from ops.eval.v2 import records as R  # noqa: E402

EOS, THINK_END, IMAGE_TOK = 1, 128822, 129264
CTX_MARGIN, FORCED_TOKENS, TEMPQUANT, STEP = 16, 2048, 1.04, 4096
TOKENIZER = Path.home() / "models/DeepSeek-V4.1-Flash-1017/tokenizer.json"


class Tok:
    def __init__(self, path=TOKENIZER):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(str(path))
        assert self.t.token_to_id("</think>") == THINK_END

    def decode(self, ids):
        return self.t.decode([i for i in ids if i != EOS], skip_special_tokens=False)

    def encode(self, s):
        return self.t.encode(s, add_special_tokens=False).ids


class Client(C.Server):
    def __init__(self, url, timeout=14400):
        super().__init__(url, timeout, return_token_ids=True)

    def complete(self, ids, gen: C.GenConfig) -> dict:
        body = {"prompt": ids, "max_tokens": gen.max_tokens, "temperature": gen.temperature, "top_p": gen.top_p,
                "seed": gen.seed, "return_token_ids": True}
        req = urllib.request.Request(self.url + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:400]!r}") from None
        out["_latency_s"] = round(time.time() - t0, 3)
        if out.get("prompt_token_ids") != ids:
            raise RuntimeError("server did not take the prompt ids verbatim")
        return out


def stage_seed(suite, item, sample, k) -> int:
    if k == 0:
        return R.item_seed(suite, item, sample)
    return zlib.crc32(f"{suite}/{item}/{sample}/c{k}".encode()) & 0xFFFFFFFF


class Item:
    """State of one item x sample, rebuilt from its stage records."""

    def __init__(self, it, sample=0):
        self.it, self.sample, self.stages = it, sample, []
        self.prompt, self.gen, self.ms, self.forced = None, [], [], None

    def add(self, st):
        if st["kind"] == "forced":
            self.forced = st
            return
        if st["k"] == 0:
            self.prompt = st["prompt_token_ids"]
        self.stages.append(st)
        self.gen += st["token_ids"]
        self.ms += st["token_ms"] or []

    @property
    def eos(self):
        return bool(self.gen) and self.gen[-1] == EOS


class Runner:
    def __init__(self, suite, server, tok, out, expect, seqmax, max_retries=3, retry_s=5):
        self.s, self.sv, self.tok, self.out, self.expect, self.seqmax = suite, server, tok, Path(out), expect, seqmax
        self.retries, self.retry_s, self.w, self.ident_ref = max_retries, retry_s, None, None
        self.state, self.final = {}, {}
        if self.out.exists():
            self._load()

    def _load(self):
        its = {i["id"]: i for i in self.s.ordered()}
        for line in open(self.out):
            r = json.loads(line)
            key = (r.get("item_id"), r.get("sample"))
            if r["type"] == "stage":
                self.state.setdefault(key, Item(its[key[0]], key[1])).add(r)
            elif r["type"] == "item":
                self.final[key] = r

    def begin(self, header):
        self.w, self.ident_ref = C.ResultWriter(self.out), header["identity_ref"]
        self.w.write(header)

    def get(self, it, sample):
        return self.state.setdefault((it["id"], sample), Item(it, sample))

    def total_cap(self, x, cap):
        """Tokens this item may reach: the cap, or what the context leaves."""
        if x.prompt is None:
            return cap
        return min(cap, self.seqmax - len(x.prompt) - CTX_MARGIN)

    def signals(self, x, upto=None):
        ids = [i for i in x.gen[:upto] if i != EOS]
        return L.v2_loop_signals(self.tok.decode(ids[-L.V2_WINDOW_TOKENS:]), ids)

    def step(self, x, upto, kind="gen"):
        """Generate until the item holds `upto` tokens or ends. -> error string or None."""
        k = len(x.stages)
        need = upto - len(x.gen)
        if x.eos or need <= 0:
            return None
        base = self.s.sampling(x.it, need, x.sample)
        gen = _replace(base, stage_seed(self.s.name, x.it["id"], x.sample, k))
        if k and (IMAGE_TOK in x.prompt or getattr(self.s, "tool_suite", False)):
            raise RuntimeError(f"{x.it['id']}: image and tool prompts cannot be continued from raw ids")
        kw = {"tools": self.s.tools(x.it)} if getattr(self.s, "tool_suite", False) else {}
        r, err = None, None
        for attempt in range(1, self.retries + 1):
            try:
                r = self.sv.chat(self.s.messages(x.it), gen, **kw) if k == 0 else self.sv.complete(x.prompt + x.gen, gen)
                self._check(r, need)
                err = None
                break
            except C.IdentityError:
                raise
            except Exception as e:
                r, err = None, f"{type(e).__name__}: {str(e)[:300]}"
                time.sleep(self.retry_s)
        if err:
            return err
        st = self._stage(x, k, kind, gen, r)
        self.w.write(st)
        x.add(st)
        return None

    def _check(self, r, need):
        if r.get("model") != self.expect:
            raise C.IdentityError(f"response model {r.get('model')!r} != {self.expect!r}")
        ids = r["choices"][0].get("token_ids")
        if not ids or not r.get("prompt_token_ids"):
            raise RuntimeError("response lacks token ids (server without return_token_ids?)")
        if EOS in ids[:-1]:
            raise RuntimeError("EOS inside the generation")
        if len(ids) > need or (ids[-1] != EOS and len(ids) < need):
            raise RuntimeError(f"generation ended at {len(ids)} of {need} tokens without EOS")

    def _stage(self, x, k, kind, gen, r):
        ch = r["choices"][0]
        return {"type": "stage", "suite": self.s.name, "item_id": x.it["id"], "sample": x.sample, "k": k, "kind": kind,
                "seed": gen.seed, "sampling": gen.asdict(),
                "prompt_token_ids": r["prompt_token_ids"] if k == 0 else None,   # k >= 1: stage-0 prompt + prior ids
                "n_prompt_tokens": len(r["prompt_token_ids"]), "token_ids": ch["token_ids"],
                "tool_calls": (ch.get("message") or {}).get("tool_calls"),
                "token_ms": ch.get("token_ms"), "timings": (r.get("timings") or {}) | {"client_latency_s": r.get("_latency_s")},
                "spec_profile": r.get("spec_profile"), "response_id": r.get("id"), "served_model": r["model"],
                "identity_ref": self.ident_ref, "at": C.now()}

    def advance(self, x, cap, c_max, passive=False):
        """Run to `cap` and classify. E/L/U/X are final; STAGE means unfinished below C_max."""
        err = self.step(x, self.total_cap(x, cap))
        if err is None and not x.eos:       # the first reply reveals the prompt length
            err = self.step(x, self.total_cap(x, cap))
        if err:
            return self.finish(x, "X", None, err)
        if x.eos:
            return self.finish(x, "E", self.signals(x))
        sig = self.signals(x)
        top = self.total_cap(x, c_max)
        if len(x.gen) >= top:
            return self.finish(x, "L" if sig["fired"] else "U", sig)
        if sig["fired"] and not passive:    # persistence check, at once (the prefix is still cached)
            err = self.step(x, min(len(x.gen) + L.V2_PERSIST_TOKENS, top), "persist")
            if err:
                return self.finish(x, "X", sig, err)
            later = self.signals(x)
            if x.eos:
                return self.finish(x, "E", later)
            if L.v2_is_loop(sig, later):
                return self.finish(x, "L", {"boundary": sig, "later": later, "fired": True})
            if len(x.gen) >= top:
                return self.finish(x, "L" if later["fired"] else "U", later)
        return "STAGE"

    def split(self, x):
        """(reasoning, content) from ids. A thinking turn with no </think> has no content."""
        ids = [i for i in x.gen if i != EOS]
        if getattr(self.s, "mode", "T") != "T":
            return None, self.tok.decode(ids)
        if THINK_END not in ids:
            return self.tok.decode(ids), ""
        j = ids.index(THINK_END)
        return self.tok.decode(ids[:j]), self.tok.decode(ids[j + 1:])

    def finish(self, x, outcome, sig, err=None):
        if x.stages:
            st0 = x.stages[0]
            reasoning, content = self.split(x)
            calls = {"tool_calls": st0.get("tool_calls")} if getattr(self.s, "tool_suite", False) else {}
            tim = {"prefill_ms": sum(s["timings"].get("prefill_ms") or 0 for s in x.stages),
                   "decode_ms": sum(s["timings"].get("decode_ms") or 0 for s in x.stages), "per_token_ms": x.ms,
                   "stages": [{"k": s["k"], "kind": s["kind"], "seed": s["seed"], "n": len(s["token_ids"])}
                              for s in x.stages]}
            resp = {"model": st0["served_model"], "id": st0["response_id"], "spec_profile": st0["spec_profile"],
                    "prompt_token_ids": x.prompt, "timings": tim,
                    "usage": {"prompt_tokens": len(x.prompt), "completion_tokens": len(x.gen)},
                    "choices": [{"finish_reason": "stop" if x.eos else "length", "token_ids": x.gen,
                                 "message": {"content": content, "reasoning_content": reasoning} | calls}]}
            result = self.s.score(x.it, content, **calls) if outcome != "X" else None
            sampling = st0["sampling"] | {"max_tokens": len(x.gen) + (1 if x.eos else 0)}
        else:
            resp, result, sampling = None, None, self.s.sampling(x.it, None, x.sample).asdict()
        rec = R.item_record(suite=self.s.name, item_id=x.it["id"], sample=x.sample,
                            seed=stage_seed(self.s.name, x.it["id"], x.sample, 0), messages=self.s.messages(x.it),
                            sampling=sampling, response=resp, identity_ref=self.ident_ref, at=C.now(), error=err,
                            result=result, loop=sig, outcome=outcome)
        self.w.write(rec)
        self.final[(x.it["id"], x.sample)] = rec
        return outcome

    def phase(self, items, cap, c_max, passive=False, retry_x=True):
        tally = {}
        for it, sample in items:
            key = (it["id"], sample)
            if key in self.final and not (retry_x and self.final[key]["outcome"] == "X"):
                o = self.final[key]["outcome"]
            else:
                x = self.get(it, sample)
                o = self.advance(x, cap, c_max, passive)
                print(f"[{self.s.name}] {it['id']}/{sample} {o} {len(x.gen)} tok", flush=True)   # ids only
            tally[o] = tally.get(o, 0) + 1
        return tally

    def force(self, items):
        """Section 3.3 forced answer, U items only. Reported separately; the strict score never changes."""
        if getattr(self.s, "tool_suite", False) or getattr(self.s, "no_continue", False):
            return 0        # no raw-id continuation for image and tool prompts
        n = 0
        for it, sample in items:
            key = (it["id"], sample)
            x = self.state.get(key)
            if (self.final.get(key) or {}).get("outcome") != "U" or x.forced:
                continue
            closed = getattr(self.s, "mode", "T") != "T" or THINK_END in x.gen
            lead = self.tok.encode(("" if closed else "</think>") + "\n\nFinal answer:")
            gen = _replace(self.s.sampling(it, FORCED_TOKENS, sample),
                           stage_seed(self.s.name, it["id"], sample, len(x.stages)))
            ids = x.prompt + x.gen + lead
            room = self.seqmax - len(ids) - CTX_MARGIN
            if room < 64:
                continue
            gen = _replace(gen, gen.seed, min(FORCED_TOKENS, room))
            r = self.sv.complete(ids, gen)
            self._check(r, gen.max_tokens)
            st = self._stage(x, len(x.stages), "forced", gen, r)
            st["lead_ids"] = lead
            st["result"] = self.s.score(it, "Final answer:" + self.tok.decode(st["token_ids"]))
            self.w.write(st)
            x.add(st)
            n += 1
        return n


def _replace(gen, seed, max_tokens=None):
    import dataclasses
    return dataclasses.replace(gen, seed=seed, max_tokens=max_tokens or gen.max_tokens)


# ------------------------------------------------------------------------------------------------------- pilot plan
def plan(items, budget_tok, n_planned, floor=0):
    """Section 3.1 step 2 and the section 1 budget rule, from the pilot's item records."""
    ok = [r for r in items if r["outcome"] != "X"]
    if not ok:
        raise SystemExit("no usable pilot items")
    ended = sorted(r["n_generated_tokens"] for r in ok if r["outcome"] == "E")
    mu = sum(r["n_generated_tokens"] for r in ok) / len(ok)
    p90 = ended[math.ceil(0.9 * len(ended)) - 1] if ended else None
    c_op = max(8192, math.ceil(p90 / STEP) * STEP) if p90 else None
    n = min(n_planned, int(budget_tok // mu))
    fired = [r["item_id"] for r in ok if r["outcome"] == "E" and (r["loop"] or {}).get("fired")]
    return {"pilot_n": len(ok), "outcomes": {o: sum(r["outcome"] == o for r in items) for o in "ELUX"},
            "p90_natural": p90, "c_op": c_op, "mean_tokens": round(mu, 1), "n_budget": n, "floor": floor,
            "below_floor": n < floor, "loop_fp": f"{len(fired)}/{len(ended)}",
            "loop_fp_ok": len(fired) <= 0.02 * len(ended), "loop_fp_items": fired}


def cmd_plan(a):
    _, items, _ = C.read_results(Path(a.file))
    last = {(r["item_id"], r["sample"]): r for r in items}
    print(json.dumps(plan(list(last.values()), a.budget_mtok * 1e6, a.n_planned, a.floor), indent=1))


# -------------------------------------------------------------------------------------------------------------- run
def cmd_run(a):
    from ops.eval.v2 import suites_mc as M
    from ops.eval.v2 import suites_text as X
    from ops.eval.v2 import suites_tools as T
    from ops.eval.v2 import suites_image as I
    from ops.eval.v2 import suites_kb as K
    s = (M.SUITES | X.SUITES | T.SUITES | I.SUITES | K.SUITES)[a.suite]
    want = getattr(s, "samples", 1)
    if a.samples is None:
        a.samples = want
    if C.sha256_file(M.PROTOCOL) != M.PROTOCOL_SHA:
        raise SystemExit("PROTOCOL_V2.md hash mismatch: registered protocol changed")
    sv = Client(a.url)
    ident = sv.assert_identity(a.expect_model)
    h = ident["health"]
    if abs((h.get("tempquant") or 0) - TEMPQUANT) > 1e-6:
        raise SystemExit(f"/health tempquant {h.get('tempquant')} != {TEMPQUANT}: run void (amendment 2026-12-09)")
    if getattr(s, "seqmax", h["seqmax"]) != h["seqmax"]:
        raise SystemExit(f"{s.name} needs seqmax {s.seqmax}, the server has {h['seqmax']}")
    order = s.ordered()
    if a.n:
        order = order[:a.n]
    todo = [(it, k) for k in range(a.samples) for it in order]
    c_max = s.c_max
    if a.phase == "pilot":
        n = max(10, math.ceil(0.1 * len(order)))
        todo, cap = [(it, 0) for it in order[:n]], c_max
    elif a.phase == "A":
        if not a.c_op:
            raise SystemExit("phase A needs --c-op (frozen by the pilot amendment)")
        cap = min(a.c_op, c_max)
        if cap < c_max:
            raise SystemExit(f"no continuation: run {s.name} with --c-op {c_max} (amendment 2026-12-10d)")
    else:
        cap = c_max
    run = Runner(s, sv, Tok(), a.out, a.expect_model, h["seqmax"])
    ref = R.sha256_text(json.dumps(ident, sort_keys=True))
    run.begin(R.header_record(
        suite=s.name, protocol_sha256=M.PROTOCOL_SHA, harness=M.HARNESS, identity_start=ident, identity_ref=ref,
        expected_model=a.expect_model, seqmax=h["seqmax"], data=s.data_meta(), phase=a.phase, cap=cap, c_max=c_max,
        item_ids_sha256=hashlib.sha256("\n".join(i["id"] for i in order).encode()).hexdigest(), n_items=len(order),
        subset_seed=M.SEED, sampling_base=s.sampling(order[0], cap).asdict() | {"seed": "crc32(suite/item/sample[/ck])"},
        argv=sys.argv, started=C.now(), samples=a.samples, mem_state=C.mem_state()))
    res = run.force(todo) if a.phase == "forced" else run.phase(todo, cap, c_max, passive=a.phase == "pilot")
    end = sv.identity()
    if end["model_ids"] != ident["model_ids"] or end["health"].get("seqmax") != h["seqmax"]:
        run.w.write({"type": "abort", "why": f"identity changed: {end}", "at": C.now()})
        raise C.IdentityError("identity changed during run")
    run.w.write({"type": "summary", "phase": a.phase, "result": res, "identity_end": end, "at": C.now()})
    print(json.dumps({"phase": a.phase, "result": res}))


# --------------------------------------------------------------------------------------------------------- selftest
def cmd_selftest(_a):
    real = Tok()
    assert real.encode("</think>")[0] == THINK_END
    s = "héllo 世界 </think>\n\nAnswer: C"
    assert real.decode(real.encode(s) + [EOS]) == s, "decode round trip"

    class S:
        name, mode, c_max = "fake", "T", 20000
        ids = ["short", "long", "loop", "unfin", "bad", "flaky"]

        def ordered(self):
            return [{"id": i, "gold": "C"} for i in self.ids]

        def messages(self, it):
            return [{"role": "user", "content": it["id"]}]

        def sampling(self, it, mt=None, sample=0):
            return C.GenConfig(max_tokens=mt or self.c_max, thinking_mode="thinking", reasoning_effort=75,
                               temperature=1.0, top_p=0.95, seed=R.item_seed(self.name, it["id"], sample))

        def score(self, it, content):
            return {"pass": content.strip().endswith("Answer: C") or content.strip().endswith("answer: C")}

    tail = real.encode("</think>\n\nAnswer: C") + [EOS]
    line = real.encode("the same line over and over\n")

    class Fake:
        """Each item's full output is fixed, so any split of it must give the same final record."""
        def __init__(self):
            self.calls, self.fail = [], {"flaky": 2}

        def full(self, name):
            rnd = [1000 + (zlib.crc32(f"{name}{i}".encode()) % 50000) for i in range(30000)]
            return {"short": rnd[:500] + tail, "long": rnd[:9000] + tail, "loop": rnd[:500] + line * 4000,
                    "unfin": rnd, "flaky": rnd[:50] + tail}.get(name)

        def _r(self, name, prompt, done, gen):
            self.calls.append((name, done, gen.max_tokens, gen.seed))
            if name == "bad" or self.fail.get(name, 0) > 0:
                self.fail[name] = self.fail.get(name, 0) - 1
                raise RuntimeError("planted")
            ids = self.full(name)[done:done + gen.max_tokens]
            return {"model": "m", "id": "x", "prompt_token_ids": prompt, "timings": {"prefill_ms": 1, "decode_ms": 2},
                    "choices": [{"token_ids": ids, "token_ms": [1.0] * len(ids)}]}

        def chat(self, msgs, gen):
            n = msgs[0]["content"]
            return self._r(n, [0, 100 + S.ids.index(n)], 0, gen)

        def complete(self, ids, gen):
            name = S.ids[ids[1] - 100]
            gen_ids = ids[2:]
            if gen_ids != self.full(name)[:len(gen_ids)]:        # forced answer: prompt + gen + lead
                assert name == "unfin"
                return {"model": "m", "id": "f", "prompt_token_ids": ids, "timings": {},
                        "choices": [{"token_ids": real.encode(" C") + [EOS], "token_ms": [1.0]}]}
            return self._r(name, ids, len(gen_ids), gen)

    with tempfile.TemporaryDirectory() as d:
        def mk(f, sv, seqmax=10 ** 6):
            r = Runner(S(), sv, real, f"{d}/{f}", "m", seqmax, retry_s=0)
            r.begin({"type": "header", "identity_ref": "ref"})
            return r
        todo = [(i, 0) for i in S().ordered()]

        sv = Fake()
        r = mk("a", sv)
        t = r.phase(todo, 8192, 20000)
        assert t == {"E": 2, "STAGE": 2, "L": 1, "X": 1}, t
        x = r.state[("loop", 0)]
        assert len(x.gen) == 8192 + 2048 and x.stages[-1]["kind"] == "persist"
        r = mk("a", sv)                                          # a fresh process resumes from the file
        ncalls = len(sv.calls)
        t = r.phase(todo, 20000, 20000)
        assert t == {"E": 3, "L": 1, "U": 1, "X": 1}, t
        again = [c for c in sv.calls[ncalls:] if c[0] not in ("bad",)]
        assert sorted((c[0], c[1]) for c in again) == [("long", 8192), ("unfin", 8192)], again
        f = r.final[("long", 0)]

        class TS(S):                                             # tool suite: schemas go out, parsed calls reach the score
            tool_suite, ids = True, ["short"]

            def tools(self, it):
                return [{"schema": it["id"]}]

            def score(self, it, content, tool_calls=None):
                return {"pass": tool_calls == ["call"]}

        class TF(Fake):
            def chat(self, msgs, gen, tools=None):
                assert tools == [{"schema": "short"}]
                r = super().chat(msgs, gen)
                r["choices"][0]["message"] = {"tool_calls": ["call"]}
                return r
        ts = Runner(TS(), TF(), real, f"{d}/t", "m", 10 ** 6, retry_s=0)
        ts.begin({"type": "header", "identity_ref": "ref"})
        assert ts.phase([({"id": "short"}, 0)], 20000, 20000) == {"E": 1}
        tr = ts.final[("short", 0)]
        assert tr["result"]["pass"] and tr["tool_calls"] == ["call"] and tr["missing_e2"] == []
        one = mk("b", Fake())
        one.phase(todo, 20000, 20000)
        g = one.final[("long", 0)]
        for key in ("generated_token_ids", "content", "reasoning_content", "result", "outcome", "prompt_token_ids",
                    "n_generated_tokens", "seed", "stop_reason"):
            assert f[key] == g[key], key
        assert f["result"]["pass"] and f["content"] == "\n\nAnswer: C" and f["missing_e2"] == [], f["missing_e2"]
        seeds = [st["seed"] for st in r.state[("long", 0)].stages]
        assert len(seeds) == 2 and seeds[0] == R.item_seed("fake", "long") and seeds[0] != seeds[1]
        assert r.final[("unfin", 0)]["outcome"] == "U" and not r.final[("unfin", 0)]["result"]["pass"]
        assert r.force(todo) == 1 and r.force(todo) == 0
        assert r.state[("unfin", 0)].forced["result"]["pass"] and not r.final[("unfin", 0)]["result"]["pass"]

        small = mk("c", Fake(), seqmax=10000)                    # the context binds before C_max
        small.phase([({"id": "unfin"}, 0)], 8192, 20000)
        assert small.phase([({"id": "unfin"}, 0)], 20000, 20000) == {"U": 1}
        assert len(small.state[("unfin", 0)].gen) == 10000 - 2 - CTX_MARGIN

        p = mk("d", Fake())                                      # pilot: the detector must not stop anything
        p.phase(todo, 20000, 20000, passive=True)
        assert len(p.state[("loop", 0)].gen) == 20000 and p.final[("loop", 0)]["outcome"] == "L"
        pl = plan(list(p.final.values()), 100000, 198, 5)
        assert pl["c_op"] == 12288 and pl["outcomes"]["X"] == 1 and pl["n_budget"] == int(100000 // pl["mean_tokens"])

        class Wrong(Fake):
            def _r(self, *a):
                return super()._r(*a) | {"model": "other"}
        try:
            mk("e", Wrong()).phase(todo[:1], 100, 20000)
            raise SystemExit("identity mismatch not caught")
        except C.IdentityError:
            pass
    print("[staged] selftest PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("run")
    p.add_argument("suite")
    p.add_argument("--phase", choices=("pilot", "A", "B", "forced"), required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--expect-model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--c-op", type=int)
    p.add_argument("--n", type=int)
    p.add_argument("--samples", type=int, help="default: the suite's registered count")
    p = sp.add_parser("plan")
    p.add_argument("file")
    p.add_argument("--budget-mtok", type=float, required=True)
    p.add_argument("--n-planned", type=int, required=True)
    p.add_argument("--floor", type=int, default=0)
    sp.add_parser("selftest")
    a = ap.parse_args()
    return {"run": cmd_run, "plan": cmd_plan, "selftest": cmd_selftest}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
