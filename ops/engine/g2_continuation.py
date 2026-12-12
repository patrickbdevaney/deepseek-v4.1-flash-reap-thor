#!/usr/bin/env python3
"""Engine gate G2 (docs/eval/PROTOCOL_V2.md §3.1; draft text docs/engine/ENGINE_FINISH_GATES.md): raw-token
continuation is exact. A greedy generation split at SPLIT=2,048 tokens and resumed from prompt ids + partial ids via
POST /v1/completions with "prompt": [ids...] (patch ops/engine/g2.patch) must be token-identical to the unsplit run.

Prompts: held-in rows of the s03 calibration corpus ($W/corpus, heldout == false, text buckets, no images), seeded
draw (seed 20261206), the first PROMPT_LEN=1,024 tokens of the row (starts with BOS 0). Raw continuation of text, no
chat template. An item is eligible if its unsplit run produced > SPLIT tokens with no EOS inside the first SPLIT.
Candidates are tried in draw order until N=10 are eligible (at most 24 tried).

  g2_continuation.py run  --arm c1   --url U --expect-model M --out $W/engine_core/g2_c1.json
        full (max_tokens SPLIT+CONT) -> partial (max_tokens SPLIT) -> continuation (max_tokens CONT), each phase over
        all items before the next, so a continuation resumes after other sessions ran (session cache C1 on: the
        eval's serving config).
  g2_continuation.py run  --arm cold --ref $W/engine_core/g2_c1.json --url U --expect-model M --out .../g2_cold.json
        server started with V41_C1=0: continuation only, from the reference prompt + full[:SPLIT] -> a cold
        re-prefill of the split point (the path a continuation takes after the snapshot is evicted).
  g2_continuation.py combine OUT A.json B.json      PASS iff every arm PASSes
  g2_continuation.py selftest                       CPU: item draw + request/compare logic against a fake server
Stdlib + numpy only. Run with .venv/bin/python -I.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

W = Path(os.environ.get("V41_WORK", str(Path.home() / "models/v41-work")))
ENG = Path(os.environ.get("V41_G2_ENG", str(Path.home() / "v41-s5/cuda")))   # engine tree whose v41_server is recorded
SPLIT, CONT, PROMPT_LEN, N_ITEMS, MAX_CAND, SEED = 2048, 1024, 1024, 10, 24, 20261206
BUCKETS = ("code", "agentic", "math", "general", "science", "multilingual")
BOS, EOS, VOCAB, IMAGE_TOK = 0, 1, 129280, 129264


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def log(*a):
    print(f"[g2] {now()}", *a, flush=True)


def candidates(corpus: Path = W / "corpus") -> list[dict]:
    """Seeded, bucket-interleaved draw of held-in text rows; deterministic for a fixed corpus."""
    import numpy as np
    rows = [json.loads(l) for l in open(corpus / "rows.jsonl")]
    tok = np.load(corpus / "tokens.npy", mmap_mode="r")
    rng = np.random.default_rng(SEED)
    per = {}
    for b in BUCKETS:
        c = [r for r in rows if r["bucket"] == b and not r.get("heldout") and not r.get("images")
             and r["length"] >= PROMPT_LEN]
        if not c:
            raise SystemExit(f"STOP: no held-in text row in bucket {b}")
        per[b] = [c[i] for i in rng.permutation(len(c))]
    out, k = [], 0
    while len(out) < MAX_CAND:
        for b in BUCKETS:
            if k < len(per[b]) and len(out) < MAX_CAND:
                r = per[b][k]
                ids = [int(x) for x in tok[r["offset"]:r["offset"] + PROMPT_LEN]]
                if ids[0] != BOS:
                    ids = [BOS] + ids[:-1]
                if any(t == IMAGE_TOK or t < 0 or t >= VOCAB for t in ids):
                    continue
                out.append({"row": r["row"], "bucket": b, "prompt_ids": ids,
                            "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()})
        k += 1
        if all(k >= len(per[b]) for b in BUCKETS):
            break
    return out


class Client:
    def __init__(self, url: str, timeout: float = 3600):
        self.url, self.timeout = url.rstrip("/"), timeout

    def get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=60) as r:
            return json.loads(r.read())

    def complete(self, ids: list[int], max_tokens: int) -> dict:
        body = json.dumps({"prompt": ids, "max_tokens": max_tokens, "temperature": 0, "return_ids": True}).encode()
        req = urllib.request.Request(self.url + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            d = json.loads(r.read())
        if d.get("prompt_ids") != ids:   # the raw-ids path must take the ids verbatim (no BOS added, no text round trip)
            raise RuntimeError(f"server did not take prompt ids verbatim (sent {len(ids)}, got "
                               f"{len(d.get('prompt_ids') or [])}); is the g2 patch built?")
        return {"ids": d["completion_ids"], "timings": d.get("timings", {})}


def first_diff(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def identity(cl: Client, expect_model: str) -> dict:
    h = cl.get("/health")
    if h.get("model") != expect_model:
        raise SystemExit(f"STOP: served identity mismatch: /health model {h.get('model')!r} != {expect_model!r}")
    return {"health": h, "models": cl.get("/v1/models")}


def engine_info() -> dict:
    b = ENG / "build/v41_server"
    sh = hashlib.sha256(b.read_bytes()).hexdigest() if b.is_file() else None
    rev = subprocess.run(["git", "-C", str(ENG), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    br = subprocess.run(["git", "-C", str(ENG), "branch", "--show-current"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ENG), "status", "--short", "--", "."], capture_output=True, text=True).stdout.strip()
    return {"v41_server_sha256": sh, "git_head": rev, "branch": br, "dirty": dirty.splitlines()}


def run_c1(cl: Client, cands: list[dict]) -> list[dict]:
    items = []
    for c in cands:                                  # phase 1: unsplit runs, until N eligible
        if len(items) == N_ITEMS:
            break
        t0 = time.time()
        f = cl.complete(c["prompt_ids"], SPLIT + CONT)
        ids = f["ids"]
        ok = len(ids) > SPLIT and EOS not in ids[:SPLIT]
        log(f"full row {c['row']} ({c['bucket']}): {len(ids)} tok, eos={ids[-1:] == [EOS]}, {time.time() - t0:.0f} s,"
            f" {'eligible' if ok else 'NOT eligible'}")
        if ok:
            items.append({**c, "full_ids": ids, "full_timings": f["timings"]})
    if len(items) < N_ITEMS:
        raise SystemExit(f"STOP: only {len(items)} eligible items in {MAX_CAND} candidates")
    for it in items:                                 # phase 2: split runs
        p = cl.complete(it["prompt_ids"], SPLIT)
        it["partial_ids"], it["partial_timings"] = p["ids"], p["timings"]
        it["partial_first_diff"] = first_diff(p["ids"], it["full_ids"][:SPLIT])
        log(f"partial row {it['row']}: {len(p['ids'])} tok, first diff vs full[:{SPLIT}] = {it['partial_first_diff']}")
    for it in items:                                 # phase 3: continuations from prompt ids + partial ids
        c = cl.complete(it["prompt_ids"] + it["partial_ids"], CONT)
        cont_ok(it, c)
    return items


def cont_ok(it: dict, c: dict):
    want = it["full_ids"][SPLIT:]
    it["cont_ids"], it["cont_timings"] = c["ids"], c["timings"]
    it["cont_first_diff"] = first_diff(c["ids"], want)
    it["identical"] = (it.get("partial_first_diff") is None and it["cont_first_diff"] is None)
    log(f"cont row {it['row']}: {len(c['ids'])} tok (want {len(want)}), prefill_ms "
        f"{c['timings'].get('prefill_ms')}, first diff {it['cont_first_diff']} -> {'IDENTICAL' if it['identical'] else 'DIFFERS'}")


def run_cold(cl: Client, ref: dict) -> list[dict]:
    items = []
    for r in ref["items"]:
        it = {k: r[k] for k in ("row", "bucket", "prompt_ids", "prompt_sha256", "full_ids")}
        it["partial_first_diff"] = None              # the split point is the reference's own full[:SPLIT]
        c = cl.complete(it["prompt_ids"] + it["full_ids"][:SPLIT], CONT)
        cont_ok(it, c)
        items.append(it)
    return items


def verdict(arm: str, items: list[dict], ident: dict, t0: float) -> dict:
    n_id = sum(bool(i["identical"]) for i in items)
    return {"gate": "G2 raw-token continuation", "arm": arm, "split": SPLIT, "cont": CONT, "prompt_len": PROMPT_LEN,
            "seed": SEED, "n_items": len(items), "identical": n_id,
            "pass": len(items) == N_ITEMS and n_id == N_ITEMS,
            "criterion": f"{N_ITEMS}/{N_ITEMS} greedy items token-identical to the unsplit run",
            "served": ident, "engine": engine_info(), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t0)),
            "ended": now(), "items": items}


def cmd_run(a):
    t0 = time.time()
    cl = Client(a.url)
    ident = identity(cl, a.expect_model)
    if a.arm == "c1":
        items = run_c1(cl, candidates())
    else:
        if not a.ref or not Path(a.ref).is_file():
            raise SystemExit(f"STOP: cold arm needs --ref (the c1 arm JSON): {a.ref}")
        ref = json.load(open(a.ref))
        if len(ref.get("items", [])) != N_ITEMS:
            raise SystemExit(f"STOP: reference {a.ref} has {len(ref.get('items', []))} items, want {N_ITEMS}")
        items = run_cold(cl, ref)
    identity(cl, a.expect_model)                     # same server answered throughout
    v = verdict(a.arm, items, ident, t0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(a.out).with_suffix(".tmp")
    tmp.write_text(json.dumps(v))
    tmp.replace(a.out)
    log(f"arm {a.arm}: {v['identical']}/{v['n_items']} identical -> {'PASS' if v['pass'] else 'FAIL'} ({a.out})")
    return 0 if v["pass"] else 1


def cmd_combine(a):
    arms = []
    for p in a.arms:
        if not Path(p).is_file():
            arms.append({"file": p, "pass": False, "missing": True})
            continue
        d = json.load(open(p))
        arms.append({"file": p, "arm": d["arm"], "identical": d["identical"], "n_items": d["n_items"], "pass": d["pass"],
                     "engine": d["engine"], "served_model": d["served"]["health"].get("model")})
    ok = all(x["pass"] for x in arms)
    out = {"gate": "G2 raw-token continuation", "verdict": "PASS" if ok else "FAIL", "arms": arms, "time": now()}
    Path(a.out).write_text(json.dumps(out, indent=1))
    log(f"G2 {out['verdict']}: " + ", ".join(f"{x.get('arm', x['file'])} {x.get('identical')}/{x.get('n_items')}" for x in arms))
    return 0 if ok else 1


def cmd_selftest(_a):
    """CPU only: candidate draw is deterministic and well-formed; the compare logic catches a planted divergence."""
    import random
    c1, c2 = candidates(), candidates()
    assert [c["prompt_sha256"] for c in c1] == [c["prompt_sha256"] for c in c2], "draw not deterministic"
    assert len(c1) >= N_ITEMS and all(len(c["prompt_ids"]) == PROMPT_LEN and c["prompt_ids"][0] == BOS for c in c1)
    assert len({c["prompt_sha256"] for c in c1}) == len(c1), "duplicate prompts"

    class Fake(Client):                               # deterministic 'greedy' continuation: f(prefix) per position
        def __init__(self, bad=None):
            self.bad = bad

        def get(self, path):
            return {"model": "fake"}

        def complete(self, ids, max_tokens):
            out, ctx = [], list(ids)
            for _ in range(max_tokens):
                t = 2 + (hash(tuple(ctx[-4:])) % 1000)
                if self.bad and len(ctx) == self.bad:
                    t += 1
                out.append(t); ctx.append(t)
                if random.Random(len(ctx) * 7919 + ids[1]).random() < 0.0001:
                    out.append(EOS); break
            return {"ids": out, "timings": {}}

    items = run_c1(Fake(), c1)
    assert len(items) == N_ITEMS and all(i["identical"] for i in items), "exact fake should pass"
    bad = run_cold(Fake(bad=PROMPT_LEN + SPLIT + 5), {"items": items})
    assert not any(i["identical"] for i in bad) and all(i["cont_first_diff"] == 5 for i in bad), "planted diff missed"
    assert first_diff([1, 2], [1, 2]) is None and first_diff([1, 2], [1, 2, 3]) == 2 and first_diff([1, 3], [1, 2]) == 1
    print(f"[g2] selftest OK: {len(c1)} candidates, rows {[c['row'] for c in c1[:N_ITEMS]]}, buckets "
          f"{[c['bucket'] for c in c1[:N_ITEMS]]}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--arm", choices=("c1", "cold"), required=True)
    r.add_argument("--url", required=True)
    r.add_argument("--expect-model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--ref")
    c = sp.add_parser("combine")
    c.add_argument("out")
    c.add_argument("arms", nargs="+")
    sp.add_parser("selftest")
    a = ap.parse_args()
    return {"run": cmd_run, "combine": cmd_combine, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
