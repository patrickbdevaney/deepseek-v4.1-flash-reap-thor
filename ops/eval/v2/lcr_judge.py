#!/usr/bin/env python3
"""AA-LCR judge (PROTOCOL_V2 suite 10 and section 5): a pinned local model on a worker, with the card's v1.1 prompts.

    lcr_judge.py judge RESULTS.jsonl --url U --expect-model M --out F.jsonl
    lcr_judge.py sheet RESULTS.jsonl --out SHEET.jsonl       # 50 items to label by hand ("label": true/false), no verdicts
    lcr_judge.py agree SHEET.jsonl F.jsonl                   # registered: >= 95% agreement on the 50 hand labels
    lcr_judge.py selftest

Registered (section 5): "It is a pinned open model on the 3090 workers ... It is not U312 ... the judge must agree >=95%
with hand labels on 50 AA-LCR items". Choices fixed before any eval data: the judge runs greedy, up to 8,192 tokens; a
reply without exactly one verdict is asked once more at seed 1 and then listed as "no verdict" (counted wrong, and as a
disagreement). Only outcome E is judged: L and U are wrong by section 3.3, X is excluded. The sheet takes the first 50
E items in the suite's order with an answer.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

W = Path.home() / "models/v41-work/eval_v2"
CARD = W / "ref/aa_lcr/README.9a77ef56b717057ade24ceab4d273712a0b4f19e.md"
CARD_SHA = "a07bb0e510eebe33be1290770efe29981374544212f897e68b753a62ca6aeb16"
CSV = W / "data/aa_lcr/hf/AA-LCR_Dataset.csv"
N_HAND, BAR, MAX_TOKENS = 50, 0.95, 8192


def prompts(card=CARD):
    raw = Path(card).read_bytes()
    if hashlib.sha256(raw).hexdigest() != CARD_SHA:
        raise SystemExit("AA-LCR card hash mismatch")
    t = raw.decode().split("<details>")[0]
    get = lambda h: re.search(re.escape(h) + r"\n\n```\n(.*?)\n```", t, re.S).group(1)  # noqa: E731
    return get("System prompt:"), get("User prompt:")


def fill(user, question, gold, answer) -> str:
    vals = {"question": question, "official_answer": gold, "candidate_answer": answer}
    return re.sub(r"\{(question|official_answer|candidate_answer)\}", lambda m: vals[m[1]], user)   # one pass: no re-fill


def verdict(reply: str) -> bool | None:
    t = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S)
    got = set(re.findall(r'"?verdict"?\s*:\s*"?(CORRECT|INCORRECT)\b', t, re.I)) or set(re.findall(r"\b(CORRECT|INCORRECT)\b", t))
    got = {g.upper() for g in got}
    return got == {"CORRECT"} if len(got) == 1 else None


def questions() -> dict:
    with open(CSV, newline="", encoding="utf-8") as f:
        return {f"{int(r['question_id']):03d}": r["question"] for r in csv.DictReader(f)}


def items_of(path) -> dict:
    last = {}
    for r in map(json.loads, open(path)):
        if r.get("type") == "item":
            last[r["item_id"]] = r
    return last


def chat(url, body, timeout=1800) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def cmd_judge(a, post=chat, ident=None):
    if not ident:
        with urllib.request.urlopen(a.url.rstrip("/") + "/v1/models", timeout=30) as r:
            ident = [m["id"] for m in json.loads(r.read())["data"]]
    if ident != [a.expect_model] or re.search(r"u312|deepseek-v4\.1", a.expect_model, re.I):
        raise SystemExit(f"judge identity: served {ident}, expected {a.expect_model!r} (and never U312)")
    (sysp, userp), qs, out = prompts(), questions(), Path(a.out)
    done = {r["item_id"] for r in map(json.loads, open(out))} if out.exists() else set()
    with open(out, "a") as f:
        for i, it in items_of(a.results).items():
            if i in done or it["outcome"] == "X":
                continue
            rec = {"item_id": i, "outcome": it["outcome"], "pass": False, "verdict": None, "replies": []}
            if it["outcome"] == "E" and it["result"]["answer"]:
                msgs = [{"role": "system", "content": sysp},
                        {"role": "user", "content": fill(userp, qs[i], it["result"]["gold"], it["result"]["answer"])}]
                for seed in (0, 1):
                    r = post(a.url, {"model": a.expect_model, "messages": msgs, "max_tokens": MAX_TOKENS,
                                     "temperature": 0.0 if seed == 0 else 1.0, "seed": seed})
                    if r.get("model") != a.expect_model:
                        raise SystemExit(f"judge identity changed: {r.get('model')!r}")
                    rec["replies"].append(r["choices"][0]["message"].get("content") or "")
                    rec["verdict"] = verdict(rec["replies"][-1])
                    if rec["verdict"] is not None:
                        break
                rec["pass"] = bool(rec["verdict"])
            f.write(json.dumps(rec | {"judge": a.expect_model}, ensure_ascii=False) + "\n")
            f.flush()


def cmd_sheet(a):
    qs, n = questions(), 0
    with open(a.out, "x") as f:
        for i, it in items_of(a.results).items():
            if it["outcome"] == "E" and it["result"]["answer"] and n < N_HAND:
                n += 1
                f.write(json.dumps({"item_id": i, "question": qs[i], "gold": it["result"]["gold"],
                                    "answer": it["result"]["answer"], "label": None}, ensure_ascii=False) + "\n")
    print(f"{n} items to label")


def agree(sheet, judged) -> dict:
    v = {r["item_id"]: r["verdict"] for r in judged}
    lab = [r for r in sheet if r["label"] is not None]
    bad = [r["item_id"] for r in lab if v.get(r["item_id"]) != r["label"]]
    rate = 1 - len(bad) / len(lab) if lab else 0.0
    return {"n": len(lab), "agreement": rate, "disagree": bad, "PASS": len(lab) == N_HAND and rate >= BAR}


def cmd_selftest():
    import tempfile
    s, u = prompts()
    assert s.startswith("Decide whether") and s.endswith("answer is given.")
    assert u.startswith("Assess") and u.endswith("Reply as JSON, with a verdict of CORRECT or INCORRECT.")
    f = fill(u, "q {official_answer}", "G\\1", "a {question}")
    assert "START QUESTION q {official_answer}\n" in f and "OFFICIAL ANSWER: G\\1\n" in f and "\na {question}\n" in f
    for t, want in [('{"verdict": "CORRECT"}', True), ('```json\n{"verdict":"INCORRECT"}\n```', False), ("INCORRECT", False),
                    ("<think>CORRECT?</think>INCORRECT", False), ("CORRECT or INCORRECT", None), ("", None),
                    ('It is CORRECT to say no. {"verdict": "INCORRECT"}', False), ("incorrectly", None)]:
        assert verdict(t) is want, t
    qs = questions()
    assert len(qs) == 100
    with tempfile.TemporaryDirectory() as d:
        mk = lambda i, o, ans: {"type": "item", "item_id": i, "outcome": o, "result": {"answer": ans, "gold": "g"}}  # noqa: E731
        rows = [mk("001", "E", "good"), mk("002", "E", "bad"), mk("003", "E", "mute"), mk("004", "L", "good"),
                mk("005", "X", ""), mk("006", "E", "")]
        Path(d, "r").write_text("\n".join(map(json.dumps, rows)) + "\n")

        def post(_u, b):
            t = b["messages"][1]["content"]
            rep = "CORRECT" if "\ngood\n" in t else "INCORRECT" if "\nbad\n" in t else "hmm"
            return {"model": "j", "choices": [{"message": {"content": rep}}]}
        a = argparse.Namespace(results=f"{d}/r", url="", expect_model="j", out=f"{d}/o")
        cmd_judge(a, post, ["j"])
        cmd_judge(a, post, ["j"])           # resumes: nothing twice
        got = {r["item_id"]: (r["pass"], r["verdict"], len(r["replies"])) for r in map(json.loads, open(f"{d}/o"))}
        assert got == {"001": (True, True, 1), "002": (False, False, 1), "003": (False, None, 2), "004": (False, None, 0),
                       "006": (False, None, 0)}, got
        assert len(open(f"{d}/o").readlines()) == 5
    sh = [{"item_id": str(i), "label": True} for i in range(50)]
    jd = lambda k: [{"item_id": str(i), "verdict": i >= k} for i in range(50)]  # noqa: E731
    assert agree(sh, jd(2))["PASS"] and not agree(sh, jd(3))["PASS"] and not agree(sh[:49], jd(0))["PASS"]
    print("[lcr_judge] selftest PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("judge")
    p.add_argument("results")
    for x in ("--url", "--expect-model", "--out"):
        p.add_argument(x, required=True)
    p = sp.add_parser("sheet")
    p.add_argument("results")
    p.add_argument("--out", required=True)
    p = sp.add_parser("agree")
    p.add_argument("sheet")
    p.add_argument("judged")
    sp.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "agree":
        R = lambda p: [json.loads(x) for x in open(p)]  # noqa: E731
        print(json.dumps(agree(R(a.sheet), R(a.judged)), indent=1))
    else:
        {"judge": cmd_judge, "sheet": cmd_sheet}[a.cmd](a) if a.cmd != "selftest" else cmd_selftest()
