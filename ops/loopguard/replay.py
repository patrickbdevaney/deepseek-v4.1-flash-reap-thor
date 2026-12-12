#!/usr/bin/env python3
"""Lever A1 offline replay: run the streaming loop detector over cached S10 L2 outputs (CPU only).

Reads the RAW <suite>.jsonl of an arm under ~/models/v41-work/eval_results/<arm dir> exactly like
ops/eval/l2_loops.py (items after the last header; files without a summary are skipped; pass/fail from the
.rescored.jsonl when it exists, e.g. kernelbench). Every S10 L2 suite ran thinking_mode=chat, so `content` is the
whole generation and the replay sees exactly what the live detector would see.

Row classes:
  loop      truncated (finish_reason length) and l2_loops.repetitive() (the registered loop definition)
  trunc     truncated, not repetitive
  fin_pass  finished on its own, scored pass
  fin_fail  finished on its own, scored fail (or pending)
A fire on fin_pass / fin_fail rows is a false positive (the row ended on its own); fin_pass fires are the harmful
ones. With greedy decoding, rows where the detector never fires are reproduced byte-identically through the proxy,
so only fired rows need a GPU re-run (ops/loopguard/gate.sh).

  .venv/bin/python -I ops/loopguard/replay.py --arm U312 [--set line_rep=5 ...] [--out docs/A1_REPLAY_U312.md]
  .venv/bin/python -I ops/loopguard/replay.py --arm U312 --sweep          # tuning grid (U312 ONLY, pre-registration)
  .venv/bin/python -I ops/loopguard/replay.py --arm U312g --frozen --fired-list $W/loopguard/fired_U312g.json
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import itertools
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ops.eval.l2_loops import repetitive  # noqa: E402  (registered loop definition, unchanged)
from ops.loopguard import detector as D  # noqa: E402

RES = os.path.expanduser("~/models/v41-work/eval_results")
ARMS = {"A192": "A192p.e2", "U312": "U312.l2", "FA206": "FA206.l2", "U312g": "U312g.l2"}
CODE_SUITES = ["gamedev.humanevalpack_rust", "gamedev.humanevalpack_cpp", "mlsys.kernelbench_l1",
               "quantum.qiskit_he", "quantum.qiskit_he_hard", "rtl.rtllm", "rtl.verilogeval_v2",
               "quant.financereasoning_pot", "chain.smartbugs_curated"]


def load(path):
    head, items, done = None, {}, False
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            t = r.get("type")
            if t == "header":
                head, items, done = r, {}, False
            elif t == "summary":
                done = True
            elif "id" in r and "finish_reason" in r:
                items[r["id"]] = r
    return head, items, done


def load_arm(arm_dir):
    data = {}
    for p in sorted(glob.glob(os.path.join(RES, arm_dir, "*.jsonl"))):
        s = os.path.basename(p)[:-6]
        if s.endswith(".rescored"):
            continue
        head, items, done = load(p)
        if not done or not items:
            continue
        rp = p[:-6] + ".rescored.jsonl"
        if os.path.exists(rp):
            _, ritems, rdone = load(rp)
            if rdone:
                for k, r in ritems.items():
                    if k in items and "result" in r:
                        items[k] = items[k] | {"result": r["result"]}
        data[s] = (head, items)
    return data


def row_class(r):
    if r.get("finish_reason") == "length":
        return "loop" if repetitive(r.get("content")) else "trunc"
    return "fin_pass" if (r.get("result") or {}).get("pass") else "fin_fail"


def _replay_suite(args):
    s, head, items, cfg = args
    rows = []
    for iid, r in items.items():
        txt = r.get("content") or ""
        cls = row_class(r)
        f = D.first_fire(txt, cfg)
        ntok = (r.get("usage") or {}).get("completion_tokens") or 0
        ratio = ntok / max(len(txt), 1)                  # token position estimate (char ratio)
        rows.append({"id": iid, "cls": cls, "pass": (r.get("result") or {}).get("pass"), "tokens": ntok,
                     "chars": len(txt), "fire": f.asdict() if f else None,
                     "fire_tok_est": int(round(f.at * ratio)) if f else None,
                     "cut_tok_est": int(round(f.cut * ratio)) if f else None})
    return s, {"max_tokens": head["gen"]["max_tokens"], "argv": head.get("argv"), "rows": rows}


def replay(data, cfg, suites=None, jobs=None):
    jobs = jobs or int(os.environ.get("LOOPGUARD_JOBS", "4"))
    work = [(s, h, it, cfg) for s, (h, it) in sorted(data.items()) if not suites or s in suites]
    work.sort(key=lambda w: -sum(len(r.get("content") or "") for r in w[2].values()))   # big suites first
    if jobs <= 1:
        res = map(_replay_suite, work)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs) as ex:
            res = list(ex.map(_replay_suite, work))
    return dict(sorted(res))


def summarize(rep):
    S = {}
    for s, d in rep.items():
        rows = d["rows"]
        c = {k: sum(1 for r in rows if r["cls"] == k) for k in ("loop", "trunc", "fin_pass", "fin_fail")}
        f = {k: sum(1 for r in rows if r["cls"] == k and r["fire"]) for k in c}
        fired = [r for r in rows if r["fire"]]
        pos = [r["fire_tok_est"] for r in fired]
        S[s] = {"n": len(rows), **{f"n_{k}": v for k, v in c.items()}, **{f"fire_{k}": v for k, v in f.items()},
                "fired": len(fired), "fire_tok_median": statistics.median(pos) if pos else None,
                "fire_tok_min": min(pos) if pos else None, "max_tokens": d["max_tokens"],
                "rules": dict(sorted(__import__("collections").Counter(r["fire"]["rule"] for r in fired).items()))}
    return S


def totals(S):
    keys = [k for k in next(iter(S.values())) if k.startswith(("n", "fire_", "fired")) and k not in ("fire_tok_median", "fire_tok_min")]
    return {k: sum(v[k] for v in S.values()) for k in keys}


def fp_rate(t):
    fin = t["n_fin_pass"] + t["n_fin_fail"]
    return (t["fire_fin_pass"] + t["fire_fin_fail"]) / fin if fin else 0.0


def table(S, title):
    L = [f"### {title}", "",
         "| suite | n | loop | trunc | fin pass | fin fail | FIRED | on loop | on trunc | on fin_pass (FP) | on fin_fail (FP) | rules | median fire tok (est) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, v in S.items():
        L.append(f"| {s} | {v['n']} | {v['n_loop']} | {v['n_trunc']} | {v['n_fin_pass']} | {v['n_fin_fail']} | "
                 f"**{v['fired']}** | {v['fire_loop']} | {v['fire_trunc']} | {v['fire_fin_pass']} | {v['fire_fin_fail']} | "
                 f"{' '.join(f'{k}:{n}' for k, n in v['rules'].items())} | {v['fire_tok_median']} |")
    t = totals(S)
    L.append(f"| **all** | {t['n']} | {t['n_loop']} | {t['n_trunc']} | {t['n_fin_pass']} | {t['n_fin_fail']} | "
             f"**{t['fired']}** | {t['fire_loop']} | {t['fire_trunc']} | {t['fire_fin_pass']} | {t['fire_fin_fail']} | | |")
    L += ["", f"Recall on loop rows: {t['fire_loop']}/{t['n_loop']}; false-positive rate on self-finished rows: "
          f"{t['fire_fin_pass'] + t['fire_fin_fail']}/{t['n_fin_pass'] + t['n_fin_fail']} = {fp_rate(t):.4f} "
          f"(harmful, on passing rows: {t['fire_fin_pass']}).", ""]
    return L


def cfg_from(args):
    cfg = D.FROZEN if args.frozen else D.DEFAULT
    kv = {}
    for x in args.set or []:
        k, v = x.split("=", 1)
        t = type(getattr(cfg, k))
        kv[k] = (v.lower() in ("1", "true", "yes")) if t is bool else t(v)
    return dataclasses.replace(cfg, **kv)


def sweep(data):
    grid = {"line_rep": [4, 5, 6], "window": [3000, 5000], "line_minlen": [12, 20],
            "ngram_max_distinct": [0.25, 0.35]}
    res = []
    for vals in itertools.product(*grid.values()):
        kv = dict(zip(grid, vals))
        cfg = dataclasses.replace(D.DEFAULT, **kv)
        S = summarize(replay(data, cfg))
        t = totals(S)
        ru = S.get("gamedev.humanevalpack_rust", {})
        res.append({**kv, "rust_loop": f"{ru.get('fire_loop')}/{ru.get('n_loop')}",
                    "rust_fp": f"{ru.get('fire_fin_pass')}+{ru.get('fire_fin_fail')}", "fire_loop": t["fire_loop"], "n_loop": t["n_loop"], "fire_trunc": t["fire_trunc"],
                    "fp_pass": t["fire_fin_pass"], "fp_fail": t["fire_fin_fail"], "fp_rate": round(fp_rate(t), 4)})
        print(json.dumps(res[-1]), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--frozen", action="store_true", help="use detector.FROZEN (registered config)")
    ap.add_argument("--set", action="append", help="override a Config field, e.g. line_rep=5")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--suites", default=None, help="comma list (default: all completed suites)")
    ap.add_argument("--out", default=None, help="markdown report")
    ap.add_argument("--json", default=None, help="per-row JSON (fire offsets, classes)")
    ap.add_argument("--fired-list", default=None, help="JSON {suite: [ids]} of fired rows (gate.sh input)")
    a = ap.parse_args()
    data = load_arm(ARMS[a.arm])
    suites = a.suites.split(",") if a.suites else None
    if a.sweep:
        if a.arm == "U312g":
            raise SystemExit("refusing to tune on U312g: the registered gate arm (tune on U312 only)")
        sweep({k: v for k, v in data.items() if not suites or k in suites})
        return
    cfg = cfg_from(a)
    rep = replay(data, cfg, suites)
    S = summarize(rep)
    t = totals(S)
    print(json.dumps({"arm": a.arm, "config": cfg.asdict(), "totals": t, "fp_rate": round(fp_rate(t), 4)}, indent=1))
    for s, v in S.items():
        print(f"{s:34s} n={v['n']:3d} loop={v['n_loop']:3d} fired={v['fired']:3d} on_loop={v['fire_loop']:3d} "
              f"on_trunc={v['fire_trunc']:3d} FP_pass={v['fire_fin_pass']:2d} FP_fail={v['fire_fin_fail']:2d} "
              f"med_tok={v['fire_tok_median']}")
    if a.out:
        L = [f"# A1 loop-detector replay: arm {a.arm}", "",
             f"Generated by `ops/loopguard/replay.py --arm {a.arm}{' --frozen' if a.frozen else ''}`. Detector config: "
             f"`{json.dumps(cfg.asdict())}`.", "",
             "Classes: loop = truncated + l2_loops.repetitive (registered loop definition); trunc = truncated, not "
             "repetitive; fin_pass/fin_fail = finished on its own. Fire token = char-offset estimate "
             "(fire char x completion_tokens / content chars).", ""]
        L += table(S, f"{a.arm}: all completed suites")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("\n".join(L))
        print("wrote", a.out)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"arm": a.arm, "config": cfg.asdict(), "summary": S, "rows": rep}, indent=0))
    if a.fired_list:
        fl = {s: [r["id"] for r in d["rows"] if r["fire"]] for s, d in rep.items()}
        Path(a.fired_list).parent.mkdir(parents=True, exist_ok=True)
        Path(a.fired_list).write_text(json.dumps({"arm": a.arm, "config": cfg.asdict(), "fired": fl}, indent=1))
        print("wrote", a.fired_list)


if __name__ == "__main__":
    main()
