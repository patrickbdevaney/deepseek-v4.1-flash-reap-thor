#!/usr/bin/env python3
"""E-phase eval driver: run a named suite against an OpenAI-compatible server (cuda/build/v41_server).

    run.py list                                        # suite table (bucket, n, licence, verifier, needs, est. minutes)
    run.py fetch <suite|bucket:<b>|all> [--full]       # data into $V41_WORK/eval_data/<suite> (network, small files)
    run.py dry-run <suite|...>                         # CPU: stub model returns gold / wrong answers on 3 items
    run.py run <suite|...> --url URL --expect-model ID [--n N] [--tag MASK]
    run.py rescore <results.jsonl>                     # re-score pending items offline (heavy verifiers: server down)
    run.py compare <a.jsonl> <b.jsonl>                 # paired: same items/config -> pass-rate diff + exact McNemar

Every results file starts with a header recording the served identity (/v1/models + /health, asserted against
--expect-model at start, on every response and again at the end), the pinned generation config, the harness
version, the data revision and the exact item ids. `compare` refuses to pair files whose suite, harness version,
generation config, item ids or server seqmax differ (memory notes: eval-orphaned-server-trap,
eval-pin-generation-config, eval-seqmax-perturbs-greedy-output).

The model server is never started here. Run the driver detached (setsid nohup ... &) for real runs.
"""
from __future__ import annotations

import argparse
import hashlib
import dataclasses
import json
import math
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ops.eval import common as C  # noqa: E402
from ops.eval.suites import load_all, pending  # noqa: E402


def resolve(spec: str) -> list:
    reg = load_all()
    out = []
    for s in spec.split(","):
        if s == "all":
            out += list(reg.values())
        elif s.startswith("bucket:"):
            b = s.split(":", 1)[1]
            out += [x for x in reg.values() if x.bucket == b]
        elif s in reg:
            out.append(reg[s])
        else:
            raise SystemExit(f"unknown suite {s!r}; known: {', '.join(sorted(reg))}")
    return out


def ids_hash(items) -> str:
    return hashlib.sha256("\n".join(i["id"] for i in items).encode()).hexdigest()


# ----------------------------------------------------------------------------- list / fetch
def cmd_list(a):
    rows = []
    for s in sorted(load_all().values(), key=lambda x: (x.bucket, x.name)):
        n_all = None
        if s.fetched() or s.custom:
            try:
                n_all = len(s.load())
            except Exception:
                n_all = None
        n = s.n or n_all or 0
        rows.append({"suite": s.name, "bucket": s.bucket, "n": n, "n_all": n_all, "licence": s.licence,
                     "eval_only": s.eval_only, "verifier": s.verifier, "needs": s.needs, "missing": s.missing(),
                     "heavy": s.heavy, "gen": s.gen.asdict(), "est_min": s.est_minutes(n), "fetched": s.fetched()})
    if a.json:
        print(json.dumps(rows, indent=1))
        return
    for r in rows:
        print(f"{r['suite']:32s} {r['bucket']:12s} n={r['n']:>4}/{r['n_all'] if r['n_all'] is not None else '?':<5} "
              f"~{r['est_min']:>5.1f} min  fetched={'y' if r['fetched'] else 'n'}  "
              f"{'HEAVY ' if r['heavy'] else ''}{'missing=' + ','.join(r['missing']) if r['missing'] else ''}")


def cmd_fetch(a):
    for s in resolve(a.suite):
        t0 = time.time()
        try:
            if s.name == "chain.soleval":
                s.fetch(full=a.full)
            else:
                s.fetch()
            print(f"[fetch] {s.name}: ok ({time.time() - t0:.0f}s) {json.dumps(s.fetch_meta())[:200]}", flush=True)
        except Exception as e:
            print(f"[fetch] {s.name}: FAILED {type(e).__name__}: {e}", flush=True)


# ----------------------------------------------------------------------------- core loop
def score_item(s, it, msg, finish):
    can, why = s.can_score()
    if not can and not s.heavy:
        return pending(why)
    try:
        return s.score_msg(it, msg, finish)       # heavy suites decide per item (cheap pre-checks still run)
    except Exception as e:
        return {"pass": None, "score": None, "pending": f"scorer error {type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-1500:]}


def summarize(s, recs: list[dict], t0: float) -> dict:
    scored = [r for r in recs if r["result"].get("pass") is not None]
    k = sum(1 for r in scored if r["result"]["pass"])
    sc = [r["result"]["score"] for r in scored if r["result"].get("score") is not None]
    toks = [(r.get("usage") or {}).get("completion_tokens") or 0 for r in recs]
    return {"type": "summary", "suite": s.name, "n": len(recs), "n_scored": len(scored), "n_pending": len(recs) - len(scored),
            "n_pass": k, "pass_rate": round(k / len(scored), 4) if scored else None, "pass_ci95": C.wilson(k, len(scored)),
            "mean_score": round(sum(sc) / len(sc), 4) if sc else None,
            "n_truncated": sum(1 for r in recs if r.get("finish_reason") == "length"
                               or ((r.get("usage") or {}).get("completion_tokens") or 0) >= ((r.get("gen") or {}).get("max_tokens") or 1 << 30)),
            "mean_completion_tokens": round(sum(toks) / len(toks), 1) if toks else 0,
            "pending_reasons": sorted({r["result"]["pending"] for r in recs if r["result"].get("pending")})[:10],
            "wall_s": round(time.time() - t0, 1), "at": C.now()}


def run_suite(s, server, a, out: Path, dry: bool = False):
    t0 = time.time()
    if not s.fetched():
        raise SystemExit(f"{s.name}: data not fetched (run.py fetch {s.name})")
    ident = server.assert_identity(a.expect_model)
    items = s.select(a.n if a.n is not None else None) if not s.custom else s.load()
    ov = json.loads(a.gen_override) if getattr(a, "gen_override", None) else {}
    base_gen = dataclasses.replace(s.gen, **ov) if ov else s.gen
    gen_for = (lambda it: dataclasses.replace(s.gen_for(it), **ov)) if ov else s.gen_for
    head = {"type": "header", "suite": s.name, "card": s.card(), "harness_version": C.HARNESS_VERSION,
            "expected_model": a.expect_model, "identity_start": ident, "seqmax": (ident.get("health") or {}).get("seqmax"),
            "tag": a.tag, "url": getattr(server, "url", "stub"), "gen": base_gen.asdict(), "data": s.fetch_meta(),
            "item_ids_sha256": ids_hash(items), "n_items": len(items), "mem_state": C.mem_state(), "argv": sys.argv,
            "started": C.now(), "dry_run": dry}
    done = set()
    if out.exists() and not dry:                                     # resume: same header fields required
        h0, prev, _ = C.read_results(out)
        for key in ("suite", "harness_version", "item_ids_sha256", "expected_model", "gen"):
            if h0 and h0.get(key) != head[key]:
                raise SystemExit(f"{out} exists with different {key}: refuse to append (use a new --out)")
        done = {r["id"] for r in prev}
    w = C.ResultWriter(out)
    if not done:
        w.write(head)
    recs = []
    if s.custom:                                                      # guard.toolfmt
        checks = s.run_live(server.url) if not dry else s.parse("[PASS] dry toolfmt check\n[FAIL] dry negative  x\n")
        for c in checks:
            rec = {"type": "item", "id": c["id"], "result": c, "served_model": a.expect_model}
            w.write(rec)
            recs.append(rec)
    for i, it in enumerate(items):
        if s.custom or it["id"] in done:
            continue
        gen = gen_for(it)
        msgs = s.messages(it)
        try:
            r = server.chat(msgs, gen, tools=s.tools_schema(it))
        except Exception as e:
            rec = {"type": "item", "id": it["id"], "error": f"{type(e).__name__}: {e}", "result": pending("request failed")}
            w.write(rec)
            recs.append(rec)
            continue
        if r.get("model") != a.expect_model:
            w.write({"type": "abort", "why": f"response model {r.get('model')!r} != {a.expect_model!r}", "at": C.now()})
            raise C.IdentityError(f"response model {r.get('model')!r} != expected {a.expect_model!r} at item {it['id']}")
        ch = r["choices"][0]
        msg = ch.get("message", {})
        fr_server = ch.get("finish_reason")
        ntok = (r.get("usage") or {}).get("completion_tokens") or 0
        fr = "length" if ntok >= gen.max_tokens else fr_server   # v41_server always reports "stop" (server.cpp)
        res = score_item(s, it, msg, fr)
        rec = {"type": "item", "id": it["id"], "served_model": r.get("model"), "gen": gen.asdict(),
               "finish_reason": fr, "finish_reason_server": fr_server, "usage": r.get("usage"), "latency_s": r.get("_latency_s"),
               "content": msg.get("content"), "tool_calls": msg.get("tool_calls"),
               "reasoning_chars": len(msg.get("reasoning_content") or ""),
               "reasoning_head": (msg.get("reasoning_content") or "")[:1500], "result": res}
        w.write(rec)
        recs.append(rec)
        p = res.get("pass")
        print(f"[{s.name}] {i + 1}/{len(items)} {it['id']}: {'PASS' if p else 'pend' if p is None else 'fail'} "
              f"({rec['usage'] and rec['usage'].get('completion_tokens')} tok, {rec['latency_s']}s)", flush=True)
    ident_end = server.identity()
    if ident_end["model_ids"] != ident["model_ids"] or (ident_end.get("health") or {}).get("seqmax") != head["seqmax"]:
        w.write({"type": "abort", "why": f"identity changed during run: {ident_end}", "at": C.now()})
        raise C.IdentityError(f"identity changed during run: start {ident} end {ident_end}")
    if done:
        _, recs, _ = C.read_results(out)
    summ = summarize(s, recs, t0) | {"identity_end": ident_end}
    w.write(summ)
    w.close()
    return summ


# ----------------------------------------------------------------------------- run / dry-run / rescore / compare
def cmd_run(a):
    server = C.Server(a.url, timeout=a.timeout)
    for s in resolve(a.suite):
        out = Path(a.out) if a.out else C.RESULTS / (a.tag or "untagged") / f"{s.name}.jsonl"
        summ = run_suite(s, server, a, out)
        print(json.dumps(summ), flush=True)


def cmd_dry(a):
    """Validate loader + prompt + extraction + scorer per suite on 3 items with a stub model (gold and wrong)."""
    report = []
    for s in resolve(a.suite):
        line = {"suite": s.name}
        try:
            if not s.fetched():
                line.update(status="NO-DATA", why="not fetched")
                report.append(line)
                print(json.dumps(line), flush=True)
                continue
            items = s.select(a.items if a.items else 0, include_broken=not a.items) if not s.custom else s.load()
            for it in items if not s.custom else []:
                s.messages(it)                                     # prompt builders must work on real items
            checks, bad, pend = s.selftest(items) if not s.custom else [], [], []
            stub = C.StubServer()
            broken = {}
            for it, msg, expect in checks:
                res = score_item(s, it, msg, "stop")
                got = res.get("pass")
                if expect is True and got is not True and not str(res.get("pending", "")).startswith(("missing tool", "missing py", "heavy")):
                    if not it["id"].startswith("_syn"):
                        broken[it["id"]] = res.get("pending") or json.dumps({k: v for k, v in res.items() if k != "trace"})[:300]
                    if got is False or res.get("pending"):
                        continue                         # recorded as an environment-broken gold, not a harness failure
                if got is None:
                    if expect == "static_ok" and res.get("static_ok"):
                        continue
                    pend.append(f"{it['id']}: {res.get('pending')}")
                elif expect == "static_ok":
                    if not res.get("static_ok"):
                        bad.append(f"{it['id']}: static check failed on the positive control {res}")
                elif got != expect:
                    bad.append(f"{it['id']}: expected {expect} got {got} {json.dumps({k: v for k, v in res.items() if k != 'trace'})[:300]}")
            if not a.items and not s.custom and checks:  # full pass: persist the unscorable-gold list
                (s.dir / "gold_exclude.json").write_text(json.dumps(
                    {"ids": sorted(broken), "why": broken, "at": C.now(), "harness_version": C.HARNESS_VERSION}, indent=1))
            line["gold_excluded"] = len(broken)
            # end-to-end through the driver with the stub (identity + writer + summary), gold where available
            a2 = argparse.Namespace(expect_model=stub.model_id, n=3, tag="dryrun")    # driver path: always 3 items
            stub_out = C.RESULTS / "dryrun" / f"{s.name}.jsonl"
            stub_out.unlink(missing_ok=True)
            first = items[0] if items else None
            gm = s.gold_msg(first) if first is not None and not s.custom else None
            stub.next_text = (gm or {}).get("content") or s.wrong(first) if first is not None and not s.custom else ""
            stub.next_tool_calls = (gm or {}).get("tool_calls")
            summ = run_suite(s, stub, a2, stub_out, dry=True)
            n_pos = sum(1 for c in checks if c[2] is True or c[2] == "static_ok")
            status = "FAIL" if bad else ("BLOCKED" if pend and len(pend) >= n_pos and n_pos else
                                         "PASS(partial)" if pend else "PASS")
            if status == "PASS" and n_pos == 0 and not s.custom:
                status = "PASS(neg-only)"
            line.update(status=status, n_checks=len(checks), n_positive=n_pos, n_failures=len(bad), n_pend=len(pend),
                        failures=bad[:5], pending=sorted(set(pend))[:5],
                        missing=s.missing(), driver_summary={k: summ[k] for k in ("n", "n_scored", "n_pass", "n_pending")},
                        n_items_total=len(s.load()))
        except Exception as e:
            line.update(status="ERROR", why=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1200:])
        report.append(line)
        print(json.dumps(line), flush=True)
    p = C.RESULTS / "dryrun" / "report.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update({r["suite"]: r | {"at": C.now()} for r in report})
    p.write_text(json.dumps(old, indent=1))


def cmd_rescore(a):
    path = Path(a.results)
    head, items, _ = C.read_results(path)
    s = load_all()[head["suite"]]
    by = {it["id"]: it for it in s.load()}
    n = 0
    out = path.with_suffix(".rescored.jsonl")
    w = C.ResultWriter(out)
    w.write(head | {"rescored_at": C.now(), "rescore_mem_state": C.mem_state()})
    recs = []
    for r in items:
        if r["result"].get("pass") is None and r["id"] in by and "content" in r:
            r = r | {"result": score_item(s, by[r["id"]], {"content": r.get("content"), "tool_calls": r.get("tool_calls")},
                                          r.get("finish_reason")), "rescored": True}
            n += 1
        w.write(r)
        recs.append(r)
    summ = summarize(s, recs, time.time())
    w.write(summ)
    w.close()
    print(f"rescored {n} items -> {out}\n{json.dumps(summ)}")


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def cmd_compare(a):
    ha, ia, _ = C.read_results(Path(a.a))
    hb, ib, _ = C.read_results(Path(a.b))
    for key in ("suite", "harness_version", "item_ids_sha256", "gen", "seqmax"):
        if ha.get(key) != hb.get(key):
            raise SystemExit(f"not comparable: {key} differs ({ha.get(key)!r} vs {hb.get(key)!r})")
    if ha["expected_model"] == hb["expected_model"]:
        print("WARNING: both files claim the same served model id: is this a self-comparison?")
    pa = {r["id"]: r["result"].get("pass") for r in ia}
    pb = {r["id"]: r["result"].get("pass") for r in ib}
    both = [i for i in pa if i in pb and pa[i] is not None and pb[i] is not None]
    b = sum(1 for i in both if pa[i] and not pb[i])
    c = sum(1 for i in both if pb[i] and not pa[i])
    ra = sum(pa[i] for i in both) / len(both) if both else float("nan")
    rb = sum(pb[i] for i in both) / len(both) if both else float("nan")
    print(json.dumps({"suite": ha["suite"], "a": ha["expected_model"], "b": hb["expected_model"], "paired_items": len(both),
                      "pass_a": round(ra, 4), "pass_b": round(rb, 4), "diff_a_minus_b": round(ra - rb, 4),
                      "a_only": b, "b_only": c, "mcnemar_exact_p": round(mcnemar_exact(b, c), 5)}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("list")
    p.add_argument("--json", action="store_true")
    p = sp.add_parser("fetch")
    p.add_argument("suite")
    p.add_argument("--full", action="store_true", help="also fetch large optional assets (SolEval repository.zip, 1 GiB)")
    p = sp.add_parser("dry-run")
    p.add_argument("suite")
    p.add_argument("--items", type=int, default=3, help="items per suite for the gold/wrong self-test (0 = all)")
    p = sp.add_parser("run")
    p.add_argument("suite")
    p.add_argument("--url", required=True)
    p.add_argument("--expect-model", required=True, help="must equal /v1/models id and every response's model field")
    p.add_argument("--n", type=int, default=None, help="items (default: the suite's n; 0 = all)")
    p.add_argument("--tag", default=None, help="results subdir, e.g. the mask name")
    p.add_argument("--out", default=None)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--gen-override", default=None,
                   help='JSON merged into every item GenConfig, e.g. \'{"thinking_mode":"chat","max_tokens":4096}\' (recorded in header gen)')
    p = sp.add_parser("rescore")
    p.add_argument("results")
    p = sp.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    a = ap.parse_args()
    {"list": cmd_list, "fetch": cmd_fetch, "dry-run": cmd_dry, "run": cmd_run, "rescore": cmd_rescore,
     "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
