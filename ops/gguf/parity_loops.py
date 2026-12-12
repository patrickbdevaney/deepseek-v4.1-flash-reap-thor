#!/usr/bin/env python3
"""GGUF parity P4 (loop suite). Gate: docs/gguf/PARITY_PLAN.md.
  parity_loops.py run URL OUT.jsonl      60 greedy requests (resumable: ids already in OUT are skipped)
  parity_loops.py verdict OUT.jsonl      compare with the CUDA engine's stored U312g.l2 rows -> OUT.verdict.json
  parity_loops.py selftest               CPU: item selection against the baseline + verdict rules + a stub server
"""
import json
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ops.eval.l2_loops import repetitive  # noqa: E402
from ops.gguf.parity import call  # noqa: E402

BASE = Path.home() / "models/v41-work/eval_results/U312g.l2"
PICK = {"gamedev.humanevalpack_rust": (150, 40), "rtl.verilogeval_v2": (156, 20)}   # suite: (baseline --n, first k)
MAX_TOKENS, MAX_EXCESS, MAX_ERRORS = 4096, 5, 2


def base_rows():
    out = {}
    for s in PICK:
        for line in open(BASE / f"{s}.jsonl"):
            r = json.loads(line)
            if r.get("type") == "item":
                out[s, r["id"]] = r
    return out


def picked():
    from ops.eval.suites import load_all
    reg = load_all()
    return [(s, it["id"], reg[s].messages(it)) for s, (n, k) in PICK.items() for it in reg[s].select(n)[:k]]


def rows_of(p):
    return [json.loads(x) for x in open(p)] if Path(p).exists() else []


def run(url, out):
    done = {(r["suite"], r["id"]) for r in rows_of(out) if "error" not in r}
    with open(out, "a") as fh:
        for s, i, msgs in picked():
            if (s, i) in done:
                continue
            try:
                r = call(url, "/v1/chat/completions", {
                    "messages": msgs, "temperature": 0, "seed": 0, "max_tokens": MAX_TOKENS, "cache_prompt": False,
                    "chat_template_kwargs": {"thinking": False, "enable_thinking": False}}, 3600)
                c = r["choices"][0]
                row = {"suite": s, "id": i, "content": c["message"].get("content") or "",
                       "reasoning": c["message"].get("reasoning_content"), "finish": c.get("finish_reason"),
                       "usage": r.get("usage"), "timings": r.get("timings")}
            except Exception as e:  # noqa: BLE001
                row = {"suite": s, "id": i, "error": repr(e)}
            fh.write(json.dumps(row) + "\n"); fh.flush()
            print(s, i, row.get("finish"), (row.get("usage") or {}).get("completion_tokens"), row.get("error", ""), flush=True)


def judge(rows, base, n_want):
    last = {(r["suite"], r["id"]): r for r in rows}                  # a retried error is replaced by its retry
    ok = {k: r for k, r in last.items() if "error" not in r}
    diffs = Counter(r["usage"]["prompt_tokens"] - base[k]["usage"]["prompt_tokens"] for k, r in ok.items())
    d, nd = diffs.most_common(1)[0] if diffs else (None, 0)
    trunc = {k: r["finish"] == "length" for k, r in ok.items()}
    loop = {k: trunc[k] and repetitive(r["content"]) for k, r in ok.items()}
    btrunc = {k: base[k]["finish_reason"] == "length" for k in ok}
    bloop = {k: btrunc[k] and repetitive(base[k]["content"]) for k in ok}
    thought = sum(bool(r.get("reasoning")) for r in ok.values())
    why = []
    if n_want - len(ok) > MAX_ERRORS:
        why.append(f"{n_want - len(ok)} items missing or errored")
    if d is None or abs(d) > 1 or nd < 0.9 * len(ok):
        why.append(f"prompt token counts differ from the engine's: {dict(diffs)}")
    if thought:
        why.append(f"{thought} answers used thinking mode")
    res = {"n": len(ok), "loops": sum(loop.values()), "loops_engine": sum(bloop.values()), "trunc": sum(trunc.values()),
           "trunc_engine": sum(btrunc.values()), "gguf_only_loops": sum(loop[k] and not bloop[k] for k in ok),
           "engine_only_loops": sum(bloop[k] and not loop[k] for k in ok), "prompt_token_diffs": dict(diffs), "void_why": why}
    res["verdict"] = "VOID" if why else "PASS" if (res["loops"] - res["loops_engine"] <= MAX_EXCESS and
                                                   res["trunc"] - res["trunc_engine"] <= MAX_EXCESS) else "FAIL"
    return res


def verdict(out):
    res = judge(rows_of(out), base_rows(), sum(k for _, k in PICK.values()))
    Path(str(out) + ".verdict.json").write_text(json.dumps(res, indent=1)); print("P4", json.dumps(res))


def selftest():
    import http.server
    base, items = base_rows(), picked()
    assert len(items) == 60 and all((s, i) in base for s, i, _ in items), "items not in the baseline"
    keys = [(s, i) for s, i, _ in items]

    def mk(k, **kw):
        b = base[k]
        return {"suite": k[0], "id": k[1], "content": b["content"], "finish": b["finish_reason"],
                "usage": {"prompt_tokens": b["usage"]["prompt_tokens"] + 1}, **kw}
    same = [mk(k) for k in keys]
    r = judge(same, base, 60); assert r["verdict"] == "PASS" and r["loops"] == r["loops_engine"], r
    calm = [k for k in keys if base[k]["finish_reason"] != "length"]
    def worse(n, **kw): return [mk(k, **(kw if k in calm[:n] else {})) for k in keys]
    bad = dict(content="spam line\n" * 99, finish="length")
    assert judge(worse(5, **bad), base, 60)["verdict"] == "PASS"
    assert judge(worse(6, **bad), base, 60)["verdict"] == "FAIL"
    assert judge(same[:57], base, 60)["verdict"] == "VOID"
    assert judge(worse(7, usage={"prompt_tokens": 1}), base, 60)["verdict"] == "VOID"
    assert judge(worse(1, reasoning="hm"), base, 60)["verdict"] == "VOID"

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert b["max_tokens"] == MAX_TOKENS and b["chat_template_kwargs"]["thinking"] is False
            o = json.dumps({"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 1}}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(o)

        def log_message(self, *a): pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as t:
        p = f"{t}/o.jsonl"; u = f"http://127.0.0.1:{srv.server_port}"
        run(u, p); run(u, p)
        assert len(rows_of(p)) == 60 and not any("error" in x for x in rows_of(p))
    print("engine baseline on the 60:", {k: r[k] for k in ("loops_engine", "trunc_engine")}, "tokens",
          sum(base[k]["usage"]["completion_tokens"] for k in keys))
    print("selftest PASS")


if __name__ == "__main__":
    {"run": run, "verdict": verdict, "selftest": selftest}[sys.argv[1]](*sys.argv[2:])
