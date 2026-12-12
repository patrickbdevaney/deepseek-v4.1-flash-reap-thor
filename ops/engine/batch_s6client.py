#!/usr/bin/env python3
"""engine_batch step-6 check client (stdlib only; run with python -I). Driven by ops/engine/batch_s6check.sh.

  session --mode ref5|s1|s4 --bin BIN --out JSON [--slots N] [--port P] [--server-args ...]
      starts BIN as a server (env inherited from the caller), waits for /health, runs the mode's requests,
      stops the server (SIGTERM, then SIGKILL), writes JSON. The server is always stopped, also on error.
  verdict --dir DIR --out JSON
      reads s6_ref5.json, s6_s1.json, s6_s4.json and writes the B-1..B-4 + n=1 verdict.

Every B request: /v1/chat/completions, thinking_mode "chat" (pinned), cache_prompt false (full prefill from 0 in
every arm, so no arm depends on what a slot held before), return_token_ids true, non-streaming.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request

REPO = os.path.expanduser("~/deepseek-v4.1-flash-reap-thor")
PRESS = "Write a short paragraph about the history of the printing press."
SHORT = ["press", "chat00", "code06", "math12"]
ALL6 = SHORT + ["agentic18", "long0"]
NTOK = 256
SEEDS = list(range(1, 9))


def prompts():
    out = {"press": PRESS}
    with open(os.path.join(REPO, "ops/bench/heldout_prompts.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            if d.get("id") in ALL6:
                c = d["content"]
                if d.get("file"):   # long0: the document, then its question
                    with open(os.path.join(REPO, d["file"])) as g:
                        c = g.read().rstrip("\n") + "\n\n" + c
                out[d["id"]] = c
    missing = [k for k in ALL6 if k not in out]
    if missing:
        raise SystemExit(f"missing prompts {missing}")
    return out


class Client:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}"

    def get(self, path, timeout=10):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return r.read().decode()

    def chat(self, content, temp=0.0, top_p=1.0, seed=None, max_tokens=NTOK, cache=False):
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                "temperature": temp, "top_p": top_p, "thinking_mode": "chat", "stream": False,
                "return_token_ids": True}
        if not cache:
            body["cache_prompt"] = False
        if seed is not None:
            body["seed"] = seed
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=7200) as r:
            o = json.loads(r.read().decode())
        t1 = time.time()
        ch = o["choices"][0]
        ms = ch.get("token_ms") or []
        # absolute commit times: request start + cumulative token_ms (token_ms[0] includes queue + prefill)
        acc, ts = 0.0, []
        for x in ms:
            acc += x
            ts.append(t0 + acc / 1e3)
        return {"ids": ch.get("token_ids", []), "prompt_ids": o.get("prompt_token_ids", []), "t0": t0, "t1": t1,
                "tok_t": ts, "timings": o.get("timings", {}), "usage": o.get("usage", {})}

    def concurrent(self, jobs):
        """jobs: list of (key, kwargs, delay_s). Returns {key: result}. Started in list order."""
        res, errs, th = {}, {}, []

        def run(k, kw):
            try:
                res[k] = self.chat(**kw)
            except Exception as e:  # noqa: BLE001 -- recorded, the verdict fails on it
                errs[k] = repr(e)
        for k, kw, d in jobs:
            t = threading.Thread(target=run, args=(k, kw))
            t.start()
            th.append(t)
            time.sleep(d)
        for t in th:
            t.join()
        for k, e in errs.items():
            res[k] = {"error": e}
        return res

    def metrics(self):
        m = {}
        for line in self.get("/metrics").splitlines():
            if line and not line.startswith("#"):
                k, _, v = line.partition(" ")
                try:
                    m[k] = float(v)
                except ValueError:
                    pass
        return m


def start_server(binary, port, extra, log):
    args = [binary, "--port", str(port), "--host", "127.0.0.1"] + extra
    lf = open(log, "ab")
    lf.write(f"\n[s6client] {time.strftime('%Y-%m-%dT%H:%M:%S')} start {' '.join(args)}\n".encode())
    lf.flush()
    p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    return p


def wait_ready(p, c, limit_s=3600):
    t0 = time.time()
    while time.time() - t0 < limit_s:
        if p.poll() is not None:
            raise RuntimeError(f"server exited rc={p.returncode} before ready")
        try:
            if json.loads(c.get("/health", timeout=5)).get("status") == "ok":
                return time.time() - t0
        except Exception:  # noqa: BLE001
            pass
        time.sleep(10)
    raise RuntimeError("server not ready in time")


def stop_server(p):
    if p.poll() is not None:
        return
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(timeout=180)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def greedy_set(c, P, cache):
    return {k: c.chat(P[k], cache=cache) for k in ALL6}


def mode_ref5_s1_regression(c, P):
    # n = 1 regression: default prefix cache, fixed order, greedy; identical request sequence in ref5 and s1
    return greedy_set(c, P, cache=True)


def mode_s1(c, P):
    out = {"n1_regression": mode_ref5_s1_regression(c, P)}
    out["greedy"] = greedy_set(c, P, cache=False)            # B-2 refs + B-1 batch-1 baseline (same session)
    out["sampled"] = {f"{k}/{s}": c.chat(P[k], temp=1.0, top_p=0.95, seed=s)
                      for s in SEEDS for k in ALL6}           # B-3 refs
    out["metrics"] = c.metrics()
    return out


def mode_s4(c, P):
    out = {}
    # B-1 (+ B-2 at width 4): the four short prompts together, greedy, 256 tokens
    out["b1"] = c.concurrent([(k, {"content": P[k]}, 0.0) for k in SHORT])
    # B-2 mid-run admission: staggered max_tokens so slots free while co-tenants are mid-decode; agentic18 and
    # long0 queue behind a full batch and are admitted as soon as a slot frees
    mt = {"press": 64, "chat00": 128, "code06": 192, "math12": NTOK, "agentic18": NTOK, "long0": NTOK}
    out["b2_mt"] = mt
    out["b2"] = c.concurrent([(k, {"content": P[k], "max_tokens": mt[k]}, 0.5) for k in ALL6])
    # width 1 through the scheduler (a shipped batch width): each prompt alone
    out["w1"] = {k: c.chat(P[k]) for k in ALL6}
    # B-3: per seed, all six sampled requests plus two greedy co-tenants with staggered lengths, in a seed-rotated
    # order: every seeded stream shares its steps with different, changing co-tenants (sampled and greedy)
    b3 = {}
    for s in SEEDS:
        r = (s - 1) % len(ALL6)
        order = ALL6[r:] + ALL6[:r]
        jobs = [(f"{k}/{s}", {"content": P[k], "temp": 1.0, "top_p": 0.95, "seed": s}, 0.2) for k in order]
        g1, g2 = SHORT[s % 4], SHORT[(s + 1) % 4]
        jobs.insert(1, (f"cotenant_greedy/{g1}/{s}", {"content": P[g1], "max_tokens": 32 + 16 * s}, 0.2))
        jobs.insert(4, (f"cotenant_greedy2/{g2}/{s}", {"content": P[g2], "max_tokens": 48 + 8 * s}, 0.2))
        b3.update(c.concurrent(jobs))
    out["b3"] = b3
    out["metrics"] = c.metrics()
    return out


def _term(signum, frame):   # timeout / gpuq stop: unwind so `finally` stops the server (never orphan it)
    raise SystemExit(128 + signum)


def session(a):
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGHUP, _term)
    P = prompts()
    c = Client(a.port)
    extra = a.server_args.split() if a.server_args else []
    if a.mode == "s4":
        extra += ["--slots", str(a.slots)]
    p = start_server(a.bin, a.port, extra, a.log)
    res = {"mode": a.mode, "bin": a.bin, "server_args": extra, "env": {k: os.environ.get(k) for k in
           ("V41_SFX", "V41_H2S_CHECK", "V41_BATCH", "DSV4_NVFP4_OVERLAY")}}
    try:
        res["load_s"] = wait_ready(p, c)
        res["health"] = json.loads(c.get("/health"))
        if a.mode == "ref5":
            res["n1_regression"] = mode_ref5_s1_regression(c, P)
        elif a.mode == "s1":
            res.update(mode_s1(c, P))
        else:
            res.update(mode_s4(c, P))
        res["ok"] = True
    except Exception as e:  # noqa: BLE001
        res["ok"] = False
        res["error"] = repr(e)
    finally:
        stop_server(p)
    with open(a.out, "w") as f:
        json.dump(res, f)
    print("[s6client]", a.mode, "ok" if res["ok"] else "FAILED " + res.get("error", ""))
    return 0 if res["ok"] else 1


def first_diff(x, y):
    return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None if len(x) == len(y) else min(len(x), len(y)))


def prefix_eq(got, ref, n):
    """got must equal ref's first min(n, len(ref)) ids (a greedy stream cut at n is a prefix of the 256 run)."""
    want = ref[:n]
    return got == want, first_diff(got, want)


def verdict(a):
    def j(n):
        try:
            with open(os.path.join(a.dir, n)) as f:
                return json.load(f)
        except Exception:  # noqa: BLE001
            return None
    r5, s1, s4 = j("s6_ref5.json"), j("s6_s1.json"), j("s6_s4.json")
    res = {}
    if not (r5 and s1 and s4 and r5.get("ok") and s1.get("ok") and s4.get("ok")):
        res = {"verdict": "FAIL", "why": "missing or failed session",
               "sessions": {n: (x or {}).get("ok") for n, x in (("ref5", r5), ("s1", s1), ("s4", s4))},
               "errors": {n: (x or {}).get("error") for n, x in (("ref5", r5), ("s1", s1), ("s4", s4))}}
        json.dump(res, open(a.out, "w"), indent=1)
        print("[batch-s6] verdict FAIL", json.dumps(res))
        return 1
    # n = 1 regression: --slots 1 s6 server vs the s5 server, same request sequence
    rows = []
    for k in ALL6:
        x, y = r5["n1_regression"][k], s1["n1_regression"][k]
        rows.append({"id": k, "equal": x["ids"] == y["ids"] and x["prompt_ids"] == y["prompt_ids"],
                     "first_diff": first_diff(x["ids"], y["ids"]), "n": [len(x["ids"]), len(y["ids"])]})
    res["n1"] = {"ok": all(r["equal"] for r in rows), "rows": rows}
    G = s1["greedy"]
    # B-1: batch-1 AR tok/s (same build, same check run, --slots 1 session) vs the 4-stream steady window
    b1r = [G[k] for k in SHORT]
    base = [(len(x["tok_t"]) - 1) / (x["tok_t"][-1] - x["tok_t"][0]) for x in b1r if len(x["tok_t"]) > 1]
    base_tok_s = sum(base) / len(base) if base else 0.0
    B = s4["b1"]
    good = all("error" not in B[k] and len(B[k]["tok_t"]) > 1 for k in SHORT)
    agg = agg_all = None
    if good:
        w0 = max(B[k]["tok_t"][0] for k in SHORT)          # all four streams admitted and decoding
        w1 = min(B[k]["tok_t"][-1] for k in SHORT)          # until the first one ends
        n = sum(sum(1 for t in B[k]["tok_t"] if w0 < t <= w1) for k in SHORT)
        agg = n / (w1 - w0) if w1 > w0 else None
        tot = sum(len(B[k]["ids"]) for k in SHORT)
        agg_all = tot / (max(B[k]["t1"] for k in SHORT) - min(B[k]["t0"] for k in SHORT))
    ratio = agg / base_tok_s if agg and base_tok_s else None
    res["B1"] = {"ok": bool(ratio and ratio >= 1.4), "ratio": ratio, "agg_tok_s_window": agg,
                 "agg_tok_s_incl_prefill": agg_all, "batch1_tok_s": base_tok_s, "batch1_per_prompt": base}
    # B-2: width 4 (b1), mid-run admission (b2), width 1 through the scheduler (w1), greedy co-tenants of b3
    b2rows = []
    for tag, src, mt in (("b1", s4["b1"], {}), ("b2", s4["b2"], s4["b2_mt"]), ("w1", s4["w1"], {})):
        for k in ALL6:
            if k not in src:
                continue
            g = src[k]
            if "error" in g:
                b2rows.append({"arm": tag, "id": k, "equal": False, "error": g["error"]})
                continue
            eq, d = prefix_eq(g["ids"], G[k]["ids"], mt.get(k, NTOK))
            b2rows.append({"arm": tag, "id": k, "equal": eq and g["prompt_ids"] == G[k]["prompt_ids"], "first_diff": d,
                           "n": len(g["ids"])})
    for key, g in s4["b3"].items():
        if key.startswith("cotenant_greedy"):
            k = key.split("/")[1]
            if "error" in g:
                b2rows.append({"arm": "b3_cotenant", "id": key, "equal": False, "error": g["error"]})
                continue
            eq, d = prefix_eq(g["ids"], G[k]["ids"], len(g["ids"]))
            b2rows.append({"arm": "b3_cotenant", "id": key, "equal": eq, "first_diff": d, "n": len(g["ids"])})
    b2 = s4["b2"]
    mid = None
    try:   # a queued stream's first token committed while an earlier stream was still decoding
        mid = any(b2[q]["tok_t"][0] < b2[o]["tok_t"][-1] for q in ("agentic18", "long0") for o in SHORT)
    except Exception:  # noqa: BLE001
        pass
    res["B2"] = {"ok": all(r["equal"] for r in b2rows) and bool(mid), "mid_run_admission_observed": mid,
                 "rows": b2rows}
    # B-3: every seeded stream at batch 4 == its batch-1 run (same seed, same prompt)
    b3rows = []
    for s in SEEDS:
        for k in ALL6:
            key = f"{k}/{s}"
            x, y = s1["sampled"].get(key), s4["b3"].get(key)
            if not x or not y or "error" in y:
                b3rows.append({"id": key, "equal": False, "error": (y or {}).get("error", "missing")})
                continue
            b3rows.append({"id": key, "equal": x["ids"] == y["ids"], "first_diff": first_diff(x["ids"], y["ids"]),
                           "n": [len(x["ids"]), len(y["ids"])]})
    res["B3"] = {"ok": len(b3rows) >= 8 * 4 and all(r["equal"] for r in b3rows), "n_rows": len(b3rows),
                 "n_equal": sum(r["equal"] for r in b3rows), "diffs": [r for r in b3rows if not r["equal"]]}
    # B-4: V41_H2S_CHECK=1 TV vs the full bf16 head on the batch session's sampled rows
    m = s4.get("metrics", {})
    rows4, tvmax = m.get("dsv4_h2s_check_rows", 0), m.get("dsv4_h2s_tv_max")
    res["B4"] = {"ok": rows4 >= 100 and tvmax is not None and tvmax <= 2e-9, "rows": rows4, "tv_max": tvmax,
                 "tv_mean": m.get("dsv4_h2s_tv_mean"), "batch1_session": {k: s1.get("metrics", {}).get(k) for k in
                 ("dsv4_h2s_check_rows", "dsv4_h2s_tv_mean", "dsv4_h2s_tv_max")},
                 "note": "B-3 (ids identical to batch 1 per seed) implies B-4 given the batch-1 sampler; both recorded"}
    res["verdict"] = "PASS" if all(res[k]["ok"] for k in ("n1", "B1", "B2", "B3", "B4")) else "FAIL"
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("[batch-s6] verdict", res["verdict"], json.dumps({k: res[k]["ok"] for k in ("n1", "B1", "B2", "B3", "B4")}),
          "B1 ratio", res["B1"]["ratio"])
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("session")
    s.add_argument("--mode", choices=["ref5", "s1", "s4"], required=True)
    s.add_argument("--bin", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--log", required=True)
    s.add_argument("--slots", type=int, default=4)
    s.add_argument("--port", type=int, default=18431)
    s.add_argument("--server-args", default="")
    v = sub.add_parser("verdict")
    v.add_argument("--dir", required=True)
    v.add_argument("--out", required=True)
    a = ap.parse_args()
    return session(a) if a.cmd == "session" else verdict(a)


if __name__ == "__main__":
    sys.exit(main())
