#!/usr/bin/env python3
"""PROTOCOL_V2 launch driver: one server session (section 1, launches A / B / C) running suites through staged.py.

    launch.py session --launch {A,B,C} --phase {smoke,pilot,A,B,forced} [--suites s1,s2]   # inside gpuq (launch.sh)
    launch.py budget                # CPU, after the pilots: draft of frozen.json + the G1/G3/G4 numbers
    launch.py selftest              # CPU, fake server

* Serves KU312 + the GPTQ overlay, spec 3, the v41_server binary pinned by sha256 below.
* Memory guard: a thread reads MemAvailable each second and SIGTERMs the server below 2 GiB (as fa_arm.sh; unified memory).
* Launch C takes the largest seqmax that loads (1M, then 768k, 512k) and keeps >= 2 GiB available.
* Hard stop: 60 h over all non-smoke sessions, from ledger.json (heartbeat every minute, so a killed session counts).
* Phases A / B / forced refuse to run without ops/eval/v2/frozen.json (n, samples, c_op per suite; written as the dated
  pilot amendment). Everything resumes: staged.py rebuilds its state from each suite's jsonl.
Smoke output goes to results/smoke_<time>/ and is never eval data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))
from ops.eval import common as C  # noqa: E402

W = Path.home() / "models/v41-work"
BIN = Path.home() / "v41-s5-tq/cuda/build/v41_server"
BIN_SHA = "5094b816380e8419c959f598ca0412abdc739c6f6a91d0e0b0a517a573e26775"     # c2d42b8, tempquant_check PASS
CKPT, OVERLAY = W / "thor/KU312", W / "thor/overlay_nvfp4_gptq"
MODEL, PORT = "U312g@3c866f2d", 8000
OUT = W / "eval_v2/results/u312g"
LEDGER, FROZEN = OUT / "ledger.json", Path(__file__).resolve().parent / "frozen.json"
STAGED = Path(__file__).resolve().parent / "staged.py"
HARD_STOP_H, MEM_FLOOR_KIB, READY_S = 60.0, 2048 * 1024, 2400
# suites in section 1's priority order (reverse of the drop order) inside each launch
LAUNCH = {"A": ([65536], ["kernelbench_l1_cont"]),
          "B": ([131072], ["gpqa_diamond", "ifbench", "mmlu_pro", "mmmu_pro", "aime2025", "lcb", "bfcl_v4",
                           "global_mmlu_lite", "docvqa", "chartqa"]),
          "C": ([1048576, 786432, 524288], ["aa_lcr", "mrcr"])}
# budget Mtok (section 1 Mtok column; KernelBench per amendment 2026-12-10c), planned generations, registered floor
BUDGET = {"gpqa_diamond": (1.19, 198, 150), "mmlu_pro": (0.42, 168, 140), "aime2025": (0.60, 60, 30),
          "lcb": (0.54, 60, 50), "ifbench": (0.35, 294, 200), "bfcl_v4": (0.12, 150, 0),
          "global_mmlu_lite": (0.21, 700, 0), "mmmu_pro": (0.40, 100, 80), "docvqa": (0.005, 150, 0),
          "chartqa": (0.005, 150, 0), "aa_lcr": (0.30, 100, 60), "mrcr": (0.05, 17, 0),
          "kernelbench_l1_cont": (0.764, 84, 0)}
NO_CONT = {"bfcl_v4": 32768, "mmmu_pro": 65536, "docvqa": 2048, "chartqa": 2048}
SMOKE = {"gpqa_diamond": 512, "bfcl_v4": 32768, "docvqa": 2048, "aa_lcr": 512}


def say(*a):
    print("[launch]", C.now(), *a, flush=True)


# ------------------------------------------------------------------------------------------------ ledger
class Ledger:
    """Wall-clock hours of every non-smoke session. `last` moves every minute, so a killed session still counts."""

    def __init__(self, path=LEDGER):
        self.path = Path(path)
        self.d = json.loads(self.path.read_text()) if self.path.exists() else []

    def hours(self):
        return sum(s["last"] - s["start"] for s in self.d) / 3600

    def left_s(self):
        return HARD_STOP_H * 3600 - sum(s["last"] - s["start"] for s in self.d)

    def open(self, **kw):
        self.d.append({"start": time.time(), "last": time.time(), **kw})
        self.save()

    def beat(self):
        self.d[-1]["last"] = time.time()
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        t = self.path.with_suffix(".tmp")
        t.write_text(json.dumps(self.d, indent=1))
        os.replace(t, self.path)


# ------------------------------------------------------------------------------------------------ server
def mem_avail_kib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    return 0


class ServerProc:
    def __init__(self, argv, env, log, port=PORT, floor=MEM_FLOOR_KIB):
        self.port, self.floor, self.guarded, self.min_kib = port, floor, False, 1 << 60
        lf = open(log, "ab")
        lf.write(f"\n[launch] {C.now()} {' '.join(map(str, argv))}\n".encode())
        lf.flush()
        self.p = subprocess.Popen([str(x) for x in argv], env=os.environ | env, stdout=lf, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, start_new_session=True)
        threading.Thread(target=self._guard, daemon=True).start()

    def alive(self):
        return self.p.poll() is None

    def _guard(self):
        while self.alive():
            a = mem_avail_kib()
            self.min_kib = min(self.min_kib, a)
            if a < self.floor and not self.guarded:
                self.guarded = True
                say(f"GUARD: MemAvailable {a} KiB < {self.floor}: stopping the server")
                threading.Thread(target=self.stop, daemon=True).start()
            time.sleep(1)

    def wait_ready(self, limit=READY_S):
        sv, t0 = C.Server(f"http://127.0.0.1:{self.port}"), time.time()
        while time.time() - t0 < limit and self.alive() and not self.guarded:
            try:
                h = sv._get("/health", 5)
                if h.get("status") == "ok":
                    return h
            except Exception:  # noqa: BLE001 -- not up yet
                pass
            time.sleep(3)
        return None

    def stop(self):
        if self.alive():
            self.p.send_signal(signal.SIGTERM)
            try:
                self.p.wait(180)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()


def start(launch, log):
    """Returns (ServerProc, health). Steps down LAUNCH's seqmax list when a load fails."""
    for seqmax in LAUNCH[launch][0]:
        env = {"DSV4_NVFP4_OVERLAY": str(OVERLAY)}
        if launch == "C":
            env["V41_VISION"] = "0"     # no images in suites 10-11: the tower's ~1 GiB goes to the context
        s = ServerProc([BIN, "--ckpt", CKPT, "--keepset", CKPT / "keepset.json", "--engram", W / "engram_rows",
                        "--seqmax", seqmax, "--spec", 3, "--host", "127.0.0.1", "--port", PORT, "--model", MODEL],
                       env, log)
        try:
            h = s.wait_ready()
            if h and os.path.realpath(f"/proc/{s.p.pid}/exe") == str(BIN.resolve()):
                say(f"server ready: {json.dumps(h)}; min MemAvailable {s.min_kib / 2**20:.2f} GiB")
                return s, h
        except BaseException:
            s.stop()
            raise
        s.stop()
        say(f"seqmax {seqmax} did not load (guard {s.guarded}, rc {s.p.poll()}); see {log}")
        time.sleep(30)
    return None, None


# ------------------------------------------------------------------------------------------------ session
def argv_for(suite, phase, out, frozen, model=MODEL, port=PORT):
    a = [sys.executable, "-I", str(STAGED), "run", suite, "--url", f"http://127.0.0.1:{port}", "--expect-model", model,
         "--out", str(out)]
    if phase == "smoke":
        return a + ["--phase", "A", "--c-op", str(SMOKE[suite]), "--n", "1", "--samples", "1"]
    if phase == "pilot":
        return a + ["--phase", "pilot"]
    f = frozen["suites"][suite]
    a += ["--phase", phase, "--n", str(f["n"]), "--samples", str(f["samples"])]
    return a + ["--c-op", str(f["c_op"])] if phase == "A" else a


def run_suite(argv, left_s, proc, log):
    with open(log, "ab") as lf:
        lf.write(f"\n[launch] {C.now()} {' '.join(argv)}\n".encode())
        lf.flush()
        p = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, cwd=REPO)
        t0 = time.time()
        while p.poll() is None:
            if time.time() - t0 > left_s or not proc.alive():
                why = "hard stop" if proc.alive() else "server died"
                p.terminate()
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                return why
            time.sleep(2)
    return p.returncode


def cmd_session(a):
    suites = a.suites.split(",") if a.suites else [s for s in SMOKE if s in LAUNCH[a.launch][1]] if a.phase == "smoke" else LAUNCH[a.launch][1]
    bad = [s for s in suites if s not in LAUNCH[a.launch][1] or (a.phase == "smoke" and s not in SMOKE)]
    if bad:
        raise SystemExit(f"STOP: {bad} not in launch {a.launch} / phase {a.phase}")
    frozen = None
    if a.phase in ("A", "B", "forced"):
        if not FROZEN.exists():
            raise SystemExit("STOP: no frozen.json (pilot amendment first)")
        frozen = json.loads(FROZEN.read_text())
        suites = [s for s in suites if s in frozen["suites"]]
    if C.sha256_file(BIN) != BIN_SHA:
        raise SystemExit(f"STOP: {BIN} is not the pinned binary")
    if C.server_running():
        raise SystemExit("STOP: a v41_server is already running")
    smoke = a.phase == "smoke"
    led = Ledger()
    if not smoke and led.left_s() < 600:
        raise SystemExit(f"STOP: {led.hours():.1f} h used of {HARD_STOP_H}")
    out = OUT.parent / time.strftime("smoke_%m%d_%H%M") if smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(143))        # unwinds into the finally below
    if not smoke:
        led.open(launch=a.launch, phase=a.phase)
        threading.Thread(target=lambda: [(time.sleep(60), led.beat()) for _ in iter(int, 1)], daemon=True).start()
    proc, rcs = None, {}
    try:
        proc, h = start(a.launch, REPO / f"ops/logs/eval_server_{a.launch}.log")
        if proc is None:
            raise SystemExit("STOP: the server did not load")
        for s in suites:
            left = 3 * 3600 if smoke else led.left_s()
            if left < 300 or not proc.alive():
                say(f"not started: {s} (left {left / 3600:.2f} h, server alive {proc.alive()})")
                rcs[s] = "not run"
                continue
            say(f"{s} {a.phase} start ({led.hours():.1f} h used)")
            rcs[s] = run_suite(argv_for(s, a.phase, out / f"{s}.jsonl", frozen), left, proc,
                               REPO / f"ops/logs/eval_{s}.log")
            if not smoke:
                led.beat()
            say(f"{s} {a.phase} rc={rcs[s]}")
    finally:
        if proc:
            proc.stop()
            say(f"server stopped; min MemAvailable {proc.min_kib / 2**20:.2f} GiB, guard {proc.guarded}")
        if not smoke:
            led.beat()
    ok = all(r == 0 for r in rcs.values())
    say(f"session {a.launch}/{a.phase} {'DONE' if ok else 'INCOMPLETE'} {json.dumps(rcs)} out {out}")
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ budget
def suite_c_max(suite):
    from ops.eval.v2 import suites_image as I, suites_kb as K, suites_mc as M, suites_text as X, suites_tools as T
    return (M.SUITES | X.SUITES | T.SUITES | I.SUITES | K.SUITES)[suite].c_max


def budget_row(suite, items):
    from ops.eval.v2.staged import plan
    mtok, n_planned, floor = BUDGET[suite]
    p = plan(items, mtok * 1e6, n_planned, floor)
    c_max = suite_c_max(suite)      # amendment 2026-12-10d: no continuation
    n, samples = p["n_budget"], 1
    if suite == "aime2025":     # 30 x 2, floor 30 x 1
        n, samples = 30, 2 if n >= 60 else 1
    ended = [r for r in items if r["outcome"] == "E"]
    fails = [r["item_id"] for r in ended if (r["result"] or {}).get("parsed") is False]
    p["G1_parse_fail"] = f"{len(fails)}/{len(ended)}"
    p["G1_ok"] = bool(ended) and len(fails) < 0.02 * len(ended)
    p["prefill_s"] = round(sum((r["timings"] or {}).get("prefill_ms") or 0 for r in items) / 1e3, 1)
    p["frozen"] = {"n": max(n, floor) if p["below_floor"] else n, "samples": samples,
                   "c_op": c_max}
    return p


def cmd_budget(_a):
    rows, hours = {}, 0.0
    for suite in BUDGET:
        f = OUT / f"{suite}.jsonl"
        if not f.exists():
            say(f"no pilot yet: {suite}")
            continue
        _, items, _ = C.read_results(f)
        last = [r for r in {(r["item_id"], r["sample"]): r for r in items}.values() if r["outcome"] != "X"]
        if not last:
            say(f"no usable pilot items: {suite}")
            continue
        p = rows[suite] = budget_row(suite, last)
        per = p["prefill_s"] / len(last)
        n = p["frozen"]["n"] * p["frozen"]["samples"]
        p["hours_est"] = round(n * (p["mean_tokens"] / 97200 + per / 3600), 2)
        hours += p["hours_est"]
    f = OUT / "aa_lcr.jsonl"
    g3 = []
    if f.exists():
        for line in open(f):
            r = json.loads(line)
            if r["type"] == "stage" and r["k"] == 0:
                g3.append({"item": r["item_id"], "n_prompt": r["n_prompt_tokens"], "timings": r["timings"]})
    print(json.dumps({"suites": rows, "hours_est_total": round(hours, 1), "hours_used": round(Ledger().hours(), 2),
                      "G3_aa_lcr_stage0": g3,
                      "frozen_draft": {"suites": {s: p["frozen"] for s, p in rows.items()}}}, indent=1))


# ------------------------------------------------------------------------------------------------ selftest
def cmd_selftest(_a):
    from ops.eval.v2 import suites_image as I, suites_kb as K, suites_mc as M, suites_text as X, suites_tools as T
    allowed = M.SUITES | X.SUITES | T.SUITES | I.SUITES | K.SUITES
    named = [s for _, ss in LAUNCH.values() for s in ss]
    assert sorted(named) == sorted(allowed) == sorted(BUDGET), set(named) ^ set(allowed)
    assert NO_CONT == {n: s.c_max for n, s in allowed.items()
                       if getattr(s, "tool_suite", False) or getattr(s, "no_continue", False)}
    assert all(n == len(allowed[s].ordered()) * getattr(allowed[s], "samples", 1) for s, (_, n, _) in BUDGET.items()
               if s != "chartqa" and s != "docvqa" and s != "mmmu_pro")
    fz = {"suites": {"aime2025": {"n": 30, "samples": 1, "c_op": 16384}}}
    a = argv_for("aime2025", "A", "o", fz)
    assert a[a.index("--samples") + 1] == "1" and a[-2:] == ["--c-op", "16384"]
    assert "--c-op" not in argv_for("aime2025", "B", "o", fz)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        led = Ledger(d / "l.json")
        led.open(launch="B")
        led.d[0]["start"] -= 7200
        led.beat()
        assert abs(Ledger(d / "l.json").hours() - 2) < 0.01 and Ledger(d / "l.json").left_s() > 57 * 3600
        fake = d / "fake_srv.py"
        fake.write_text("import http.server, json, sys\n"
                        "class H(http.server.BaseHTTPRequestHandler):\n"
                        "    def do_GET(self):\n"
                        "        b = json.dumps({'status': 'ok'}).encode()\n"
                        "        self.send_response(200); self.end_headers(); self.wfile.write(b)\n"
                        "    def log_message(self, *a): pass\n"
                        "http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n")
        mk = lambda port, **kw: ServerProc([sys.executable, "-I", fake, port], {}, d / "log", port=port, **kw)  # noqa: E731
        s = mk(18471)
        assert s.wait_ready(30) == {"status": "ok"}
        assert run_suite([sys.executable, "-c", "pass"], 60, s, d / "r") == 0
        assert run_suite([sys.executable, "-c", "raise SystemExit(3)"], 60, s, d / "r") == 3
        assert run_suite([sys.executable, "-c", "import time; time.sleep(60)"], 1, s, d / "r") == "hard stop"
        s.stop()
        assert not s.alive() and run_suite([sys.executable, "-c", "import time; time.sleep(60)"], 60, s, d / "r") == "server died"
        g = mk(18472, floor=1 << 60)        # the memory guard must stop it
        assert g.wait_ready(30) is None
        for _ in range(50):
            if not g.alive():
                break
            time.sleep(0.2)
        assert g.guarded and not g.alive()
    it = [{"outcome": "E", "n_generated_tokens": 100 * i, "item_id": str(i), "sample": 0, "loop": None,
           "result": {"parsed": i != 3}, "timings": {"prefill_ms": 1000}} for i in range(1, 11)]
    p = budget_row("gpqa_diamond", it)
    assert p["G1_parse_fail"] == "1/10" and not p["G1_ok"] and p["frozen"] == {"n": 198, "samples": 1, "c_op": suite_c_max("gpqa_diamond")}, p
    p = budget_row("gpqa_diamond", [r | {"n_generated_tokens": 12000} for r in it])     # 1.19M / 12k = 99 < floor 150
    assert p["below_floor"] and p["frozen"]["n"] == 150
    print("[launch] selftest PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("session")
    p.add_argument("--launch", choices=tuple(LAUNCH), required=True)
    p.add_argument("--phase", choices=("smoke", "pilot", "A", "B", "forced"), required=True)
    p.add_argument("--suites")
    sp.add_parser("budget")
    sp.add_parser("selftest")
    a = ap.parse_args()
    return {"session": cmd_session, "budget": cmd_budget, "selftest": cmd_selftest}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
