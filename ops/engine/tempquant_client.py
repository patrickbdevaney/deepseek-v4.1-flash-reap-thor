#!/usr/bin/env python3
"""TempQuant server check (run with python -I). session --arm ref|tq|off ... / verdict --dir D --out J.
Reuses the client and server handling of batch_s6client.py."""
import argparse, importlib.util, json, os, signal, sys
sp = importlib.util.spec_from_file_location("s6c", os.path.join(os.path.dirname(os.path.abspath(__file__)), "batch_s6client.py"))
S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
SEEDS = (1, 2)


def session(a):
    signal.signal(signal.SIGTERM, S._term); signal.signal(signal.SIGHUP, S._term)
    P = S.prompts(); c = S.Client(a.port); out = {"arm": a.arm, "bin": a.bin, "ok": False}
    p = S.start_server(a.bin, a.port, a.server_args.split(), a.log)
    try:
        out["load_s"] = S.wait_ready(p, c); out["health"] = json.loads(c.get("/health"))
        if os.path.realpath(f"/proc/{p.pid}/exe") != os.path.realpath(a.bin):
            raise RuntimeError("served binary is not the requested one")
        ids = lambda **k: c.chat(**k)["ids"]  # noqa: E731
        out["greedy"] = {k: ids(content=P[k]) for k in S.SHORT}
        temps = {"tq": (1.0,), "off": (1.0, 1.04), "ref": (1.0,)}[a.arm]
        for t in temps:
            out[f"sampled_{t}"] = {f"{k}/{s}/{tp}": ids(content=P[k], temp=t, top_p=tp, seed=s)
                                   for k in S.SHORT for s in SEEDS for tp in (0.95, 1.0)}
        out["ok"] = True
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
    finally:
        S.stop_server(p); json.dump(out, open(a.out, "w"), indent=1)
    print("[tq]", a.arm, "ok" if out["ok"] else out.get("error"), flush=True); return 0 if out["ok"] else 1


def verdict(a):
    R = {m: json.load(open(f"{a.dir}/tq_{m}.json")) for m in ("ref", "tq", "off")}
    nonempty = lambda d: len(d) > 0 and all(len(v) > 0 for v in d.values())  # noqa: E731
    eq = lambda x, y: nonempty(x) and x == y  # noqa: E731
    r, t, o = R["ref"], R["tq"], R["off"]
    v = {"T0_ok": all(x["ok"] for x in R.values()),
         "T1_greedy": eq(r["greedy"], t["greedy"]) and eq(r["greedy"], o["greedy"]),
         "T2_off_is_ref": eq(r["sampled_1.0"], o["sampled_1.0"]),
         "T3_tq_is_104": eq(t["sampled_1.0"], o["sampled_1.04"]),
         "T4_not_vacuous": t["sampled_1.0"] != r["sampled_1.0"],
         "T5_health": abs(t["health"].get("tempquant", 0) - 1.04) < 1e-6 and o["health"].get("tempquant") == 1.0}
    out = {"verdict": "PASS" if all(v.values()) else "FAIL", **v}
    json.dump(out, open(a.out, "w"), indent=1); print("[tq] verdict", json.dumps(out), flush=True)
    return 0 if out["verdict"] == "PASS" else 1


ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--arm"); ap.add_argument("--bin"); ap.add_argument("--out")
ap.add_argument("--log"); ap.add_argument("--dir"); ap.add_argument("--server-args", default=""); ap.add_argument("--port", type=int, default=8000)
a = ap.parse_args(); sys.exit(session(a) if a.cmd == "session" else verdict(a))
