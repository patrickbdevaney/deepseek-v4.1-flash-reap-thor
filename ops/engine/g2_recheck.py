#!/usr/bin/env python3
"""Re-run of engine gate G2 on the eval's pinned v41_server (ops/eval/v2/launch.py BIN_SHA), before eval phase A.

Same items, seed and criterion as 12-06 (ops/engine/g2_continuation.py). Server = launch A of PROTOCOL_V2 (KU312 + GPTQ
overlay, seqmax 65536, spec 3). c1 arm governs; cold arm (V41_C1=0) is reported only, as on 12-06. Runs inside gpuq:
see g2_recheck.sh. Server start, identity check and the 2 GiB memory guard are launch.py's own.
"""
import importlib.util
import os
import signal
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from ops.eval import common as C  # noqa: E402

spec = importlib.util.spec_from_file_location("launch", REPO / "ops/eval/v2/launch.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)

OUT = L.W / "eval_v2/g2_recheck"
G2 = REPO / "ops/engine/g2_continuation.py"


def arm(name, extra):
    proc = None
    try:
        proc, _ = L.start("A", REPO / f"ops/logs/g2_recheck_server_{name}.log")
        if proc is None:
            L.say(f"g2 {name}: the server did not load")
            return 1
        argv = [sys.executable, "-I", str(G2), "run", "--arm", name, "--url", f"http://127.0.0.1:{L.PORT}",
                "--expect-model", L.MODEL, "--out", str(OUT / f"g2_{name}.json"), *extra]
        env = os.environ | {"V41_G2_ENG": str(L.BIN.parent.parent)}
        return subprocess.run(argv, cwd=REPO, env=env, stdin=subprocess.DEVNULL, timeout=3 * 3600).returncode
    finally:
        if proc:
            proc.stop()
            L.say(f"g2 {name}: server stopped; min MemAvailable {proc.min_kib / 2**20:.2f} GiB, guard {proc.guarded}")


def main():
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(143))
    if C.sha256_file(L.BIN) != L.BIN_SHA:
        raise SystemExit(f"STOP: {L.BIN} is not the pinned binary")
    if C.server_running():
        raise SystemExit("STOP: a v41_server is already running")
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["V41_C1"] = "1"
    rc = arm("c1", [])
    L.say(f"g2 c1 rc={rc} -> G2 {'PASS' if rc == 0 else 'FAIL'} (governing)")
    if (OUT / "g2_c1.json").is_file():
        os.environ["V41_C1"] = "0"
        L.say(f"g2 cold rc={arm('cold', ['--ref', str(OUT / 'g2_c1.json')])} (reported, not governing)")
    return rc


sys.exit(main())
