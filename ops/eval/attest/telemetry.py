#!/usr/bin/env python3
"""1 Hz hardware telemetry during eval runs (docs/eval/ATTESTATION.md, evidence class E3).

Runs `tegrastats --interval 1000` (read-only sysfs counters: GPU load, EMC/RAM, per-rail power, temperatures), prefixes
each line with a UTC epoch-ms timestamp, rotates hourly to $ROOT/attest/telemetry/tegrastats_<utc>.log.gz and appends
every closed file to the ledger. Meant to run as a user unit for the whole eval:
  systemd-run --user --unit=v41-telemetry -p MemoryMax=128M nice -n 19 python3 -I ops/eval/attest/telemetry.py
Stop with `systemctl --user stop v41-telemetry` (the open file is closed and ledgered on SIGTERM).
"""
import gzip, signal, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ledger

OUT = ledger.ROOT / "attest/telemetry"; OUT.mkdir(parents=True, exist_ok=True)
proc = subprocess.Popen(["tegrastats", "--interval", "1000"], stdout=subprocess.PIPE, text=True, bufsize=1)
cur = None; cur_path = None; opened = 0.0


def close():
    global cur
    if cur:
        cur.close(); cur = None
        ledger.add(cur_path, "telemetry", "tegrastats 1 Hz")


def stop(*_):
    proc.terminate(); close(); sys.exit(0)


signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
for line in proc.stdout:
    now = time.time()
    if cur is None or now - opened >= 3600:
        close()
        cur_path = OUT / f"tegrastats_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(now))}.log.gz"
        cur = gzip.open(cur_path, "wt"); opened = now
    cur.write(f"{int(now * 1000)} {line}")
close()
