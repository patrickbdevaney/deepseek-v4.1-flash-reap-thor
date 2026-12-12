#!/usr/bin/env python3
"""Append-only, hash-chained evidence ledger for the U312 evals (docs/eval/ATTESTATION.md).

Each entry records one evidence file (result, raw generation log, telemetry, env snapshot) by sha256 and links to the
previous entry's hash, so no file can be changed, removed, reordered or back-filled later without breaking the chain.
The chain head is signed with the eval attestation key (ssh-keygen -Y sign) and anchored publicly (git push / OTS).

  ledger.py add FILE [--kind K] [--note N]   append FILE (path stored relative to $V41_ATTEST_ROOT if under it)
  ledger.py verify [--files]                 check the chain (+ re-hash every file still on disk)
  ledger.py head                             print seq + head hash
  ledger.py sign                             sign the head -> ledger.head.json + .sig (key: ~/.ssh/v41_attest_ed25519)
Ledger: $V41_ATTEST_LEDGER (default ~/models/v41-work/eval_v2/attest/ledger.jsonl)
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

LEDGER = Path(os.environ.get("V41_ATTEST_LEDGER", "/home/patrickd/models/v41-work/eval_v2/attest/ledger.jsonl"))
ROOT = Path(os.environ.get("V41_ATTEST_ROOT", "/home/patrickd/models/v41-work/eval_v2"))
KEY = Path.home() / ".ssh/v41_attest_ed25519"
NS = "v41-eval-attest"
GENESIS = "0" * 64


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def canon(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def entries():
    if not LEDGER.exists():
        return []
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]


def add(path, kind, note):
    p = Path(path).resolve()
    es = entries()
    prev = es[-1]["hash"] if es else GENESIS
    try:
        rel = str(p.relative_to(ROOT))
    except ValueError:
        rel = str(p)
    body = {"seq": len(es), "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "path": rel,
            "bytes": p.stat().st_size, "sha256": sha256_file(p), "kind": kind, "note": note, "prev": prev}
    body["hash"] = hashlib.sha256(canon(body)).hexdigest()
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(body, sort_keys=True) + "\n"); f.flush(); os.fsync(f.fileno())
    print(body["seq"], body["hash"], rel)


def verify(files):
    prev, bad = GENESIS, 0
    for i, e in enumerate(entries()):
        h = e.pop("hash")
        if e["seq"] != i or e["prev"] != prev or hashlib.sha256(canon(e)).hexdigest() != h:
            print(f"CHAIN BROKEN at seq {i}"); return 1
        if files:
            p = Path(e["path"]); p = p if p.is_absolute() else ROOT / p
            if not p.exists():
                print(f"missing  {i} {e['path']}")
            elif sha256_file(p) != e["sha256"]:
                print(f"MODIFIED {i} {e['path']}"); bad += 1
        prev = h
    print(f"chain OK, {len(entries())} entries, head {prev}" + (f", {bad} modified files" if bad else ""))
    return 1 if bad else 0


def sign():
    es = entries()
    if not es:
        sys.exit("empty ledger")
    head = {"ledger": str(LEDGER.name), "seq": es[-1]["seq"], "head": es[-1]["hash"],
            "signed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out = LEDGER.with_name(f"head_{head['seq']:06d}.json")
    out.write_text(json.dumps(head, sort_keys=True) + "\n")
    subprocess.run(["ssh-keygen", "-Y", "sign", "-q", "-f", str(KEY), "-n", NS, str(out)], check=True)
    print(out, out.with_name(out.name + ".sig"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add"); a.add_argument("file"); a.add_argument("--kind", default="result"); a.add_argument("--note", default="")
    v = sub.add_parser("verify"); v.add_argument("--files", action="store_true")
    sub.add_parser("head"); sub.add_parser("sign")
    x = ap.parse_args()
    if x.cmd == "add":
        add(x.file, x.kind, x.note)
    elif x.cmd == "verify":
        sys.exit(verify(x.files))
    elif x.cmd == "head":
        es = entries(); print(es[-1]["seq"], es[-1]["hash"]) if es else print("empty")
    else:
        sign()
