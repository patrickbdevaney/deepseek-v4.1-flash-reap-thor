#!/usr/bin/env python3
"""Snapshot what is being measured and on what (docs/eval/ATTESTATION.md, evidence class E1/E2).

Writes $ROOT/attest/env/env_<utc>.json and appends it to the ledger. Run at every server launch and at eval start/end.
  record_env.py [--server-argv "..."] [--label L]
Records: L4T/JetPack release, kernel, CUDA driver, GPU name (via nvidia-smi when present), engine git commit + dirty
state + binary sha256, pipeline repo commit, protocol sha256, weight manifest sha256s (thor.json of the served build +
overlay), Engram row-file sizes. No hostname, serial, user name or network identifiers (privacy).
"""
import argparse, hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ledger

R = Path("/home/patrickd/deepseek-v4.1-flash-reap-thor")
ENG = Path("/home/patrickd/v41-s5/cuda")
W = Path("/home/patrickd/models/v41-work")


def sh(*a, cwd=None):
    try:
        return subprocess.run(a, cwd=cwd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"ERR {e!r}"


def sha(p):
    p = Path(p)
    return ledger.sha256_file(p) if p.is_file() else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--server-argv", default=""); ap.add_argument("--label", default="")
    ap.add_argument("--build", default=str(W / "thor/KU312")); ap.add_argument("--overlay", default=str(W / "thor/overlay_nvfp4_gptq"))
    x = ap.parse_args()
    snap = {
        "label": x.label, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": {"l4t": Path("/etc/nv_tegra_release").read_text().splitlines()[0] if Path("/etc/nv_tegra_release").exists() else None,
                     "kernel": platform.release(), "machine": platform.machine(),
                     "nvidia_smi": sh("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
                     "mem_total_kib": next((l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal")), None)},
        "engine": {"commit": sh("git", "rev-parse", "HEAD", cwd=ENG), "dirty": bool(sh("git", "status", "--porcelain", "--untracked-files=no", cwd=ENG)),
                   "v41_server_sha256": sha(ENG / "build/v41_server"), "v41_decode_sha256": sha(ENG / "build/v41_decode")},
        "pipeline": {"commit": sh("git", "rev-parse", "HEAD", cwd=R), "protocol_v2_sha256": sha(R / "docs/eval/PROTOCOL_V2.md")},
        "weights": {"build": x.build, "thor_json_sha256": sha(Path(x.build) / "thor.json"),
                    "overlay": x.overlay, "overlay_manifest_sha256": {p.name: sha(p) for p in sorted(Path(x.overlay).glob("*.json"))}},
        "engram_rows": {p.name: p.stat().st_size for p in sorted((W / "engram_rows").glob("*")) if p.is_file()},
        "server_argv": x.server_argv,
        "env": {k: v for k, v in os.environ.items() if k.startswith(("V41_", "DSV4_", "SPEC", "ENGRAM"))},
    }
    out = ledger.ROOT / "attest/env" / f"env_{snap['time_utc'].replace(':', '')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snap, indent=1, sort_keys=True) + "\n")
    ledger.add(out, "env", x.label)


if __name__ == "__main__":
    main()
