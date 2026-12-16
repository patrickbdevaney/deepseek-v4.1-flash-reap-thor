"""Lever 1 release (STATE step 9): add the GPTQ-rounded NVFP4 overlay to the public U312 repo as a new revision.

Gate PASS 2026-12-03 15:08 (docs/levers/LEVER1_RESULT.md). Adds `overlay_nvfp4_gptq/L00..L39.safetensors` plus
`overlay_nvfp4_gptq/MANIFEST.json` (bytes + sha256). The RTN overlay (`overlay_nvfp4/`) stays, so every S10 number on
the card stays reproducible. overlay.json (local provenance) is not uploaded, matching the RTN layout.

Modes:
  (default)  hash, upload folder in one commit, upload manifest, verify remote LFS sha256 == manifest.
  --verify   verification only.
  --card P   upload P as README.md, refused unless the remote overlay verifies.
Run detached in a CPU scope:
  systemd-run --user --unit=v41-l1-upload -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/release/upload_lever1.py
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.pop("HF_XET_HIGH_PERFORMANCE", None)
os.environ["HF_XET_FIXED_UPLOAD_CONCURRENCY"] = "8"

W = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
# 1214 SHIP: V41_RELEASE_OVERLAY_GPTQ, V41_RELEASE_REPO (the repo upload_u312.py created PRIVATE; never made public
# here); manifest under $V41_WORK/release. Defaults = the 1017 U312 release.
OV = Path(os.environ.get("V41_RELEASE_OVERLAY_GPTQ", str(W / "thor" / "overlay_nvfp4_gptq")))
DST = "overlay_nvfp4_gptq"
REPO_NAME = os.environ.get("V41_RELEASE_REPO", "DeepSeek-V4.1-Flash-1017-U312-Thor")
MF = W / "release" / "u312_overlay_gptq_manifest.json"


def log(m):
    print(f"[l1-upload] {time.strftime('%Y-%m-%dT%H:%M:%S')} {m}", flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def manifest():
    if MF.exists():
        return json.loads(MF.read_text())["files"]
    files = sorted(OV.glob("L*.safetensors"))
    assert len(files) == 40, f"{len(files)} layer files, expected 40"
    m = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files}
    MF.write_text(json.dumps({"files": m, "rounding": "gptq", "lever": "docs/levers/LEVER1_GPTQ_OVERLAY.md",
                              "result": "docs/levers/LEVER1_RESULT.md"}, indent=1))
    return m


def remote(h, repo):
    from huggingface_hub.errors import RemoteEntryNotFoundError
    out = {}
    try:
        entries = list(h.list_repo_tree(repo, path_in_repo=DST, recursive=True))
    except RemoteEntryNotFoundError:   # folder not created yet
        return out
    for e in entries:
        if hasattr(e, "size"):
            lfs = getattr(e, "lfs", None)
            out[e.path] = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None))
    return out


def verify(h, repo, m):
    r = remote(h, repo)
    bad = [n for n, v in m.items() if r.get(f"{DST}/{n}") != v["sha256"]]
    ok = not bad and f"{DST}/MANIFEST.json" in r
    log(f"verify: {len(m) - len(bad)}/{len(m)} sha256 match, manifest {'present' if f'{DST}/MANIFEST.json' in r else 'MISSING'}"
        + (f"; bad e.g. {bad[:3]}" if bad else ""))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--card")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    h = HfApi()
    repo = f"{h.whoami()['name']}/{REPO_NAME}"
    m = manifest()
    log(f"{repo}: {len(m)} files, {sum(v['bytes'] for v in m.values()) / 2**30:.2f} GiB")
    if a.card:
        if not verify(h, repo, m):
            sys.exit("refusing the card: remote overlay does not verify")
        h.upload_file(path_or_fileobj=a.card, path_in_repo="README.md", repo_id=repo,
                      commit_message="Card: lever 1 (GPTQ NVFP4 overlay) PASS, measured A/B")
        log("card uploaded")
        return
    if not a.verify:
        r = remote(h, repo)
        if any(r.get(f"{DST}/{n}") != v["sha256"] for n, v in m.items()):
            t0 = time.time()
            h.upload_folder(folder_path=str(OV), path_in_repo=DST, repo_id=repo, allow_patterns=["L*.safetensors"],
                            commit_message=os.environ.get("V41_RELEASE_L1_MSG",   # 1214 SHIP: 1017 text is 1017-specific
                                                          "Lever 1: GPTQ-rounded NVFP4 overlay (gate PASS, d -0.0172 kl32)"))
            log(f"overlay uploaded in {time.time() - t0:.0f} s")
        h.upload_file(path_or_fileobj=str(MF), path_in_repo=f"{DST}/MANIFEST.json", repo_id=repo,
                      commit_message="GPTQ overlay manifest (bytes + sha256)")
    sys.exit(0 if verify(h, repo, m) else 1)


if __name__ == "__main__":
    main()
