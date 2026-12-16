"""Upload the U312 Thor build (KU312 + NVFP4 overlay) to its public release repo (STATE step 4b, SPRINT_LOG 2026-12-02).

Resumable: a file already in the repo with the same LFS sha256 (or, for small non-LFS files, the same size) is skipped.
Every KU312 file listed in thor.json is sha256-verified against the manifest before it is uploaded; the overlay
files get a generated overlay_nvfp4/MANIFEST.json (bytes + sha256). README.md is NOT uploaded here: the card goes
last, by `--card <path>` after the weights are complete.

HF_XET_HIGH_PERFORMANCE is removed and HF_XET_FIXED_UPLOAD_CONCURRENCY=8 (project upload rule). Run detached, in a
MemoryMax CPU scope, with nothing on the GPU:
  systemd-run --user --unit=v41-u312-upload -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/release/upload_u312.py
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
# 1214 SHIP: V41_RELEASE_REPO (e.g. DeepSeek-V4.1-Flash-1214-U312-Thor), V41_RELEASE_BUILD, V41_RELEASE_OVERLAY,
# V41_RELEASE_KEEPSET (expected keepset sha256 prefix of the evaluated build), licence from V41_SRC. A non-default repo
# is created PRIVATE and this script never changes a repo's visibility. Defaults = the 1017 U312 release.
BUILD = Path(os.environ.get("V41_RELEASE_BUILD", str(W / "thor" / "KU312")))
OVERLAY = Path(os.environ.get("V41_RELEASE_OVERLAY", str(W / "thor" / "overlay_nvfp4")))
REPO_NAME = os.environ.get("V41_RELEASE_REPO", "DeepSeek-V4.1-Flash-1017-U312-Thor")
PRIVATE = REPO_NAME != "DeepSeek-V4.1-Flash-1017-U312-Thor"     # 1017 repo: created public in 12-02 (unchanged)
KEEPSET = os.environ.get("V41_RELEASE_KEEPSET", "3c866f2d")
LICENSE = Path(os.environ.get("V41_SRC", str(Path.home() / "models" / "DeepSeek-V4.1-Flash-1017"))) / "LICENSE"   # the source model's licence


def log(msg):
    print(f"[u312-upload] {time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}", flush=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def retry(fn, what, tries=6, wait=60.0):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            code = getattr(getattr(e, "response", None), "status_code", None)
            transient = code is None or code >= 500 or code in (408, 429)
            if not transient or k == tries - 1:
                raise
            log(f"{what}: transient {type(e).__name__} {code}; retry {k + 1} in {wait * (k + 1):.0f}s")
            time.sleep(wait * (k + 1))


def plan():
    tj = json.load(open(BUILD / "thor.json"))
    assert tj.get("complete") and tj["n_routed_experts"] == 312, "KU312 thor.json not a complete 312 build"
    assert KEEPSET and tj["keepset_sha256"].startswith(KEEPSET), f"keepset differs from the evaluated U312@{KEEPSET}"
    if PRIVATE and tj.get("source_revision") != os.environ.get("V41_REV"):
        raise SystemExit(f"thor.json source_revision {tj.get('source_revision')} != V41_REV {os.environ.get('V41_REV')}")
    files = []
    for p in sorted(BUILD.iterdir()):
        if p.is_file():
            files.append((p, p.name, tj["files"].get(p.name, {}).get("sha256")))
    ov = sorted(p for p in OVERLAY.glob("L*.safetensors"))
    assert len(ov) == 40, f"overlay has {len(ov)} layer files, expected 40"
    for p in ov:
        files.append((p, f"overlay_nvfp4/{p.name}", None))
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--card", help="upload this file as README.md (only after the weights are complete)")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    h = HfApi()
    repo = f"{h.whoami()['name']}/{REPO_NAME}"
    if a.card:
        have = remote_index(h, repo)
        missing = [dst for _, dst, _ in plan() if dst not in have] + [x for x in ("LICENSE", "overlay_nvfp4/MANIFEST.json") if x not in have]
        if missing:
            sys.exit(f"refusing the card: {len(missing)} weight files not in {repo} yet (e.g. {missing[:3]})")
        if "reap_keepset.json" not in have:   # the name cuda/start.sh expects; byte-identical to keepset.json
            retry(lambda: h.upload_file(path_or_fileobj=str(BUILD / "keepset.json"), path_in_repo="reap_keepset.json",
                                        repo_id=repo, commit_message="reap_keepset.json (copy of keepset.json for start.sh)"),
                  "reap_keepset")
        retry(lambda: h.upload_file(path_or_fileobj=a.card, path_in_repo="README.md", repo_id=repo,
                                    commit_message="Model card (S10 measured results)"), "card")
        log(f"card uploaded to {repo}")
        return
    files = plan()
    log(f"{repo}: {len(files)} files, {sum(p.stat().st_size for p, _, _ in files) / 2**30:.1f} GiB")
    if a.dry_run:
        for p, dst, s in files:
            log(f"  {dst} {p.stat().st_size} {'manifest-sha' if s else 'no-manifest'}")
        return
    retry(lambda: h.create_repo(repo, repo_type="model", private=PRIVATE, exist_ok=True), "create_repo")
    if PRIVATE and h.model_info(repo).private is not True:
        log(f"NOTE: {repo} is already public (not changed here)")
    remote = remote_index(h, repo)
    ov_manifest = {}
    for i, (p, dst, want) in enumerate(files):
        size = p.stat().st_size
        r = remote.get(dst)
        if dst.startswith("overlay_nvfp4/") or want:
            got = sha256(p)
            if want and got != want:
                sys.exit(f"STOP: {p} sha256 {got[:16]} != thor.json {want[:16]}")
            if dst.startswith("overlay_nvfp4/"):
                ov_manifest[p.name] = {"bytes": size, "sha256": got}
        else:
            got = None
        if r and ((r.get("sha256") and got and r["sha256"] == got) or (not got and r.get("size") == size)):
            log(f"[{i + 1}/{len(files)}] skip {dst} (already uploaded)")
            continue
        t0 = time.time()
        retry(lambda: h.upload_file(path_or_fileobj=str(p), path_in_repo=dst, repo_id=repo,
                                    commit_message=f"Add {dst}"), dst)
        log(f"[{i + 1}/{len(files)}] {dst} {size / 2**30:.2f} GiB in {time.time() - t0:.0f} s")
    mf = W / "release" / "u312_overlay_manifest.json"
    mf.write_text(json.dumps({"files": ov_manifest}, indent=1))
    retry(lambda: h.upload_file(path_or_fileobj=str(mf), path_in_repo="overlay_nvfp4/MANIFEST.json", repo_id=repo,
                                commit_message="Overlay manifest (bytes + sha256)"), "overlay manifest")
    retry(lambda: h.upload_file(path_or_fileobj=str(LICENSE), path_in_repo="LICENSE", repo_id=repo,
                                commit_message="Add LICENSE"), "LICENSE")
    log("weights DONE (card not uploaded; run with --card)")


def remote_index(h, repo):
    out = {}
    for e in h.list_repo_tree(repo, recursive=True):
        if hasattr(e, "size"):
            lfs = getattr(e, "lfs", None)
            out[e.path] = {"size": e.size, "sha256": (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None))}
    return out



if __name__ == "__main__":
    main()
