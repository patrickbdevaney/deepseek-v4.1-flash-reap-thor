#!/usr/bin/env python3
"""PROTOCOL_V2 step 2b: split-selective fetch of the large Tier-1 sets into $V41_WORK/eval_v2/data/<suite>/hf/.

Only the files the registered protocol needs (file lists checked against the repo listings at the pinned shas,
tick 164): LCB test6.jsonl (release_v6 additions; window 2025-02-01..2025-05-01 is checked after fetch), MMMU-Pro
standard 10-option, DocVQA validation (DocVQA config only), ChartQA test, MRCR 8-needle. ~2.4 GB.
Downloaded files are untrusted data: never executed, never imported. Manifest with sha256 per file."""
import hashlib, json, os, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

W = Path(os.environ.get("V41_WORK", "/home/patrickd/models/v41-work"))
D = W / "eval_v2" / "data"
LIC = json.loads((W / "eval_v2" / "licences.json").read_text())["suites"]
FILES = {
    "lcb": ["test6.jsonl"],
    "mmmu_pro": [f"standard (10 options)/test-0000{i}-of-00002.parquet" for i in range(2)],
    "docvqa": [f"DocVQA/validation-0000{i}-of-00006.parquet" for i in range(6)],
    "chartqa": ["data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet"],
    "mrcr": ["8needle/8needle_0.parquet", "8needle/8needle_1.parquet"],
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    man, bad = {}, []
    for sid, files in FILES.items():
        repo, rev = LIC[sid]["repo"], LIC[sid].get("sha")
        out = D / sid / "hf"
        man[sid] = {"repo": repo, "revision": rev, "licence": LIC[sid].get("licence"), "files": {}}
        for fn in files:
            try:
                p = Path(hf_hub_download(repo, fn, repo_type="dataset", revision=rev, local_dir=out))
                man[sid]["files"][fn] = {"bytes": p.stat().st_size, "sha256": sha(p)}
                print(f"{sid:10s} {fn:55s} {p.stat().st_size:>11d}", flush=True)
            except Exception as e:
                bad.append((sid, fn, f"{type(e).__name__}: {str(e)[:160]}"))
                print(f"{sid:10s} {fn:55s} FAILED {bad[-1][2]}", flush=True)
    (W / "eval_v2" / "fetch_large_manifest.json").write_text(json.dumps({"files": man, "failed": bad}, indent=1))
    print("failed:", len(bad), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
