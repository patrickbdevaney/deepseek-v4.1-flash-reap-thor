#!/usr/bin/env python3
"""PROTOCOL_V2 step 2a: fetch the small Tier-1 files (each < 12 MB) into $V41_WORK/eval_v2/data/<suite>/hf/.

Explicit file lists (no snapshot of whole repos), pinned to the sha recorded by probe_licences.py. Large sets (LCB,
MMMU-Pro, DocVQA, ChartQA, MRCR) get their own split-selective fetcher. Downloaded files are untrusted data: never
executed, archives not extracted here. Writes a manifest with sha256 per file."""
import hashlib, json, os, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, HfApi

W = Path(os.environ.get("V41_WORK", "/home/patrickd/models/v41-work"))
D = W / "eval_v2" / "data"
LIC = json.loads((W / "eval_v2" / "licences.json").read_text())["suites"]
GMMLU_LANGS = ["en", "zh", "es", "ar", "hi", "ja", "sw"]
BFCL = ["BFCL_v3_simple.json", "BFCL_v3_multiple.json", "BFCL_v3_parallel.json", "BFCL_v3_live_simple.json",
        "BFCL_v3_live_multiple.json"]
FILES = {
    "gpqa_diamond": ["gpqa_diamond.csv", "license.txt"],
    "mmlu_pro": ["data/test-00000-of-00001.parquet"],
    "aime2025": ["data/train-00000-of-00001.parquet"],
    "ifbench": ["data/train-00000-of-00001.parquet"],
    "bfcl_v4": BFCL + [f"possible_answer/{f}" for f in BFCL],
    "global_mmlu_lite": [f"{l}/test-00000-of-00001.parquet" for l in GMMLU_LANGS],
    "aa_lcr": ["AA-LCR_Dataset.csv", "extracted_text/AA-LCR_extracted-text.zip"],
    "kernelbench": ["data/level_1-00000-of-00001.parquet"],
    "t2_hmmt_feb_2026": None,  # file list resolved at run time (tiny repo)
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    api, man, bad = HfApi(), {}, []
    for sid, files in FILES.items():
        repo, rev = LIC[sid]["repo"], LIC[sid].get("sha")
        if files is None:
            files = [s.rfilename for s in api.dataset_info(repo, revision=rev).siblings
                     if s.rfilename.endswith((".parquet", ".csv", ".json", ".jsonl"))]
        out = D / sid / "hf"
        man[sid] = {"repo": repo, "revision": rev, "licence": LIC[sid].get("licence"), "files": {}}
        for fn in files:
            try:
                p = Path(hf_hub_download(repo, fn, repo_type="dataset", revision=rev, local_dir=out))
                man[sid]["files"][fn] = {"bytes": p.stat().st_size, "sha256": sha(p)}
                print(f"{sid:18s} {fn:55s} {p.stat().st_size:>10d}", flush=True)
            except Exception as e:
                bad.append((sid, fn, f"{type(e).__name__}: {str(e)[:160]}"))
                print(f"{sid:18s} {fn:55s} FAILED {bad[-1][2]}", flush=True)
    (W / "eval_v2" / "fetch_small_manifest.json").write_text(json.dumps({"files": man, "failed": bad}, indent=1))
    print("failed:", len(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
