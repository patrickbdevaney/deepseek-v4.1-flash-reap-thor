#!/usr/bin/env python3
"""PROTOCOL_V2 (registered tick 163) licence + gating probe: Hub metadata only, no dataset files downloaded.

Writes $V41_WORK/eval_v2/licences.json: per suite repo, card licence, gated flag, last-modified sha, file list sizes.
Run with HF_HUB_CACHE / HF_XET_CACHE pointed into $V41_WORK/eval_v2 (never ~/.cache/huggingface writes)."""
import json, os, sys, time
from pathlib import Path
from huggingface_hub import HfApi

W = Path(os.environ.get("V41_WORK", "/home/patrickd/models/v41-work"))
OUT = W / "eval_v2" / "licences.json"
# suite id -> (repo, protocol licence expectation; None = verify at fetch time)
REPOS = {
    "gpqa_diamond": ("Idavidrein/gpqa", "gated-no-rehost"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "mit"),
    "aime2025": ("MathArena/aime_2025", None),
    "lcb": ("livecodebench/code_generation_lite", None),
    "ifbench": ("allenai/IFBench_test", None),
    "bfcl_v4": ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "apache-2.0"),
    "global_mmlu_lite": ("CohereLabs/Global-MMLU-Lite", "apache-2.0"),
    "mmmu_pro": ("MMMU/MMMU_Pro", None),
    "docvqa": ("lmms-lab/DocVQA", "restricted-research"),
    "chartqa": ("HuggingFaceM4/ChartQA", "gpl-3.0"),
    "aa_lcr": ("ArtificialAnalysis/AA-LCR", "apache-2.0"),
    "mrcr": ("openai/mrcr", "mit"),
    "kernelbench": ("ScalingIntelligence/KernelBench", "mit"),
    "t2_hle": ("cais/hle", "gated-no-rehost"),
    "t2_hmmt_feb_2026": ("MathArena/hmmt_feb_2026", None),
}


def main():
    api = HfApi()
    res = {"probed": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "suites": {}}
    for sid, (repo, expect) in REPOS.items():
        r = {"repo": repo, "protocol_expect": expect}
        try:
            info = api.dataset_info(repo, files_metadata=True)
            cd = (info.card_data.to_dict() if info.card_data else {}) or {}
            r.update(sha=info.sha, gated=info.gated, private=info.private,
                     licence=cd.get("license"), licence_name=cd.get("license_name"),
                     last_modified=str(info.last_modified),
                     n_files=len(info.siblings or []),
                     bytes=sum((s.size or 0) for s in (info.siblings or [])))
        except Exception as e:  # gated/denied/missing: record, never fail the whole probe
            r["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        res["suites"][sid] = r
        print(f"{sid:18s} {repo:52s} lic={r.get('licence')!s:14s} gated={r.get('gated')!s:6s} "
              f"MB={r.get('bytes', 0)/1e6:9.1f} {r.get('error', '')}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
