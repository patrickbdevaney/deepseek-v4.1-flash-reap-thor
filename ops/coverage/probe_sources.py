#!/usr/bin/env python3
"""Queue item a (coverage), fetch prep: probe the panel sources WITHOUT downloading data.

Reads only the HF API file listing and parquet footers (schema, row-group counts and byte sizes) at the pinned
revisions in docs/COVERAGE_PLAN.md, so the real fetch can be sized against the NVMe 60 GiB floor and the field
names the plan leaves open (FDC topic label, per-file licence) are confirmed before any row is read.
Output: $V41_WORK/coverage/probe.json (small). Run with `python -I` under a CPU scope:
  systemd-run --user --scope -p MemoryMax=1G nice -n 19 .venv/bin/python -I ops/coverage/probe_sources.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
OUT = WORK / "coverage" / "probe.json"
SOURCES = {
    "essential_web": ("EssentialAI/essential-web-v1.0", "ce4eccc7e9"),
    "github_code_clean": ("codeparrot/github-code-clean", "c48d40f9e7"),
    "fineweb2": ("HuggingFaceFW/fineweb-2", "af9c13333e"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "b189ec765a"),
    "global_mmlu": ("CohereLabs/Global-MMLU", "0e619dbeb3"),
}
MAX_FOOTERS = 2  # parquet footers read per source


def main():
    assert not os.environ.get("HF_XET_HIGH_PERFORMANCE"), "never set HF_XET_HIGH_PERFORMANCE"
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    api, fs = HfApi(), HfFileSystem()
    res = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    for name, (repo, rev) in SOURCES.items():
        r = {"repo": repo}
        try:
            info = api.dataset_info(repo, revision=rev, files_metadata=False)
            r["revision"] = info.sha
            r["gated"] = info.gated
            r["licence_live"] = (info.card_data or {}).get("license")
            files = [s.rfilename for s in (info.siblings or [])]
            pq_files = [f for f in files if f.endswith(".parquet")]
            r["n_files"], r["n_parquet"] = len(files), len(pq_files)
            r["other_files_head"] = [f for f in files if not f.endswith(".parquet")][:20]
            r["parquet_head"] = pq_files[:10]
            # directory prefixes (config / language / topic split)
            r["parquet_dirs"] = sorted({f.rsplit("/", 1)[0] for f in pq_files})[:400]
            r["n_parquet_dirs"] = len({f.rsplit("/", 1)[0] for f in pq_files})
            footers = []
            for f in pq_files[:MAX_FOOTERS]:
                path = f"datasets/{repo}@{info.sha}/{f}"
                size = fs.info(path)["size"]
                with fs.open(path, "rb", block_size=1 << 20) as fh:
                    md = pq.ParquetFile(fh).metadata
                    sch = md.schema.to_arrow_schema()
                    rgb = [md.row_group(i).total_byte_size for i in range(md.num_row_groups)]
                    footers.append({"file": f, "bytes": size, "rows": md.num_rows,
                                    "row_groups": md.num_row_groups,
                                    "rg_bytes_uncompressed_max": max(rgb) if rgb else 0,
                                    "schema": [f"{x.name}: {x.type}" for x in sch]})
            r["footers"] = footers
        except Exception as e:  # recorded, not fatal: the probe is informational
            r["error"] = f"{type(e).__name__}: {e}"[:500]
        res[name] = r
        print(f"[probe] {name}: {r.get('n_parquet')} parquet, err={r.get('error')}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, OUT)
    print(f"[probe] wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
