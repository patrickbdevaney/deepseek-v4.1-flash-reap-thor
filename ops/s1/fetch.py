#!/usr/bin/env python3
"""S1 data, step 1: fetch licence-clean source slices (CPU + network only).

Every source is read by byte windows (jsonl) or row groups (parquet) from a PINNED dataset revision, so the
download is a few hundred MB instead of tens of GB. Everything lands in its own new directory
$V41_WORK/s1/dl/<source>/ and is recorded (revision, windows, bytes, sha256) in dl/fetch_manifest.json.

Licence policy (docs/S1_DATA.md): permissive only (CC-BY-4.0, Apache-2.0, MIT, ODC-By). Excluded on purpose:
non-commercial, share-alike (Wikipedia, Stack Exchange), clinical-scope, gated or no-train data, eval sets, and any
private transcript or private repo text. Generator models are recorded per source; only openly licensed
generators are accepted (build_corpus.py filters per row where the row carries one).

Run with `python -I` (downloaded data is untrusted), under the CPU memory scope:
  systemd-run --user --scope -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/s1/fetch.py [names...]
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
DL = WORK / "s1" / "dl"

# name -> source description. "windows": jsonl byte windows (count, bytes each), spread evenly over the file.
# "rowgroups": parquet row-group indices (negative = counted from the end).
SOURCES = {
    "nemo2_tool": dict(repo="nvidia/Nemotron-SFT-Agentic-v2", rev="7c80483342", file="data/tool_calling.jsonl",
                       windows=(10, 4 << 20), licence="cc-by-4.0",
                       generator="GPT-OSS-120B / DeepSeek-V3.2 / GLM-4.6 / Qwen3 (per-row metadata.sdg_model)"),
    "nemo2_agent": dict(repo="nvidia/Nemotron-SFT-Agentic-v2", rev="7c80483342", file="data/interactive_agent.jsonl",
                        windows=(10, 8 << 20), licence="cc-by-4.0", generator="DeepSeek-V3.2 (per-row model)"),
    "nemo2_search": dict(repo="nvidia/Nemotron-SFT-Agentic-v2", rev="7c80483342", file="data/search.jsonl",
                         windows=(8, 8 << 20), licence="cc-by-4.0", generator="per-row metadata"),
    "nemo1_tool": dict(repo="nvidia/Nemotron-Agentic-v1", rev="650d590978", file="data/tool_calling.jsonl",
                       windows=(8, 4 << 20), licence="cc-by-4.0 (per-row licence field checked)",
                       generator="Qwen3-235B-A22B-Thinking/Instruct-2507"),
    "nemo1_agent": dict(repo="nvidia/Nemotron-Agentic-v1", rev="650d590978", file="data/interactive_agent.jsonl",
                        windows=(6, 4 << 20), licence="cc-by-4.0", generator="per-row"),
    "swe_rebench": dict(repo="nebius/SWE-rebench-openhands-trajectories", rev="35455389ab", file="trajectories.parquet",
                        rowgroups=[5], keep_rows=900, extra_files=["tools.json", "LICENSE"],
                        columns=["trajectory_id", "instance_id", "repo", "trajectory", "resolved", "exit_status"],
                        licence="cc-by-4.0", generator="Qwen3-Coder-480B-A35B-Instruct (OpenHands 0.54)"),
    "aya": dict(repo="CohereLabs/aya_dataset", rev="f9ea04583f", file="data/train-00000-of-00001.parquet",
                whole=True, licence="apache-2.0", generator="human-written (Aya annotators)"),
    "fineweb_edu": dict(repo="HuggingFaceFW/fineweb-edu", rev="87f09149ef", file="sample/10BT/000_00000.parquet",
                        rowgroups=[37, 211, 409, 655], licence="odc-by", generator="human (web)"),
    "fineweb": dict(repo="HuggingFaceFW/fineweb", rev=None, file="sample/10BT/000_00000.parquet",
                    rowgroups=[101, 503], licence="odc-by", generator="human (web)"),
    "mintaka": dict(url="https://raw.githubusercontent.com/amazon-science/mintaka/"
                        "b6146ffb41562803c45df3c028b4cdad8c09dd4d/data/mintaka_train.json",
                    licence="cc-by-4.0", generator="human-written (Amazon crowd)"),
}
# fineweb-2, zh first then broad coverage across scripts. Row groups are ~1000 docs each.
FW2_LANGS = {"cmn_Hani": [11, 403, 977, 1501], "jpn_Jpan": [17, 811], "kor_Hang": [23, 901], "rus_Cyrl": [29],
             "ukr_Cyrl": [31], "arb_Arab": [37], "fas_Arab": [41], "heb_Hebr": [43], "hin_Deva": [47],
             "ben_Beng": [53], "tha_Thai": [59], "vie_Latn": [61], "ind_Latn": [67], "tur_Latn": [71],
             "deu_Latn": [73], "fra_Latn": [79], "spa_Latn": [83], "por_Latn": [89], "ita_Latn": [97],
             "pol_Latn": [101]}
for _l, _rg in FW2_LANGS.items():
    SOURCES[f"fw2_{_l}"] = dict(repo="HuggingFaceFW/fineweb-2", rev="af9c13333e", file=f"data/{_l}/train/000_00000.parquet",
                                rowgroups=_rg, licence="odc-by", generator="human (web)")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def full_rev(api, repo, rev):
    return api.dataset_info(repo, revision=rev).sha


def fetch_one(name: str, s: dict, api, fs) -> dict:
    out = DL / name
    out.mkdir(parents=True, exist_ok=True)
    rec = {k: v for k, v in s.items() if k not in ("columns",)}
    if "url" in s:
        dst = out / Path(s["url"]).name
        if not dst.exists():
            urllib.request.urlretrieve(s["url"], dst.with_suffix(".part"))
            os.replace(dst.with_suffix(".part"), dst)
        rec["files"] = {dst.name: {"bytes": dst.stat().st_size, "sha256": sha256(dst)}}
        return rec
    rev = full_rev(api, s["repo"], s["rev"])
    rec["revision"] = rev
    info = api.dataset_info(s["repo"], revision=rev)
    rec["licence_live"] = (info.card_data or {}).get("license")
    rec["gated"] = info.gated
    assert not info.gated, (name, "gated sources are excluded")
    path = f"datasets/{s['repo']}@{rev}/{s['file']}"
    files = {}
    if "windows" in s:
        n, size = s["windows"]
        total = fs.info(path)["size"]
        for k in range(n):
            dst = out / f"w{k:02d}.jsonl"
            if not dst.exists():
                off = int(total * (k + 0.5) / n)
                with fs.open(path, "rb", block_size=size) as fh:
                    fh.seek(off)
                    b = fh.read(size)
                lines = b.split(b"\n")[1:-1]               # drop the partial first and last line
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(b"\n".join(lines) + b"\n")
                os.replace(tmp, dst)
            files[dst.name] = {"bytes": dst.stat().st_size, "sha256": sha256(dst), "file_bytes": total}
    elif s.get("whole"):
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(s["repo"], s["file"], repo_type="dataset", revision=rev, local_dir=out)
        files[s["file"]] = {"bytes": Path(p).stat().st_size, "sha256": sha256(Path(p))}
    else:
        import pyarrow.parquet as pq
        with fs.open(path, "rb", block_size=1 << 20) as fh:
            pf = pq.ParquetFile(fh)
            nrg = pf.metadata.num_row_groups
            for g in s["rowgroups"]:
                g = g % nrg
                dst = out / f"rg{g:05d}.parquet"
                if not dst.exists():
                    t = pf.read_row_group(g, columns=s.get("columns"))
                    if s.get("keep_rows"):
                        t = t.slice(0, s["keep_rows"])
                    pq.write_table(t, dst.with_suffix(".part"))
                    os.replace(dst.with_suffix(".part"), dst)
                files[dst.name] = {"bytes": dst.stat().st_size, "sha256": sha256(dst), "row_group": g}
    from huggingface_hub import hf_hub_download
    for ef in s.get("extra_files", []):
        p = Path(hf_hub_download(s["repo"], ef, repo_type="dataset", revision=rev, local_dir=out))
        files[ef] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    rec["files"] = files
    return rec


def main():
    assert not os.environ.get("HF_XET_HIGH_PERFORMANCE"), "never set HF_XET_HIGH_PERFORMANCE"
    from huggingface_hub import HfApi, HfFileSystem
    api, fs = HfApi(), HfFileSystem()
    if SOURCES["fineweb"]["rev"] is None:
        SOURCES["fineweb"]["rev"] = api.dataset_info("HuggingFaceFW/fineweb").sha
    names = sys.argv[1:] or list(SOURCES)
    DL.mkdir(parents=True, exist_ok=True)
    mpath = DL / "fetch_manifest.json"
    man = json.load(open(mpath)) if mpath.exists() else {}
    for name in names:
        t0 = time.time()
        rec = fetch_one(name, SOURCES[name], api, fs)
        rec["seconds"] = round(time.time() - t0, 1)
        rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        man[name] = rec
        tmp = mpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(man, indent=1))
        os.replace(tmp, mpath)
        mb = sum(f["bytes"] for f in rec["files"].values()) / 1e6
        print(f"[fetch] {name}: {len(rec['files'])} files, {mb:.1f} MB, {rec['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
