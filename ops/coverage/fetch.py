#!/usr/bin/env python3
"""Queue item a (coverage), step 1: fetch the subdomain panel sources (CPU + network only).

Pinned revisions and licences: docs/COVERAGE_PLAN.md (probe: $V41_WORK/coverage/probe.json). Reads single parquet
row groups with column projection, never whole files. Each source lands in its own new directory
$V41_WORK/coverage/dl/<source>/ and is recorded (revision, file, row group, rows, bytes, sha256) in
dl/fetch_manifest.json. Resumable: finished outputs are skipped.

  essential_web  one row group from each of N crawl dirs (spread), columns id, text, FDC primary code + labels
  github_code    two passes: (1) read only `language`,`license` for many row groups (cheap), pick rows with a
                 permissive per-file licence, up to PER_LANG per language; (2) read `code,path,repo_name` only for
                 the row groups holding picked rows, keep only those rows
  fw2_<lang>     row group 0 of data/<lang>/train/000_00000.parquet (languages not in S1), up to FW2_ROWS rows

Downloaded data is untrusted: run with `python -I`, under a CPU scope, and only with MemAvailable checked:
  systemd-run --user --scope -p MemoryMax=2G nice -n 19 .venv/bin/python -I ops/coverage/fetch.py [names...]
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
DL = WORK / "coverage" / "dl"
MIN_AVAIL_GIB = 8.0          # refuse to start (or continue) below this MemAvailable
MAX_TOTAL_BYTES = 3 << 30    # hard cap on everything written under DL

EW = dict(repo="EssentialAI/essential-web-v1.0", rev="ce4eccc7e9", n_dirs=12,
          columns=["id", "text", "eai_taxonomy.free_decimal_correspondence.primary"])
GH = dict(repo="codeparrot/github-code-clean", rev="c48d40f9e7", n_files=880, scan_files=24, per_lang=40,
          licences={"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc"})
FW2 = dict(repo="HuggingFaceFW/fineweb-2", rev="af9c13333e", rows=200)
# Not in S1's 20 (ops/s1/fetch.py FW2_LANGS); lower-resource scripts first.
FW2_LANGS = ["swh_Latn", "amh_Ethi", "tam_Taml", "tel_Telu", "mya_Mymr", "khm_Khmr", "kat_Geor", "hye_Armn",
             "sin_Sinh", "yor_Latn", "npi_Deva", "ell_Grek", "guj_Gujr", "zul_Latn", "uzn_Latn", "kaz_Cyrl"]


def mem_avail_gib() -> float:
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) / (1 << 20)
    return 0.0


def guard():
    a = mem_avail_gib()
    if a < MIN_AVAIL_GIB:
        sys.exit(f"[cov-fetch] STOP: MemAvailable {a:.1f} GiB < {MIN_AVAIL_GIB}")
    used = sum(p.stat().st_size for p in DL.rglob("*") if p.is_file())
    if used > MAX_TOTAL_BYTES:
        sys.exit(f"[cov-fetch] STOP: {used/2**30:.2f} GiB written > cap")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(t, dst: Path) -> dict:
    import pyarrow.parquet as pq
    if not dst.exists():
        tmp = dst.with_suffix(".part")
        pq.write_table(t, tmp, compression="zstd")
        os.replace(tmp, dst)
    return {"bytes": dst.stat().st_size, "sha256": sha256(dst)}


def info(api, repo, rev):
    i = api.dataset_info(repo, revision=rev)
    assert not i.gated, (repo, "gated sources are excluded")
    return i


def fetch_essential_web(api, fs) -> dict:
    import pyarrow.parquet as pq
    i = info(api, EW["repo"], EW["rev"])
    out = DL / "essential_web"
    out.mkdir(parents=True, exist_ok=True)
    pq_files = sorted(s.rfilename for s in i.siblings if s.rfilename.endswith(".parquet"))
    dirs = sorted({f.rsplit("/", 1)[0] for f in pq_files})
    step = max(1, len(dirs) // EW["n_dirs"])
    files = {}
    for k, d in enumerate(dirs[::step][:EW["n_dirs"]]):
        guard()
        in_dir = [f for f in pq_files if f.startswith(d + "/")]
        f = in_dir[(k * 37) % len(in_dir)]                     # deterministic, not always file 0
        dst = out / f"{d.split('=')[-1]}_{Path(f).stem}.parquet"
        g = None
        if not dst.exists():
            with fs.open(f"datasets/{EW['repo']}@{i.sha}/{f}", "rb", block_size=1 << 20) as fh:
                pf = pq.ParquetFile(fh)
                g = (k * 3) % pf.metadata.num_row_groups
                t = pf.read_row_group(g, columns=EW["columns"])
            rec = write(t, dst)
            del t
        else:
            rec = {"bytes": dst.stat().st_size, "sha256": sha256(dst)}
        rec.update(file=f, row_group=g)
        files[dst.name] = rec
        print(f"[cov-fetch] essential_web {dst.name} {rec['bytes']/1e6:.1f} MB", flush=True)
    return {"repo": EW["repo"], "revision": i.sha, "licence_live": (i.card_data or {}).get("license"),
            "files": files}


def fetch_github_code(api, fs) -> dict:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    i = info(api, GH["repo"], GH["rev"])
    out = DL / "github_code"
    out.mkdir(parents=True, exist_ok=True)
    base = f"datasets/{GH['repo']}@{i.sha}/data"
    picks_path = out / "picks.json"
    if picks_path.exists():
        picks = json.load(open(picks_path))
    else:
        # pass 1: language + licence only
        counts, picks, lang_seen = {}, [], {}
        stride = GH["n_files"] // GH["scan_files"]
        for k in range(GH["scan_files"]):
            guard()
            fi = (k * stride + 7) % GH["n_files"]
            fname = f"train-{fi:05d}-of-{GH['n_files']:05d}.parquet"
            with fs.open(f"{base}/{fname}", "rb", block_size=1 << 20) as fh:
                pf = pq.ParquetFile(fh)
                for g in range(pf.metadata.num_row_groups):
                    t = pf.read_row_group(g, columns=["language", "license"])
                    langs = t.column("language").to_pylist()
                    lics = t.column("license").to_pylist()
                    for r, (lg, lc) in enumerate(zip(langs, lics)):
                        lang_seen[lg] = lang_seen.get(lg, 0) + 1
                        if lc in GH["licences"] and counts.get(lg, 0) < GH["per_lang"]:
                            counts[lg] = counts.get(lg, 0) + 1
                            picks.append([fname, g, r, lg, lc])
            print(f"[cov-fetch] github scan {fname}: {len(picks)} picks, {len(counts)} langs", flush=True)
        picks = {"picks": picks, "counts": counts, "languages_seen": lang_seen}
        tmp = picks_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(picks))
        os.replace(tmp, picks_path)
    # pass 2: code only for row groups holding picks
    by_rg = {}
    for fname, g, r, lg, lc in picks["picks"]:
        by_rg.setdefault((fname, g), []).append(r)
    files = {}
    for (fname, g), rows in sorted(by_rg.items()):
        dst = out / f"{Path(fname).stem}_rg{g:02d}.parquet"
        if not dst.exists():
            guard()
            with fs.open(f"{base}/{fname}", "rb", block_size=1 << 20) as fh:
                t = pq.ParquetFile(fh).read_row_group(
                    g, columns=["code", "repo_name", "path", "language", "license", "size"])
            t = t.take(pa.array(sorted(rows)))
            assert all(x in GH["licences"] for x in pc.unique(t.column("license")).to_pylist())
            rec = write(t, dst)
        else:
            rec = {"bytes": dst.stat().st_size, "sha256": sha256(dst)}
        rec.update(file=fname, row_group=g, rows=len(rows))
        files[dst.name] = rec
    print(f"[cov-fetch] github_code: {len(files)} row-group files, {sum(f['rows'] for f in files.values())} rows",
          flush=True)
    return {"repo": GH["repo"], "revision": i.sha, "licence_live": (i.card_data or {}).get("license"),
            "per_file_licences_kept": sorted(GH["licences"]), "lang_counts": picks["counts"],
            "languages_seen": picks["languages_seen"], "files": files}


def fetch_fw2(api, fs, lang: str) -> dict:
    import pyarrow.parquet as pq
    i = info(api, FW2["repo"], FW2["rev"])
    out = DL / f"fw2_{lang}"
    f = f"data/{lang}/train/000_00000.parquet"
    path = f"datasets/{FW2['repo']}@{i.sha}/{f}"
    if not fs.exists(path):
        return {"repo": FW2["repo"], "revision": i.sha, "missing": f, "files": {}}
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "rg00000.parquet"
    if not dst.exists():
        guard()
        with fs.open(path, "rb", block_size=1 << 20) as fh:
            t = pq.ParquetFile(fh).read_row_group(0, columns=["id", "text", "language", "language_script", "url"])
        t = t.slice(0, FW2["rows"])
        rec = write(t, dst)
    else:
        rec = {"bytes": dst.stat().st_size, "sha256": sha256(dst)}
    rec.update(file=f, row_group=0)
    return {"repo": FW2["repo"], "revision": i.sha, "licence_live": (i.card_data or {}).get("license"),
            "files": {dst.name: rec}}


def main():
    assert not os.environ.get("HF_XET_HIGH_PERFORMANCE"), "never set HF_XET_HIGH_PERFORMANCE"
    from huggingface_hub import HfApi, HfFileSystem
    api, fs = HfApi(), HfFileSystem()
    DL.mkdir(parents=True, exist_ok=True)
    guard()
    names = sys.argv[1:] or ["essential_web", "github_code"] + [f"fw2_{l}" for l in FW2_LANGS]
    mpath = DL / "fetch_manifest.json"
    man = json.load(open(mpath)) if mpath.exists() else {}
    for name in names:
        t0 = time.time()
        if name == "essential_web":
            rec = fetch_essential_web(api, fs)
        elif name == "github_code":
            rec = fetch_github_code(api, fs)
        elif name.startswith("fw2_"):
            rec = fetch_fw2(api, fs, name[4:])
        else:
            sys.exit(f"unknown source {name}")
        rec["seconds"] = round(time.time() - t0, 1)
        rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        man[name] = rec
        tmp = mpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(man, indent=1))
        os.replace(tmp, mpath)
        mb = sum(f["bytes"] for f in rec["files"].values()) / 1e6
        print(f"[cov-fetch] {name}: {len(rec['files'])} files, {mb:.1f} MB, {rec['seconds']} s"
              + (f" MISSING {rec['missing']}" if rec.get("missing") else ""), flush=True)
    print("[cov-fetch] done", flush=True)


if __name__ == "__main__":
    main()
