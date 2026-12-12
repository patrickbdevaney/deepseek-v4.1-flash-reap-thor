#!/usr/bin/env python3
"""Coverage panel v2, step 1: fetch the v2 sources (CPU + network only). Design: docs/COVERAGE_PLAN_V2.md.

Every source is pinned by revision (SOURCES; the full sha resolved at fetch is recorded), ungated (asserted), and
read by column projection / byte ranges / streaming, never as whole files. Each source lands in its own new
directory $V41_WORK/coverage/v2/dl/<source>/ and is recorded in dl/fetch_manifest.json (revision, licence, files,
bytes, sha256, seconds; DL = Seagate v41_cov2/dl by default, NVMe is at its floor). Resumable: a source whose output exists is skipped.

  ew_scan   essential-web pass 1: id + FDC primary code + document_type_v2 code of EW_FILES files (all row groups),
            per class the EW_KEEP smallest sha1("essential_web:"+id) docs not in the exclusion set; class counts
  ew_text   essential-web pass 2: text + labels only for the row groups that hold picked docs, keep those rows
  code      bigcode/commitpackft (+ bigcode/commitpack for languages only there): byte-range windows of
            data/<lang>/*.jsonl; rows with a permissive per-row licence only, <= 1 per repo
  fw2       fineweb-2: first test-split parquet (train if no test) row group 0 of each v2 language, id + text only
  pile      common-pile/* genres: a few files streamed, per-doc licence in the allowlist only
  extra     OASST2 (validation parquet), irishman ABC (validation.json), PubChem CID-SMILES-title (one row group)

Downloaded data is untrusted: run with python -I, under a CPU scope:
  systemd-run --user --scope -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/coverage/v2_fetch.py [names...]
"""
from __future__ import annotations

import gzip
import hashlib
import heapq
import io
import ast
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
# raw downloads live on the Seagate (NVMe is at its 60 GiB floor); override with V2_DL
SG = Path("/media/patrickd/Seagate Portable Drive")
DL = Path(os.environ.get("V2_DL", SG / "v41_cov2" / "dl"))
MIN_AVAIL_GIB = 6.0
MAX_TOTAL_BYTES = 2 << 30          # hard cap on everything written under DL (NVMe floor rule)
MIN_NVME_FREE_GIB = 61.0

# revision prefixes from the 2026-12-07 probe; the full sha is resolved and recorded at fetch
SOURCES = {
    "essential_web": ("EssentialAI/essential-web-v1.0", "ce4eccc7e9"),
    "fineweb2": ("HuggingFaceFW/fineweb-2", "af9c13333e"),
    "commitpackft": ("bigcode/commitpackft", "fc56fe33c0"),
    "commitpack": ("bigcode/commitpack", "5eee2c845b"),
    "oasst2": ("OpenAssistant/oasst2", "179dd21fc5"),
    "irishman": ("sander-wood/irishman", "30902e69ca"),
    "pubchem": ("barkingpuppy/pubchem-cid-smiles-title-inchikey-28M", "70450b8b52"),
    "cp_caselaw": ("common-pile/caselaw_access_project", "3c2cb5080b"),
    "cp_regulations": ("common-pile/regulations", "d1a63eef07"),
    "cp_uspto": ("common-pile/uspto", "e8b9753815"),
    "cp_pubmed": ("common-pile/pubmed", "648b8cfc93"),
    "cp_arxiv": ("common-pile/arxiv_papers", "963fe980c5"),
    "cp_youtube": ("common-pile/youtube", "1c521ef383"),
    "cp_ubuntu_irc": ("common-pile/ubuntu_irc", "35a9ef530c"),
    "cp_uk_hansard": ("common-pile/uk_hansard", "05eeb43c65"),
    "cp_usgpo": ("common-pile/usgpo", "0b314ed371"),
    "cp_gutenberg": ("common-pile/project_gutenberg", "01dc90a500"),
    "cp_pre1929": ("common-pile/pre_1929_books", "a158135b47"),
    "cp_loc": ("common-pile/library_of_congress", "efa378ea3f"),
    "cp_doab": ("common-pile/doab", "89e7a35935"),
    "cp_libretexts": ("common-pile/libretexts", "d4ce4b1edf"),
    "cp_foodista": ("common-pile/foodista", "f842906889"),
    "cp_news": ("common-pile/news", "13e76bdc8d"),
    "cp_bhl": ("common-pile/biodiversity_heritage_library", "ad1bbb00d5"),
    "cp_peps": ("common-pile/python_enhancement_proposals", "f932757e3e"),
    "cp_dpi": ("common-pile/data_provenance_initiative", "1fa084d36c"),
}

# ---------------------------------------------------------------- essential-web
EW_FILES = 100          # files scanned in pass 1 (all row groups each, ~8 x 10k docs per file)
EW_KEEP = 12            # smallest-hash candidates kept per class
EW_COLS1 = ["id", "eai_taxonomy.free_decimal_correspondence.primary.code",
            "eai_taxonomy.document_type_v2.primary.code"]
EW_COLS2 = ["id", "text", "eai_taxonomy.free_decimal_correspondence.primary",
            "eai_taxonomy.document_type_v2.primary"]

# ---------------------------------------------------------------- code (commitpack names; v1 github-code langs excluded)
CODE_LANGS = [
    # owner-named gaps
    "kotlin", "swift", "dart", "r", "elixir", "erlang", "ocaml", "zig", "solidity", "ada", "common-lisp", "clojure",
    "f#", "nix", "glsl", "cuda", "cobol", "prolog", "matlab", "octave",
    # proof assistants / functional / logic
    "coq", "lean", "isabelle", "agda", "idris", "standard-ml", "racket", "scheme", "emacs-lisp", "purescript", "elm",
    # general purpose, scripting, systems
    "objective-c++", "groovy", "coffeescript", "smalltalk", "nimrod", "crystal", "haxe", "vala", "pascal", "forth",
    "apl", "tcl", "awk", "fish", "perl6", "pony", "factor", "cython",
    # web front-end
    "vue", "jsx", "scss", "less", "sass",
    # scientific / statistical / CAS
    "mathematica", "maple", "sage", "stata", "sas", "scilab", "gnuplot", "modelica",
    # GPU / compiler / low level
    "opencl", "hlsl", "metal", "llvm",
    # games / embedded / CAD / CNC
    "gdscript", "unrealscript", "sourcepawn", "arduino", "openscad", "g-code",
    # query / transform
    "xquery", "xslt", "sparql", "smt",
]
FMT_LANGS = ["json", "yaml", "toml", "xml", "csv", "ini", "graphql", "protocol-buffer", "thrift", "turtle",
             "restructuredtext", "asciidoc", "org", "groff", "graphviz-dot", "svg"]
HDL_LANGS = ["systemverilog", "bluespec"]
MUSIC_LANGS = ["lilypond"]
COMMITPACK_ONLY = {"cobol", "prolog", "matlab", "octave", "coq"}
CODE_KEEP = 24
CODE_TOPUP_BELOW = 12
CODE_WINDOWS = 6
CODE_WIN_BYTES = 1 << 20
PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0", "0bsd", "zlib",
              "bsl-1.0"}

# ---------------------------------------------------------------- fineweb-2 (36 v1 languages excluded)
FW2_LANGS = """mal_Mlym kan_Knda pan_Guru ory_Orya lao_Laoo bod_Tibt div_Thaa ike_Cans syc_Syrc cop_Copt tzm_Tfng sat_Olck
nqo_Nkoo chr_Cher yue_Hani ydd_Hebr grc_Grek hyw_Armn tir_Ethi dzo_Tibt shn_Mymr asm_Beng mar_Deva san_Deva mai_Deva
urd_Arab pbt_Arab ary_Arab arz_Arab ckb_Arab snd_Arab uig_Arab azb_Arab bul_Cyrl srp_Cyrl mkd_Cyrl bel_Cyrl kir_Cyrl
tat_Cyrl bak_Cyrl khk_Cyrl tgk_Cyrl chv_Cyrl sah_Cyrl oss_Cyrl nld_Latn swe_Latn dan_Latn nob_Latn fin_Latn ekk_Latn
lvs_Latn lit_Latn ces_Latn slk_Latn slv_Latn hrv_Latn hun_Latn ron_Latn cat_Latn eus_Latn glg_Latn gle_Latn cym_Latn
isl_Latn mlt_Latn als_Latn bos_Latn ltz_Latn fao_Latn fry_Latn gla_Latn bre_Latn oci_Latn ast_Latn lat_Latn epo_Latn
hau_Latn ibo_Latn som_Latn kin_Latn lin_Latn wol_Latn gaz_Latn tsn_Latn xho_Latn sot_Latn nya_Latn plt_Latn bam_Latn
ewe_Latn twi_Latn lug_Latn run_Latn fuv_Latn fil_Latn ceb_Latn jav_Latn sun_Latn zsm_Latn azj_Latn tuk_Latn ilo_Latn
war_Latn smo_Latn mri_Latn haw_Latn fij_Latn ton_Latn quy_Latn gug_Latn ayr_Latn hat_Latn quc_Latn yua_Latn
nhe_Latn""".split()
FW2_KEEP = 48

# ---------------------------------------------------------------- common pile (per-doc licence allowlist)
# key -> (source key, n files sampled, docs per file, min chars, kind)
PILE = {
    "caselaw": ("cp_caselaw", 4, 8, 1500, "text"),
    "regulations": ("cp_regulations", 4, 8, 1500, "text"),
    "uspto": ("cp_uspto", 3, 10, 1500, "text"),
    "pubmed": ("cp_pubmed", 4, 8, 3000, "text"),
    "arxiv": ("cp_arxiv", 4, 8, 3000, "text"),
    "youtube": ("cp_youtube", 4, 8, 1500, "text"),
    "ubuntu_irc": ("cp_ubuntu_irc", 4, 8, 1500, "text"),
    "uk_hansard": ("cp_uk_hansard", 4, 8, 1500, "text"),
    "usgpo": ("cp_usgpo", 4, 8, 1500, "text"),
    "gutenberg": ("cp_gutenberg", 4, 8, 3000, "text"),
    "pre1929": ("cp_pre1929", 4, 8, 3000, "text"),
    "loc_books": ("cp_loc", 4, 8, 3000, "text"),
    "doab": ("cp_doab", 4, 8, 3000, "text"),
    "libretexts": ("cp_libretexts", 1, 32, 1500, "text"),
    "foodista": ("cp_foodista", 4, 8, 800, "text"),
    "news": ("cp_news", 8, 4, 1500, "text"),
    "bhl": ("cp_bhl", 4, 8, 1500, "text"),
    "peps": ("cp_peps", 1, 32, 1500, "text"),
    "dpi": ("cp_dpi", 6, 40, 200, "dpi"),
    # long-context and proof strata
    "long_books": ("cp_gutenberg", 4, 3, 80_000, "text"),
    "long_papers": ("cp_arxiv", 6, 2, 80_000, "text"),
    "proof_nl": ("cp_arxiv", 6, 6, 3000, "proof"),
}
LIC_OK = [re.compile(p, re.I) for p in (r"^public domain$", r"creative commons zero", r"^creative commons - attribution - ",
                                        r"^mit license", r"^apache 2", r"^bsd", r"^open parliament licence",
                                        r"^open government licence")]
LIC_BAD = re.compile(r"share-?alike|non-?commercial|no-?deriv|\bnc\b|\bsa\b|\bnd\b", re.I)
PROOF = re.compile(r"(?m)^[ \t>*_]*(\\begin\{proof\}|Proof[.:])")


def lic_ok(lic) -> bool:
    ls = lic if isinstance(lic, list) else [lic]
    if not ls:
        return False
    for x in ls:
        if not isinstance(x, str) or not x or LIC_BAD.search(x) or not any(p.search(x) for p in LIC_OK):
            return False
    return True


# ---------------------------------------------------------------------------------------------------------- utils
def mem_avail_gib() -> float:
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) / (1 << 20)
    return 0.0


def guard():
    a = mem_avail_gib()
    if a < MIN_AVAIL_GIB:
        sys.exit(f"[v2-fetch] STOP: MemAvailable {a:.1f} GiB < {MIN_AVAIL_GIB}")
    if str(DL).startswith(str(WORK)):                  # only when writing to the NVMe (never statvfs the Seagate)
        st = os.statvfs(str(WORK))
        free = st.f_bavail * st.f_frsize / 2**30
        if free < MIN_NVME_FREE_GIB:
            sys.exit(f"[v2-fetch] STOP: NVMe free {free:.1f} GiB < {MIN_NVME_FREE_GIB}")
    used = sum(p.stat().st_size for p in DL.rglob("*") if p.is_file())
    if used > MAX_TOTAL_BYTES:
        sys.exit(f"[v2-fetch] STOP: {used / 2**30:.2f} GiB written > cap")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hkey(src: str, did: str) -> str:
    return hashlib.sha1(f"{src}:{did}".encode()).hexdigest()


def write_jsonl(dst: Path, recs) -> dict:
    tmp = dst.with_suffix(".part")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, dst)
    return {"bytes": dst.stat().st_size, "sha256": sha256(dst)}


_INFO = {}


def info(api, key):
    if key not in _INFO:
        repo, rev = SOURCES[key]
        i = api.dataset_info(repo, revision=rev, files_metadata=True)
        assert not i.gated, (repo, "gated sources are excluded")
        _INFO[key] = i
    return _INFO[key]


def src_rec(api, key) -> dict:
    i = info(api, key)
    return {"repo": SOURCES[key][0], "revision": i.sha, "licence_live": (i.card_data or {}).get("license"),
            "gated": i.gated}


def used_ids():
    """(source, id) of every doc in any corpus rows.jsonl under $W, the v1 coverage panel INCLUDED."""
    import glob
    used = set()
    files = sorted(set(glob.glob(str(WORK / "*" / "rows.jsonl")) + glob.glob(str(WORK / "*" / "*" / "rows.jsonl"))
                       + glob.glob(str(WORK / "*" / "*" / "*" / "rows.jsonl"))))
    for f in files:
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            for d in r.get("docs") or []:
                if isinstance(d, dict) and "source" in d and "id" in d:
                    used.add((str(d["source"]), str(d["id"])))
    return used, files


# ---------------------------------------------------------------------------------------------------------- essential-web
def ew_scan(api, fs) -> dict:
    import pyarrow.parquet as pq
    out = DL / "essential_web"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "scan.json"
    if dst.exists():
        return json.load(open(out / "scan_rec.json"))
    used, _ = used_ids()
    i = info(api, "essential_web")
    files = sorted(s.rfilename for s in i.siblings if s.rfilename.endswith(".parquet"))
    stride = len(files) // EW_FILES
    pick = [files[(k * stride + 17) % len(files)] for k in range(EW_FILES)]
    counts = Counter()
    heaps = defaultdict(list)
    n_docs = n_used = 0
    t0 = time.time()
    for fi, f in enumerate(pick):
        guard()
        with fs.open(f"datasets/{SOURCES['essential_web'][0]}@{i.sha}/{f}", "rb", block_size=1 << 20) as fh:
            pf = pq.ParquetFile(fh)
            for g in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(g, columns=EW_COLS1)
                ids = t.column("id").to_pylist()
                tax = t.column("eai_taxonomy").to_pylist()
                for r, (did, x) in enumerate(zip(ids, tax)):
                    n_docs += 1
                    did = str(did)
                    if ("essential_web", did) in used:
                        n_used += 1
                        continue
                    code = (((x or {}).get("free_decimal_correspondence") or {}).get("primary") or {}).get("code") or ""
                    dt = (((x or {}).get("document_type_v2") or {}).get("primary") or {}).get("code") or ""
                    key = hkey("essential_web", did)
                    item = (-int(key[:15], 16), key, f, g, r)
                    cls = []
                    if len(code) >= 3 and code[:3].isdigit():
                        cls += [f"fdc3:{code[:3]}", f"fdc:{code[:2]}"]
                    if dt:
                        cls.append(f"doctype:{dt}")
                    for c in cls:
                        counts[c] += 1
                        h = heaps[c]
                        if len(h) < EW_KEEP:
                            heapq.heappush(h, item)
                        elif item[0] > h[0][0]:
                            heapq.heapreplace(h, item)
        print(f"[v2-fetch] ew_scan {fi + 1}/{len(pick)} {f} docs {n_docs:,} classes {len(counts)} "
              f"({time.time() - t0:.0f} s)", flush=True)
    cand = {c: [[k, f, g, r] for _, k, f, g, r in sorted(h, key=lambda x: x[1])] for c, h in heaps.items()}
    scan = {"files": pick, "n_docs": n_docs, "n_excluded_used": n_used, "counts": dict(counts), "keep": EW_KEEP,
            "candidates": cand}
    rec = write_jsonl(dst.with_suffix(".jsonl"), [scan])
    os.replace(dst.with_suffix(".jsonl"), dst)
    rec.update(src_rec(api, "essential_web"), stage="scan", n_docs=n_docs, seconds=round(time.time() - t0, 1))
    (out / "scan_rec.json").write_text(json.dumps(rec, indent=1))
    return rec


def ew_text(api, fs, min_count: int = 8) -> dict:
    """pass 2: text for the candidates of every class with >= min_count scanned docs."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = DL / "essential_web"
    dst = out / "picks.parquet"
    if dst.exists():
        return json.load(open(out / "text_rec.json"))
    scan = json.load(open(out / "scan.json"))
    i = info(api, "essential_web")
    need = defaultdict(set)
    for c, lst in scan["candidates"].items():
        if scan["counts"][c] >= min_count:
            for k, f, g, r in lst:
                need[(f, g)].add(r)
    print(f"[v2-fetch] ew_text: {sum(len(v) for v in need.values()):,} rows in {len(need)} row groups", flush=True)
    t0 = time.time()
    tables = []
    by_file = defaultdict(list)
    for (f, g), rows in need.items():
        by_file[f].append((g, rows))
    for n, f in enumerate(sorted(by_file)):
        guard()
        with fs.open(f"datasets/{SOURCES['essential_web'][0]}@{i.sha}/{f}", "rb", block_size=1 << 20) as fh:
            pf = pq.ParquetFile(fh)
            for g, rows in sorted(by_file[f]):
                t = pf.read_row_group(g, columns=EW_COLS2).take(pa.array(sorted(rows)))
                t = t.append_column("src_file", pa.array([f] * t.num_rows)).append_column(
                    "src_rg", pa.array([g] * t.num_rows, pa.int32()))
                tables.append(t)
        if n % 10 == 0:
            print(f"[v2-fetch] ew_text file {n + 1}/{len(by_file)} ({time.time() - t0:.0f} s)", flush=True)
    t = pa.concat_tables(tables)
    tmp = dst.with_suffix(".part")
    pq.write_table(t, tmp, compression="zstd")
    os.replace(tmp, dst)
    rec = {"bytes": dst.stat().st_size, "sha256": sha256(dst), "rows": t.num_rows, "row_groups": len(need),
           "min_count": min_count, **src_rec(api, "essential_web"), "stage": "text",
           "seconds": round(time.time() - t0, 1)}
    (out / "text_rec.json").write_text(json.dumps(rec, indent=1))
    return rec


# ---------------------------------------------------------------------------------------------------------- code
def _windows(fs, path, size):
    if size <= CODE_WINDOWS * CODE_WIN_BYTES:
        with fs.open(path, "rb", block_size=1 << 20) as fh:
            yield fh.read().decode("utf-8", "replace"), True
        return
    with fs.open(path, "rb", block_size=1 << 20) as fh:
        for j in range(CODE_WINDOWS):
            off = size * j // CODE_WINDOWS
            fh.seek(off)
            yield fh.read(CODE_WIN_BYTES).decode("utf-8", "replace"), off == 0


def fetch_code(api, fs, lang: str, top_up: bool = False) -> dict:
    """top_up: second pass for languages with < CODE_TOPUP_BELOW picks: bigcode/commitpack (the unfiltered parent,
    far larger), up to 4 files x CODE_WINDOWS windows, written to <lang>.cp.jsonl (the builder merges, 1 per repo)."""
    key = "commitpack" if (lang in COMMITPACK_ONLY or top_up) else "commitpackft"
    out = DL / "code"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{lang.replace('#', 'sharp')}{'.cp' if top_up and lang not in COMMITPACK_ONLY else ''}.jsonl"
    if top_up and lang in COMMITPACK_ONLY:
        dst = out / f"{lang}.cp.jsonl"
    i = info(api, key)
    files = sorted((s.rfilename, s.size) for s in i.siblings
                   if s.rfilename.startswith(f"data/{lang}/") and s.rfilename.endswith(".jsonl"))
    if not files:
        return {"lang": lang, "missing": True, **src_rec(api, key)}
    if dst.exists():
        return {"lang": lang, "bytes": dst.stat().st_size, "sha256": sha256(dst), **src_rec(api, key), "cached": True}
    guard()
    recs, repos, seen, lic_seen = [], set(), set(), Counter()
    for f, size in files[:(4 if top_up else 2)]:
        for text, first in _windows(fs, f"datasets/{SOURCES[key][0]}@{i.sha}/{f}", size):
            lines = text.split("\n")
            if not first:
                lines = lines[1:]
            for ln in lines[:-1] if len(lines) > 1 else lines:
                try:
                    r = json.loads(ln)
                except Exception:  # noqa: BLE001
                    continue
                lic = str(r.get("license") or "").lower()
                lic_seen[lic] += 1
                if lic not in PERMISSIVE:
                    continue
                x = r.get("new_contents") or ""
                if not (600 <= len(x) <= 100_000):
                    continue
                repo = str(r.get("repos") or "").split(",")[0]
                h = hashlib.sha1(re.sub(r"\s+", " ", x).encode()).hexdigest()
                if repo in repos or h in seen:
                    continue
                repos.add(repo); seen.add(h)
                recs.append({"id": f"{r.get('commit')}:{r.get('new_file')}", "repo": repo, "license": lic,
                             "lang": r.get("lang"), "text": x, "file": f})
                if len(recs) >= CODE_KEEP:
                    break
            if len(recs) >= CODE_KEEP:
                break
        if len(recs) >= CODE_KEEP:
            break
    rec = write_jsonl(dst, recs)
    return {"lang": lang, "n": len(recs), "licences_seen": dict(lic_seen.most_common(12)), **rec, **src_rec(api, key)}


# ---------------------------------------------------------------------------------------------------------- fineweb-2
def fetch_fw2(api, fs, lang: str) -> dict:
    import pyarrow.parquet as pq
    out = DL / f"fw2_{lang}"
    dst = out / "rg0.parquet"
    i = info(api, "fineweb2")
    if dst.exists():
        return {"bytes": dst.stat().st_size, "sha256": sha256(dst), **src_rec(api, "fineweb2"), "cached": True}
    files = {}
    for split in ("test", "train"):
        files[split] = sorted(s.rfilename for s in i.siblings
                              if s.rfilename.startswith(f"data/{lang}/{split}/") and s.rfilename.endswith(".parquet"))
    split = "test" if files["test"] else "train"
    if not files[split]:
        return {"missing": f"data/{lang}", **src_rec(api, "fineweb2")}
    f = files[split][0]
    guard()
    out.mkdir(parents=True, exist_ok=True)
    with fs.open(f"datasets/{SOURCES['fineweb2'][0]}@{i.sha}/{f}", "rb", block_size=1 << 20) as fh:
        t = pq.ParquetFile(fh).read_row_group(0, columns=["id", "text"])
    t = t.slice(0, 4 * FW2_KEEP)
    tmp = dst.with_suffix(".part")
    pq.write_table(t, tmp, compression="zstd")
    os.replace(tmp, dst)
    return {"file": f, "split": split, "rows": t.num_rows, "bytes": dst.stat().st_size, "sha256": sha256(dst),
            **src_rec(api, "fineweb2")}


# ---------------------------------------------------------------------------------------------------------- common pile
def _iter_docs(fs, path):
    """jsonl(.gz) / json(.gz) / parquet -> dict docs, streamed."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        with fs.open(path, "rb", block_size=1 << 20) as fh:
            pf = pq.ParquetFile(fh, buffer_size=1 << 20, pre_buffer=False)   # page-streamed: 123 MB RSS measured
            cols = [c for c in pf.schema_arrow.names if c in ("id", "text", "metadata", "title")]
            # small batches: some common-pile row groups decompress to several GB (USPTO oom-killed at MemoryMax 6G)
            for b in pf.iter_batches(batch_size=16, row_groups=[0], columns=cols):
                yield from b.to_pylist()
        return
    with fs.open(path, "rb", block_size=1 << 20) as fh:
        stream = gzip.GzipFile(fileobj=fh) if path.endswith(".gz") else fh
        for line in io.TextIOWrapper(stream, encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line or line[0] != "{":
                continue
            try:
                yield json.loads(line)
            except Exception:  # noqa: BLE001
                continue


def fetch_pile(api, fs, name: str) -> dict:
    key, n_files, per_file, min_chars, kind = PILE[name]
    out = DL / "pile"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{name}.jsonl"
    i = info(api, key)
    if dst.exists():
        return {"bytes": dst.stat().st_size, "sha256": sha256(dst), **src_rec(api, key), "cached": True}
    files = sorted(s.rfilename for s in i.siblings
                   if re.search(r"\.(jsonl\.gz|json\.gz|jsonl|parquet)$", s.rfilename) and "raw/" not in s.rfilename)
    if not files:
        files = sorted(s.rfilename for s in i.siblings if re.search(r"\.(jsonl\.gz|json\.gz|jsonl|parquet)$", s.rfilename))
    pick = sorted({files[(k * len(files)) // n_files] for k in range(n_files)})
    recs, lic_seen, n_seen, groups = [], Counter(), 0, Counter()
    t0 = time.time()
    for f in pick:
        guard()
        got = 0
        for r in _iter_docs(fs, f"datasets/{SOURCES[key][0]}@{i.sha}/{f}"):
            n_seen += 1
            md = r.get("metadata")
            if isinstance(md, str):
                try:
                    md = json.loads(md)
                except Exception:  # noqa: BLE001
                    try:                       # DPI stores a Python repr, not JSON
                        md = ast.literal_eval(md)
                    except Exception:  # noqa: BLE001
                        md = {}
            md = md or {}
            lic = md.get("license")
            lic_seen[json.dumps(lic)[:120]] += 1
            if not lic_ok(lic):
                continue
            x = r.get("text") or ""
            if kind == "dpi":
                # common-pile v0.1 DPI: metadata.response is empty in every sampled doc (3,002 of 3,002, file 00003);
                # the text is the task prompt (instructions + input). Kept as a task-prompt stratum, text only.
                resp = md.get("response") or ""
                ds = md.get("dataset_id") or "?"
                if len(x) < min_chars or groups[ds] >= 2:
                    continue
                groups[ds] += 1
                recs.append({"id": str(r.get("id")), "prompt": x, "response": resp, "licence": lic, "dataset_id": ds,
                             "file": f})
            elif kind == "proof":
                m = PROOF.search(x)
                if len(x) < min_chars or not m:
                    continue
                s = max(0, x.rfind("\n", 0, max(0, m.start() - 600)) + 1)
                recs.append({"id": str(r.get("id")), "text": x[s:s + 20_000], "licence": lic, "file": f,
                             "proof_offset": m.start() - s})
            else:
                if len(x) < min_chars:
                    continue
                recs.append({"id": str(r.get("id")), "text": x[:400_000], "licence": lic, "file": f})
            got += 1
            if got >= per_file:
                break
            if n_seen > 200_000:
                break
    rec = write_jsonl(dst, recs)
    return {"n": len(recs), "files": pick, "docs_seen": n_seen, "licences_seen": dict(lic_seen.most_common(10)),
            **rec, **src_rec(api, key), "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------------------------------------- extra
def fetch_extra(api, fs) -> dict:
    import pyarrow.parquet as pq
    res = {}
    out = DL / "extra"
    out.mkdir(parents=True, exist_ok=True)
    # OASST2 validation split, messages -> deepest rank-0 thread per tree
    dst = out / "oasst2_threads.jsonl"
    i = info(api, "oasst2")
    if not dst.exists():
        f = next(s.rfilename for s in i.siblings if s.rfilename.startswith("data/validation-"))
        with fs.open(f"datasets/{SOURCES['oasst2'][0]}@{i.sha}/{f}", "rb", block_size=1 << 20) as fh:
            rows = pq.read_table(fh, columns=["message_id", "parent_id", "message_tree_id", "role", "text", "lang",
                                              "rank", "deleted", "review_result"]).to_pylist()
        kids = defaultdict(list)
        roots = []
        for r in rows:
            if r["deleted"] or r["review_result"] is False:
                continue
            (kids[r["parent_id"]] if r["parent_id"] else roots).append(r)
        threads = []
        for root in roots:
            path, cur = [root], root
            while kids.get(cur["message_id"]):
                cur = sorted(kids[cur["message_id"]], key=lambda x: (x["rank"] if x["rank"] is not None else 99,
                                                                      x["message_id"]))[0]
                path.append(cur)
            if path[-1]["role"] != "assistant":
                path = path[:-1]
            if len(path) >= 2:
                threads.append({"id": root["message_tree_id"], "lang": root["lang"],
                                "msgs": [{"role": "user" if m["role"] == "prompter" else "assistant",
                                          "content": m["text"]} for m in path]})
        res["oasst2"] = {**write_jsonl(dst, threads), "threads": len(threads), "file": f, **src_rec(api, "oasst2")}
    # irishman ABC (validation.json)
    dst = out / "irishman_abc.jsonl"
    i = info(api, "irishman")
    if not dst.exists():
        with fs.open(f"datasets/{SOURCES['irishman'][0]}@{i.sha}/validation.json", "rb") as fh:
            data = json.loads(fh.read())
        recs = []
        for k, r in enumerate(data):
            abc = r.get("abc notation") or r.get("abc") or r.get("text") or ""
            if len(abc) >= 200:
                recs.append({"id": str(r.get("id", k)), "text": abc})
        res["irishman"] = {**write_jsonl(dst, recs), "n": len(recs), "keys": sorted(data[0].keys()) if data else [],
                           **src_rec(api, "irishman")}
    # PubChem CID / SMILES / title (CC0): two row groups, records with a title
    dst = out / "pubchem_smiles.jsonl"
    i = info(api, "pubchem")
    if not dst.exists():
        with fs.open(f"datasets/{SOURCES['pubchem'][0]}@{i.sha}/parquet/data.parquet", "rb", block_size=1 << 20) as fh:
            pf = pq.ParquetFile(fh)
            names = pf.schema_arrow.names
            n = pf.metadata.num_row_groups
            recs = []
            for g in sorted({n // 3, (2 * n) // 3}):
                t = pf.read_row_group(g).slice(0, 20_000).to_pylist()
                for r in t:
                    title = next((r[k] for k in r if "title" in k.lower() and r[k]), None)
                    smi = next((r[k] for k in r if "smiles" in k.lower() and r[k]), None)
                    cid = next((r[k] for k in r if k.lower() in ("cid", "pubchem_cid") and r[k] is not None), None)
                    if title and smi:
                        recs.append({"cid": cid, "title": str(title), "smiles": str(smi), "rg": g})
                    if len(recs) >= 1200 * (1 + (g > n // 3)):
                        break
        res["pubchem"] = {**write_jsonl(dst, recs), "n": len(recs), "columns": names, **src_rec(api, "pubchem")}
    return res


# ---------------------------------------------------------------------------------------------------------- main
def main():
    assert not os.environ.get("HF_XET_HIGH_PERFORMANCE"), "never set HF_XET_HIGH_PERFORMANCE"
    from huggingface_hub import HfApi, HfFileSystem
    api, fs = HfApi(), HfFileSystem()
    DL.mkdir(parents=True, exist_ok=True)
    guard()
    names = sys.argv[1:] or ["ew_scan", "ew_text", "code", "fw2", "pile", "extra"]
    mpath = DL / "fetch_manifest.json"
    man = json.load(open(mpath)) if mpath.exists() else {}

    def save():
        tmp = mpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(man, indent=1, ensure_ascii=False))
        os.replace(tmp, mpath)

    for name in names:
        t0 = time.time()
        if name == "ew_scan":
            man["essential_web_scan"] = ew_scan(api, fs)
        elif name == "ew_text":
            man["essential_web_text"] = ew_text(api, fs)
        elif name == "code":
            man.setdefault("code", {})
            for lang in CODE_LANGS + FMT_LANGS + HDL_LANGS + MUSIC_LANGS:
                man["code"][lang] = fetch_code(api, fs, lang)
                print(f"[v2-fetch] code {lang}: {man['code'][lang].get('n', '?')} picks", flush=True)
                save()
        elif name == "code_topup":
            man.setdefault("code_topup", {})
            for lang in CODE_LANGS + FMT_LANGS + HDL_LANGS + MUSIC_LANGS:
                if (man.get("code", {}).get(lang) or {}).get("n", 0) < CODE_TOPUP_BELOW:
                    man["code_topup"][lang] = fetch_code(api, fs, lang, top_up=True)
                    print(f"[v2-fetch] code_topup {lang}: {man['code_topup'][lang].get('n', '?')} picks", flush=True)
                    save()
        elif name == "fw2":
            man.setdefault("fw2", {})
            for lang in FW2_LANGS:
                man["fw2"][lang] = fetch_fw2(api, fs, lang)
                print(f"[v2-fetch] fw2 {lang}: {man['fw2'][lang].get('rows', man['fw2'][lang].get('missing', 'cached'))}",
                      flush=True)
                save()
        elif name == "pile":
            man.setdefault("pile", {})
            for p in PILE:
                try:
                    man["pile"][p] = fetch_pile(api, fs, p)
                except Exception as e:  # noqa: BLE001  (recorded; the builder lists the subdomain as missing)
                    man["pile"][p] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
                print(f"[v2-fetch] pile {p}: {man['pile'][p].get('n', man['pile'][p].get('error'))}", flush=True)
                save()
        elif name == "extra":
            man["extra"] = fetch_extra(api, fs)
        else:
            sys.exit(f"unknown step {name}")
        man.setdefault("_steps", {})[name] = {"seconds": round(time.time() - t0, 1),
                                              "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        save()
        print(f"[v2-fetch] {name} done in {time.time() - t0:.0f} s", flush=True)
    print("[v2-fetch] done", flush=True)


if __name__ == "__main__":
    main()
