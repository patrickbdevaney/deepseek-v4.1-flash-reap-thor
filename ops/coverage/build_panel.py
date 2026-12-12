#!/usr/bin/env python3
"""Queue item a (coverage), step 2: build the subdomain panel as held-out teacher-pass corpora (CPU only).

Design: docs/COVERAGE_PLAN.md ("Panel shape"). Not a gate; the flag rule is registered in SPRINT_LOG before the
teacher pass.

Subdomains (each one a label carried on every doc record as `subdomain`, with `family`):
  fdc:<NN>        essential-web FDC primary-code division (first two digits), divisions with >= MIN_DOCS docs
  code:<lang>     github-code-clean language, permissive per-file licence only, at most PER_REPO docs per repo
  hdl:<Verilog|VHDL>  $W/coverage/dl/hdl (LOCAL-ONLY text: card licence only, no per-file licence)
  lang:<xxx_Scrp> fineweb-2: the 16 coverage languages ($W/coverage/dl) + the 20 S1 languages ($W/s1/dl)

Per subdomain: candidate docs in sha1(source:id) order (deterministic, not file order), each tokenized with a BOS by
the S1 Renderer (checkpoint tokenizer) and cut to at most DOC_TOK tokens; docs under MIN_DOC_TOK are skipped; take
docs until >= SUB_TOK tokens AND >= MIN_DOCS_PER_SUB docs (or the candidates run out: recorded as `thin`).

Exclusion: every (source, id) that appears in any existing corpus rows.jsonl under $W (S1 calibration + held-out
panels, the A192/s02 corpus, the domain corpora) is skipped, so no panel doc was ever calibrated on or scored before.
Coverage-only sources (essential-web, github-code, HDL, the 16 new fineweb-2 languages) never fed any corpus.

Packing: all docs shuffled by sha1 (subdomains interleaved, so any prefix of the panel keeps the mix), whole docs
packed into rows of <= 8,192 tokens (a doc never splits), rows split in order into chunks of <= --chunk-tokens:
$W/coverage/corpus_cov_a, _b, ... (build_corpus.write_corpus, heldout_all=True, bucket "general"; refuses to
overwrite). Per-token subdomain = doc order inside a row (docs[].tokens are exact).

Downloaded data is untrusted: run with python -I, under a CPU scope:
  systemd-run --user --scope -p MemoryMax=3G nice -n 19 .venv/bin/python -I ops/coverage/build_panel.py [--dry-run]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import heapq
import json
import os
import string
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ops" / "s1"))
import build_corpus as B  # noqa: E402

WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
CDL = WORK / "coverage" / "dl"
OUT = WORK / "coverage"
ROW = 8192
DOC_TOK = 640            # max tokens per doc (incl. BOS)
MIN_DOC_TOK = 128
SUB_TOK = 2048           # target tokens per subdomain
MIN_DOCS_PER_SUB = 4
FDC_MIN_DOCS = 20        # division must have at least this many candidate docs
PER_REPO = 1
KEEP = 24                # candidates kept per subdomain (smallest hash) before tokenizing
MIN_CHARS = 600
MIN_AVAIL_GIB = 8.0
PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc"}
FW2_S1 = ["cmn_Hani", "jpn_Jpan", "kor_Hang"] + B._OTHER_FW2
LICENCE = {
    "essential_web": ("EssentialAI/essential-web-v1.0", "ODC-By-1.0", "PUBLISHABLE-WITH-ATTRIBUTION"),
    "github_code": ("codeparrot/github-code-clean", "per-file MIT/Apache-2.0/BSD/ISC", "PUBLISHABLE-PER-FILE-LICENCE"),
    "hdl": ("shailja/Verilog_GitHub + rtl-llm/vhdl_github_deduplicated", "card MIT, per-file unknown", "LOCAL-ONLY"),
    "fw2": ("HuggingFaceFW/fineweb-2", "ODC-By-1.0", "PUBLISHABLE-WITH-ATTRIBUTION"),
}


def hkey(src, did):
    return hashlib.sha1(f"{src}:{did}".encode()).hexdigest()


def mem_ok():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            gib = int(line.split()[1]) / 2**20
            if gib < MIN_AVAIL_GIB:
                raise SystemExit(f"MemAvailable {gib:.1f} GiB < {MIN_AVAIL_GIB}: refusing (engine resident?)")
            return gib


def used_ids():
    used = set()
    files = sorted(glob.glob(str(WORK / "*" / "rows.jsonl")) + glob.glob(str(WORK / "*" / "*" / "rows.jsonl")))
    files = [f for f in files if "/coverage/" not in f]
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


class TopK:
    """Per-subdomain K smallest-hash candidates."""
    def __init__(self, k):
        self.k, self.h, self.n = k, defaultdict(list), Counter()

    def add(self, sub, key, doc):
        self.n[sub] += 1
        h = self.h[sub]
        item = (-int(key[:15], 16), key, doc)
        if len(h) < self.k:
            heapq.heappush(h, item)
        elif item[0] > h[0][0]:
            heapq.heapreplace(h, item)

    def sorted(self, sub):
        return [d for _, _, d in sorted(self.h[sub], key=lambda x: x[1])]


def collect(used, rej: Counter):
    import pyarrow.parquet as pq
    T = TopK(KEEP)
    fam = {}
    # essential-web by FDC division
    for f in sorted((CDL / "essential_web").glob("*.parquet")):
        mem_ok()
        t = pq.read_table(f).to_pylist()
        for r in t:
            try:
                code = r["eai_taxonomy"]["free_decimal_correspondence"]["primary"]["code"] or ""
                lab = r["eai_taxonomy"]["free_decimal_correspondence"]["primary"]["labels"] or {}
            except (TypeError, KeyError):
                rej["essential_web: no fdc"] += 1
                continue
            div = code[:2]
            if len(div) != 2 or not div.isdigit():
                rej["essential_web: bad code"] += 1
                continue
            x = r.get("text") or ""
            if len(x) < MIN_CHARS:
                rej["essential_web: short"] += 1
                continue
            did = str(r["id"])
            if ("essential_web", did) in used:
                rej["essential_web: used"] += 1
                continue
            sub = f"fdc:{div}"
            fam[sub] = ("essential_web", f"{lab.get('level_1') or '?'} / {lab.get('level_2') or '?'}")
            T.add(sub, hkey("essential_web", did), {"src": "essential_web", "id": did, "text": x, "fdc": code})
        del t
    # github-code
    for f in sorted((CDL / "github_code").glob("*.parquet")):
        mem_ok()
        for i, r in enumerate(pq.read_table(f, columns=["code", "repo_name", "path", "language", "license"]).to_pylist()):
            if str(r.get("license") or "").lower() not in PERMISSIVE:
                rej["github_code: licence"] += 1
                continue
            x = r.get("code") or ""
            if len(x) < MIN_CHARS:
                rej["github_code: short"] += 1
                continue
            did = f"{r['repo_name']}:{r['path']}"
            sub = f"code:{r['language']}"
            fam[sub] = ("github_code", r["language"])
            T.add(sub, hkey("github_code", did), {"src": "github_code", "id": did, "text": x, "repo": r["repo_name"],
                                                  "licence": r["license"]})
    # HDL (LOCAL-ONLY)
    for lang, fn in (("Verilog", "verilog.jsonl"), ("VHDL", "vhdl.jsonl")):
        for line in open(CDL / "hdl" / fn, encoding="utf-8"):
            r = json.loads(line)
            did = f"{r['row']}:{r['sha1']}"
            sub = f"hdl:{lang}"
            fam[sub] = ("hdl", lang)
            T.add(sub, hkey("hdl", did), {"src": f"hdl_{lang.lower()}", "id": did, "text": r["text"]})
    # fineweb-2: coverage languages and S1 languages
    for base, names in ((CDL, sorted(p.name for p in CDL.glob("fw2_*"))), (B.DL, [f"fw2_{l}" for l in FW2_S1])):
        for name in names:
            mem_ok()
            for f in sorted((base / name).glob("rg*.parquet")):
                for r in pq.read_table(f, columns=["id", "text"]).to_pylist():
                    x = r.get("text") or ""
                    if len(x) < MIN_CHARS:
                        continue
                    did = str(r["id"])
                    if (name, did) in used:
                        rej[f"{name}: used"] += 1
                        continue
                    sub = f"lang:{name[4:]}"
                    fam[sub] = ("fw2", name[4:] + (" (S1 language)" if base == B.DL else ""))
                    T.add(sub, hkey(name, did), {"src": name, "id": did, "text": x})
    return T, fam


def select(T: TopK, fam, R, rej: Counter):
    chosen, report = [], {}
    for sub in sorted(T.h):
        src_kind, label = fam[sub]
        if src_kind == "essential_web" and T.n[sub] < FDC_MIN_DOCS:
            report[sub] = {"family": src_kind, "label": label, "candidates": T.n[sub], "skipped": f"< {FDC_MIN_DOCS} docs"}
            continue
        docs, tok, repos = [], 0, Counter()
        for d in T.sorted(sub):
            if tok >= SUB_TOK and len(docs) >= MIN_DOCS_PER_SUB:
                break
            if d.get("repo") and repos[d["repo"]] >= PER_REPO:
                rej[f"{sub}: repo cap"] += 1
                continue
            rd = R.text_doc(d["text"])
            ids = rd["ids"][:DOC_TOK]
            if len(ids) < MIN_DOC_TOK:
                rej[f"{sub}: short tokens"] += 1
                continue
            if d.get("repo"):
                repos[d["repo"]] += 1
            docs.append({"d": d, "ids": ids, "truncated": len(rd["ids"]) > DOC_TOK})
            tok += len(ids)
        thin = tok < SUB_TOK or len(docs) < MIN_DOCS_PER_SUB
        report[sub] = {"family": src_kind, "label": label, "candidates": T.n[sub], "docs": len(docs), "tokens": tok,
                       "thin": thin, "licence_class": LICENCE["fw2" if src_kind == "fw2" else src_kind][2]}
        for x in docs:
            x["sub"], x["fam"], x["label"] = sub, src_kind, label
            chosen.append(x)
    return chosen, report


def pack(chosen):
    chosen = sorted(chosen, key=lambda x: hkey(x["d"]["src"], x["d"]["id"]))
    rows, cur = [], None
    for x in chosen:
        n = len(x["ids"])
        if cur is None or len(cur["ids"]) + n > ROW:
            cur = {"ids": [], "flags": [], "docs": []}
            rows.append(cur)
        cur["ids"] += x["ids"]
        cur["flags"].append(np.zeros(n, np.uint8))
        d = x["d"]
        cur["docs"].append({"source": d["src"], "id": d["id"][:200], "tokens": n, "tool": False, "n_calls": 0,
                            "n_dsml": 0, "truncated": x["truncated"], "synthetic": False, "subdomain": x["sub"],
                            "family": x["fam"], "label": x["label"],
                            "sha1": hashlib.sha1(d["text"].encode()).hexdigest(),
                            **({"fdc": d["fdc"]} if d.get("fdc") else {}),
                            **({"licence": d["licence"]} if d.get("licence") else {})})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-tokens", type=int, default=90_000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", default=str(OUT / "panel_report.json"))
    a = ap.parse_args()
    t0 = time.time()
    print(f"[cov-panel] start MemAvailable {mem_ok():.1f} GiB", flush=True)
    used, files = used_ids()
    print(f"[cov-panel] exclusion set {len(used):,} (source,id) from {len(files)} rows.jsonl", flush=True)
    rej = Counter()
    T, fam = collect(used, rej)
    print(f"[cov-panel] candidates for {len(T.h)} subdomains ({time.time() - t0:.0f} s)", flush=True)
    R = B.Renderer()
    chosen, report = select(T, fam, R, rej)
    rows = pack(chosen)
    T_all = sum(len(r["ids"]) for r in rows)
    kept = {k: v for k, v in report.items() if "skipped" not in v}
    fams = Counter(v["family"] for v in kept.values())
    print(f"[cov-panel] {len(kept)} subdomains ({dict(fams)}), {len(chosen)} docs, {len(rows)} rows, {T_all:,} tokens; "
          f"thin {sum(v['thin'] for v in kept.values())}", flush=True)
    chunks, cur, ct = [], [], 0
    for r in rows:
        if cur and ct + len(r["ids"]) > a.chunk_tokens:
            chunks.append(cur); cur, ct = [], 0
        cur.append(r); ct += len(r["ids"])
    if cur:
        chunks.append(cur)
    out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "params": {"ROW": ROW, "DOC_TOK": DOC_TOK, "MIN_DOC_TOK": MIN_DOC_TOK,
           "SUB_TOK": SUB_TOK, "MIN_DOCS_PER_SUB": MIN_DOCS_PER_SUB, "FDC_MIN_DOCS": FDC_MIN_DOCS, "PER_REPO": PER_REPO,
           "KEEP": KEEP, "MIN_CHARS": MIN_CHARS}, "exclusion_files": files, "exclusion_ids": len(used),
           "subdomains": report, "rejects": dict(rej), "docs": len(chosen), "rows": len(rows), "tokens": T_all,
           "chunks": [], "licences": LICENCE, "dry_run": a.dry_run}
    for i, ch in enumerate(chunks):
        tag = f"cov_{string.ascii_lowercase[i]}"
        ct = sum(len(r["ids"]) for r in ch)
        out["chunks"].append({"tag": tag, "rows": len(ch), "tokens": ct})
        if not a.dry_run:
            man = B.write_corpus(OUT / f"corpus_{tag}", [("general", r) for r in ch], True,
                                 {"panel": "coverage", "builder": "ops/coverage/build_panel.py"})
            out["chunks"][-1]["tokens_sha256"] = man["tokens_sha256"]
        print(f"[cov-panel] chunk {tag}: {len(ch)} rows, {ct:,} tokens", flush=True)
    Path(a.report).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"[cov-panel] done in {time.time() - t0:.0f} s -> {a.report}", flush=True)


if __name__ == "__main__":
    main()
