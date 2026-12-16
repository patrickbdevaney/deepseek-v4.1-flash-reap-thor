#!/usr/bin/env python3
"""1214 SHIP release audit (run before an HF repo is flipped public; also before the private upload).

Scans every file that will be published:
  * text files (md/json/txt/jinja/py/sh/yaml/...): the whole file;
  * .safetensors: the JSON header (incl. __metadata__);
  * .gguf: every string KV (and string arrays except the tokenizer vocab/merges);
  * other binaries (.v41rows, .npy, ...): skipped, listed.
Findings (any one = FAIL): e-mail addresses, private paths (/home/<user>, ~/.claude, /media/...),
IPv4 addresses other than 127.0.0.1/0.0.0.0, transcript markers (Claude Code / "Human:" turns / tool_use JSON),
refusal-removal words (abliterat*, uncensor*, refusal-removed, refusal direction), API-key shapes (hf_..., sk-...),
plus every regex of ops/release/scrub_rules.txt (left side of "==>"; optional, site-specific names, not in this repo).

  release_audit.py DIR_OR_FILE [...] [--out report.json]      exit 0 = PASS
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

TEXT = {".md", ".json", ".txt", ".jinja", ".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".csv", ".tsv", ".html", ".jsonl"}
PATS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "home_path": re.compile(r"/home/[a-z_][a-z0-9_-]*/"),
    "claude_dir": re.compile(r"~?/?\.claude/"),
    "media_path": re.compile(r"/media/[A-Za-z]"),
    "ipv4": re.compile(r"\b(?!127\.0\.0\.1\b)(?!0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}\b"),
    "transcript": re.compile(r"(\bHuman:\s|\"type\":\s*\"tool_use\"|Claude Code transcript|claude-code-session)"),
    "refusal_removal": re.compile(r"(abliterat|uncensor|refusal[- ]removed|refusal direction)", re.I),
    "api_key": re.compile(r"\b(hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,})"),
}
ALLOW_EMAIL = re.compile(r"(noreply@|@users\.noreply\.github\.com|git@github\.com|git@hf\.co)")
SKIP_GGUF_KEYS = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.ggml.scores")


def scrub_rules() -> list[re.Pattern]:
    f = Path(__file__).resolve().parents[1] / "release" / "scrub_rules.txt"
    out = []
    for line in f.read_text().splitlines() if f.exists() else []:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        lhs = line.split("==>")[0]
        out.append(re.compile(lhs[6:]) if lhs.startswith("regex:") else re.compile(re.escape(lhs)))
    return out


def gguf_strings(p: Path):
    with open(p, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not gguf")
        ver, = struct.unpack("<I", f.read(4)); nt, nkv = struct.unpack("<QQ", f.read(16))

        def rstr():
            n, = struct.unpack("<Q", f.read(8)); return f.read(n).decode("utf-8", "replace")
        SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def rval(t, key, keep):
            if t == 8:
                s = rstr(); return [s] if keep else []
            if t == 9:
                at, = struct.unpack("<I", f.read(4)); n, = struct.unpack("<Q", f.read(8)); out = []
                for _ in range(n):
                    out += rval(at, key, keep)
                return out
            f.read(SZ[t]); return []
        for _ in range(nkv):
            k = rstr(); t, = struct.unpack("<I", f.read(4))
            for s in rval(t, k, not k.startswith(SKIP_GGUF_KEYS)):
                yield k, s
            yield "key", k


def texts(p: Path):
    if p.suffix in TEXT or p.name in ("LICENSE", "README", ".gitattributes"):
        yield "file", p.read_text(errors="replace")
    elif p.suffix == ".safetensors":
        with open(p, "rb") as f:
            n, = struct.unpack("<Q", f.read(8)); yield "st_header", f.read(n).decode("utf-8", "replace")
    elif p.suffix == ".gguf":
        for k, s in gguf_strings(p):
            yield f"gguf:{k}", s
    else:
        return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    rules = scrub_rules()
    files = []
    for x in a.paths:
        x = Path(x)
        files += [f for f in sorted(x.rglob("*")) if f.is_file()] if x.is_dir() else [x]
    finds, skipped, scanned = [], [], 0
    for f in files:
        got = False
        for where, s in texts(f):
            got = True
            for name, rx in PATS.items():
                for m in rx.finditer(s):
                    if name == "email" and ALLOW_EMAIL.search(m.group(0)):
                        continue
                    mt = m.group(0)
                    if name in ("email", "api_key"):          # never echo an address or a key
                        mt = mt[:2] + "***"
                    finds.append({"file": str(f), "where": where, "rule": name, "match": mt[:80]})
            for rx in rules:
                for m in rx.finditer(s):
                    finds.append({"file": str(f), "where": where, "rule": "scrub_rules", "match": m.group(0)[:80]})
        scanned += got
        if not got:
            skipped.append(str(f))
    rep = {"verdict": "PASS" if not finds else "FAIL", "files": len(files), "scanned": scanned,
           "skipped_binary": skipped[:50], "n_skipped": len(skipped), "findings": finds[:500], "n_findings": len(finds)}
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    print(f"AUDIT {rep['verdict']}: {scanned}/{len(files)} files scanned, {len(finds)} findings")
    for x in finds[:20]:
        print("  ", x)
    return 0 if not finds else 1


if __name__ == "__main__":
    sys.exit(main())
