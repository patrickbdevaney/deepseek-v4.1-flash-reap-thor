"""Fetch a small HDL (Verilog + VHDL) sample for the coverage panel (queue item a).

codeparrot/github-code-clean has no Verilog/VHDL (tick 125 finding), so:
  - Verilog: shailja/Verilog_GitHub (dataset card licence MIT; raw GitHub files, NO per-file licence field)
    -> ranged read of the first RANGE_MB of the CSV only (the file is 1.9 GB).
  - VHDL: rtl-llm/vhdl_github_deduplicated (card licence MIT; VHDL->Verilog translation pairs; the VHDL source is
    the prompt body after the instruction line).
No per-file licence -> panel text from these two is LOCAL-ONLY (measurement); publish row ids + source name only.

Run: systemd-run --user --scope -p MemoryMax=1500M nice -n 19 .venv/bin/python -I ops/coverage/fetch_hdl.py OUTDIR
"""
import csv, hashlib, io, json, os, re, sys, urllib.request

VLOG = ("shailja/Verilog_GitHub", "15420106f9ebc5a7596d0f5b95f3bfbc5db18219", "Verilog_bigquery_GitHub.csv")
VHDL = ("rtl-llm/vhdl_github_deduplicated", "fb00f5068993dbe101139f64d206299f519e5f07",
        "github_vhdl_verilog_deduplicated.json")
RANGE_MB = 48
N_PICK = 200          # candidates per language; the panel builder samples from these
MIN_CH, MAX_CH = 1500, 40000


def url(src):
    return f"https://huggingface.co/datasets/{src[0]}/resolve/{src[1]}/{src[2]}"


def get(u, nbytes=None):
    req = urllib.request.Request(u, headers={"User-Agent": "coverage-fetch"})
    if nbytes:
        req.add_header("Range", f"bytes=0-{nbytes - 1}")
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def pick(texts, lang, src):
    out, seen = [], set()
    for i, t in texts:
        if not (MIN_CH <= len(t) <= MAX_CH):
            continue
        h = hashlib.sha1(re.sub(r"\s+", " ", t).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append({"source": src[0], "revision": src[1], "row": i, "language": lang, "sha1": h,
                    "license": "dataset-card MIT; per-file unknown; LOCAL-ONLY", "text": t})
        if len(out) >= N_PICK:
            break
    return out


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    raw = get(url(VLOG), RANGE_MB << 20).decode("utf-8", "replace")
    raw = raw[: raw.rfind('\n"')]  # drop the partial trailing record
    csv.field_size_limit(1 << 26)
    rows = list(csv.reader(io.StringIO(raw)))
    assert rows and rows[0] == ["text"], rows[:1]
    vl = pick(((i, r[0]) for i, r in enumerate(rows[1:]) if r and "module" in r[0]), "Verilog", VLOG)
    del raw, rows

    js = json.loads(get(url(VHDL)))
    hdr = "translate the following VHDL to verilog\n\n"
    vh = pick(((i, d["prompt"][len(hdr):]) for i, d in enumerate(js)
               if d.get("prompt", "").startswith(hdr) and re.search(r"(?i)\bentity\b", d["prompt"])), "VHDL", VHDL)
    del js

    man = {}
    for lang, recs in (("Verilog", vl), ("VHDL", vh)):
        p = os.path.join(outdir, f"{lang.lower()}.jsonl")
        with open(p, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        man[lang] = {"n": len(recs), "file": p, "chars_median": sorted(len(r["text"]) for r in recs)[len(recs) // 2]
                     if recs else 0}
    man["sources"] = {"Verilog": list(VLOG) + [f"range 0-{RANGE_MB} MiB"], "VHDL": list(VHDL)}
    with open(os.path.join(outdir, "hdl_manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print(json.dumps(man, indent=1))
    assert len(vl) >= 40 and len(vh) >= 40, "too few HDL picks"


if __name__ == "__main__":
    main(sys.argv[1])
