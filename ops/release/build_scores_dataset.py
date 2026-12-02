#!/usr/bin/env python3
"""Build the public scores dataset DeepSeek-V4.1-Flash-1017-U312-eval-scores (STATE.md step 4b).

Written 2026-12-01 (supervisor tick 69) ahead of S10 completion; run only after docs/S10_L1B.md exists and the
write-up recommends U312. CPU only; reads finished metrics, writes parquet under --out (never uploads).

Contents (STATE 4b):
  l1/<panel>/<arm>.parquet, l1b/<chunk>/<arm>.parquet
      scored positions only: row, pos, kl32, s_nll, t_nll, dnll, top1_agree (bool), bucket.
      NO token ids (the student and teacher top-1 ids reconstruct the source text).
  l1_rows.parquet, l1b_rows.parquet
      per (panel, row): bucket, length, source names + source doc ids, and per-arm mean kl32 / mean dnll / n scored.
  l2/<arm>.parquet
      per item: suite, id, pass, score, finish_reason (length = truncated), completion_tokens, latency_s,
      served_model; response text ONLY for suites in TEXT_OK (licence table, ops/supervisor/PUBLISH_AUDIT_PRELIM.md
      tick 67; re-verify the live source cards at release). Prompt text is never included (give id + source).
  MANIFEST.json  file list, row counts, sha256, the scoring code reference (git rev + paths).

Usage: .venv/bin/python -I ops/release/build_scores_dataset.py --out <dir> [--arms U312 A192 FA206] [--dry-run]
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import env, metrics  # noqa: E402

W = env.WORK
H = W / "s5" / "h2h"
RES = W / "eval_results"
L1_PANELS = ("old_confirm", "full_a", "full_b", "full_c", "full_d", "full_e", "dsml50k")
L2_DIRS = {"A192": "A192p.e2", "U312": "U312.l2", "FA206": "FA206.l2"}
# Licence table (PUBLISH_AUDIT_PRELIM.md, tick 67): suites whose source licence clearly allows redistribution.
TEXT_OK = {"chain.smartbugs_curated", "gamedev.humanevalpack_cpp", "gamedev.humanevalpack_rust", "guard.ifeval",
           "guard.mmlu_pro", "guard.toolcall_parse", "guard.toolfmt", "lifesci.medxpertqa", "mlsys.kernelbench_l1",
           "quanttheory.theoremqa_fin", "robotics.eai_goal", "rtl.rtllm", "rtl.verilogeval_v2"}


def l1_dirs(p):
    return (W / "corpus", W / "s03") if p == "old_confirm" else (W / "s1" / f"corpus_{p}", W / "s1" / f"s03_{p}")


def l1_rows(p):
    from ops.s5 import s10_l1
    return s10_l1.rowset(p)[0]


def l1b_panel():
    from ops.s5 import s10_l1b
    return [(c, s10_l1b.rowset(c)[0], (W / "s1" / f"corpus_{c}", W / "s1" / f"s03_{c}")) for c in s10_l1b.chunks()]


def write(df_cols, path, dry):
    import pyarrow as pa
    import pyarrow.parquet as pq
    n = len(next(iter(df_cols.values()))) if df_cols else 0
    if not dry:
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(df_cols), path, compression="zstd")
    return n


def token_stage(stage, panels, arms, out, dry, man):
    meta = []
    for p, rows, (cd, td) in panels:
        C, T = metrics.corpus(cd), metrics.teacher(td)
        per = {}
        for a in arms:
            if not (H / p / a / "DONE").exists():  # unfinished arm x panel: skipped, listed as missing
                man["missing"].append(f"{stage}/{p}/{a}")
                continue
            x = metrics.load_arm(H / p, a, rows, C, T)
            cols = {"row": x["row"].astype(np.int32), "pos": x["pos"].astype(np.int32),
                    "kl32": x["kl32"].astype(np.float32), "s_nll": x["s_nll"].astype(np.float32),
                    "t_nll": x["t_nll"].astype(np.float32), "dnll": x["dnll"].astype(np.float32),
                    "top1_agree": x["agree"].astype(bool), "bucket": x["bucket"].astype(str)}
            f = out / stage / p / f"{a}.parquet"
            man["files"][str(f.relative_to(out))] = write(cols, f, dry)
            per[a] = x
        for r in rows:
            R = C["rows"][r]
            m = {"panel": p, "row": r, "bucket": str(R["bucket"]), "length": int(R["length"]),
                 "sources": json.dumps([[d.get("source"), d.get("id")] for d in R.get("docs", [])])}
            for a, x in per.items():
                s = x["row"] == r
                m[f"{a}_n"] = int(s.sum())
                m[f"{a}_kl32"] = float(x["kl32"][s].mean()) if s.any() else float("nan")
                m[f"{a}_dnll"] = float(x["dnll"][s].mean()) if s.any() else float("nan")
            meta.append(m)
    if meta:
        cols = {k: [m.get(k) for m in meta] for k in meta[0]}
        man["files"][f"{stage}_rows.parquet"] = write(cols, out / f"{stage}_rows.parquet", dry)


def l2_stage(arms, out, dry, man):
    for a in arms:
        d = RES / L2_DIRS[a]
        recs = []
        for p in sorted(glob.glob(str(d / "*.jsonl"))):
            name = os.path.basename(p)[:-6]
            if name.endswith(".rescored"):
                continue
            rp = d / f"{name}.rescored.jsonl"
            src = rp if rp.exists() else Path(p)
            items = {}
            for line in open(src):  # rescored files: items after the LAST header win (as l2_stats does)
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("type") == "header":
                    items = {}
                elif r.get("type") == "item":
                    items[r["id"]] = r
            for r in items.values():
                res = r.get("result") or {}
                u = r.get("usage") or {}
                recs.append({"suite": name, "id": str(r["id"]), "pass": bool(res.get("pass")),
                             "score": float(res.get("score") or 0.0), "finish_reason": r.get("finish_reason"),
                             "truncated": r.get("finish_reason") == "length",
                             "completion_tokens": int(u.get("completion_tokens") or 0),
                             "latency_s": float(r.get("latency_s") or 0.0), "served_model": r.get("served_model"),
                             "rescored": src == rp,
                             "response": (r.get("content") or "") if name in TEXT_OK else None})
        if not recs:
            man["missing"].append(f"l2/{a}")
            continue
        cols = {k: [x[k] for x in recs] for k in recs[0]}
        man["files"][f"l2/{a}.parquet"] = write(cols, out / "l2" / f"{a}.parquet", dry)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--arms", nargs="+", default=["U312", "A192", "FA206"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    man = {"files": {}, "missing": [], "code": {"rev": rev, "paths": [
        "ops/s5/s5_g3.py", "ops/s5/s10_l1.py", "ops/s5/s10_l1b.py", "ops/lib/metrics.py", "ops/eval/l2_stats.py",
        "ops/release/build_scores_dataset.py"]}, "text_suites": sorted(TEXT_OK),
        "note": "No token ids. Prompt text never included; L2 response text only for TEXT_OK suites."}
    token_stage("l1", [(p, l1_rows(p), l1_dirs(p)) for p in L1_PANELS], a.arms, a.out, a.dry_run, man)
    token_stage("l1b", l1b_panel(), a.arms, a.out, a.dry_run, man)
    l2_stage(a.arms, a.out, a.dry_run, man)
    if not a.dry_run:
        for f in man["files"]:
            man.setdefault("sha256", {})[f] = hashlib.sha256((a.out / f).read_bytes()).hexdigest()
        (a.out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({"files": man["files"], "missing": man["missing"]}, indent=1))


if __name__ == "__main__":
    main()
