#!/usr/bin/env python3
"""Queue item a (knowledge coverage) report: applies the flag rule REGISTERED in docs/SPRINT_LOG.md 2026-12-04 12:18
(before any data) to the coverage panel ($W/coverage/panel_report.json, 135 subdomains, chunks cov_a..cov_d).

  rows CHUNK     comma list of the chunk's rows for the scorer (every row is held out, text only, <= 8192 tokens)
  report         m_s + k_s per subdomain, flags, -> $W/coverage/results.json and docs/COVERAGE_RESULT.md
  selftest       synthetic data in a temp V41_WORK: checks doc ranges, BOS exclusion, m_s and the flag arithmetic

Definitions (verbatim from the registration):
  m_s = sum of teacher top-6 routing weight (s03 routing/L*_w, as recorded, all 40 layers) on experts NOT in U312's
        keep set / sum of all top-6 weight, over the subdomain's token set (every position of its docs) and layers.
  k_s = token-mean kl32 (teacher top-32 vs the scored build) over positions whose TARGET token (position + 1) is inside
        a doc of s, excluding the BOS target; CI = doc-level bootstrap, 10,000 resamples, seed 0.
  Flag (a): m_s > Q3 + 3 IQR of the m values AND m_s > 2 x median(m).
  Flag (b): k_s > Q3 + 3 IQR of the k values AND CI lower > Q3 + 1.5 IQR (needs >= 4 scored docs).
  Quartiles over all scored subdomains, pooled across families. VOID per chunk if its teacher validation fails:
  its subdomains are listed as missing, never dropped silently.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import env, metrics  # noqa: E402

N_LAYERS, TOPK, SEED, DRAWS = 40, 6, 0, 10_000
KEEPSET_SHA = "3c866f2d71b5af7666ebb7ed93385d613119915e58cf770855899e219a2f44f6"


def W():
    return Path(os.environ.get("V41_WORK", env.WORK))


def corp(tag):
    return W() / "coverage" / f"corpus_{tag}"


def s03(tag):
    return W() / "s1" / f"s03_{tag}"


def score_root(tag):
    return W() / "coverage" / "score" / tag


def doc_table(C):
    """per corpus token: doc index (global over the chunk) or -1; per doc: subdomain, row, start, length.
    docs[].tokens are exact and docs never split (build_panel.py); each doc starts with its own BOS."""
    n = len(C["tokens"])
    tok_doc = np.full(n, -1, np.int64)
    docs = []
    for r, R in enumerate(C["rows"]):
        s = R["offset"]
        for d in R["docs"]:
            tok_doc[s:s + d["tokens"]] = len(docs)
            docs.append({"sub": d["subdomain"], "row": r, "start": s, "n": d["tokens"], "id": d["id"]})
            s += d["tokens"]
        if s != R["offset"] + R["length"]:
            raise SystemExit(f"row {r}: docs cover {s - R['offset']} tokens, row length {R['length']}")
    return tok_doc, docs


def rows_for(tag):
    C = metrics.corpus(corp(tag))
    out = []
    for i, R in enumerate(C["rows"]):
        if not R.get("heldout") or R["length"] > 16384 or (np.asarray(C["types"][R["offset"]:R["offset"] + R["length"]]) >= 0).any():
            raise SystemExit(f"{tag} row {i}: not a plain held-out text row (panel invariant broken)")
        out.append(i)
    return out


def teacher_ok(tag):
    st = (W() / "s1" / "STATUS").read_text() if (W() / "s1" / "STATUS").exists() else ""
    return f" {tag} s03_rc=0 validation_rc=0" in st and (s03(tag) / "routing" / f"L{N_LAYERS - 1}_idx.npy").exists()


def dropped_mass(tag, tok_doc, n_docs, keep):
    """per doc: (sum of top-6 weight on dropped experts, sum of all top-6 weight) over all layers."""
    dw = np.zeros(n_docs); tw = np.zeros(n_docs)
    sel = tok_doc >= 0
    for L in range(N_LAYERS):
        idx = np.asarray(np.load(s03(tag) / "routing" / f"L{L}_idx.npy", mmap_mode="r"), np.int64)
        w = np.asarray(np.load(s03(tag) / "routing" / f"L{L}_w.npy", mmap_mode="r"), np.float64)
        if idx.shape != (tok_doc.size, TOPK):
            raise SystemExit(f"{tag} L{L}: routing shape {idx.shape}, corpus {tok_doc.size} tokens")
        drop = np.ones(max(int(idx.max()) + 1, max(keep[L]) + 1), bool); drop[keep[L]] = False
        dw += np.bincount(tok_doc[sel], (w * drop[idx]).sum(1)[sel], n_docs)
        tw += np.bincount(tok_doc[sel], w.sum(1)[sel], n_docs)
    return dw, tw


def doc_kl(tag, arm, C, docs, tok_doc, rows):
    """per doc: (sum of kl32, count) over positions t whose target t+1 is inside the doc and is not its BOS."""
    T = metrics.teacher(s03(tag))
    ks = np.zeros(len(docs)); kn = np.zeros(len(docs))
    for r in rows:
        f = metrics.row_frame(C, T, r)
        m = np.load(score_root(tag) / arm / "metrics" / f"r{r:05d}.npz")
        g0 = f["g"].start
        tgt = g0 + f["pos"] + 1                                  # corpus index of each position's target token
        ok = f["scored"].copy()
        ok[-1] = False
        tgt = np.minimum(tgt, g0 + f["n"] - 1)
        d = tok_doc[tgt]
        is_bos = np.array([docs[i]["start"] == t for i, t in zip(d, tgt)]) if d.size else np.zeros(0, bool)
        ok &= (d >= 0) & ~is_bos
        kl = m["kl32"]
        if not np.isfinite(kl[ok]).all():
            raise SystemExit(f"{tag} {arm} r{r}: non-finite kl32 at scored positions")
        ks += np.bincount(d[ok], kl[ok].astype(np.float64), len(docs))
        kn += np.bincount(d[ok], minlength=len(docs))
    return ks, kn


def boot_ci(s, n):
    """doc-level bootstrap of the token-weighted mean sum(s)/sum(n): 10,000 resamples, seed 0."""
    rng = np.random.default_rng(SEED)
    k = s.size
    i = rng.integers(0, k, (DRAWS, k))
    v = s[i].sum(1) / n[i].sum(1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def fences(v):
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    i = q3 - q1
    return {"q1": float(q1), "median": float(med), "q3": float(q3), "iqr": float(i),
            "f15": float(q3 + 1.5 * i), "f3": float(q3 + 3 * i)}


def apply_rule(subs, arms):
    m = np.array([subs[s]["m"] for s in subs if subs[s]["m"] is not None])
    Fm = fences(m) if m.size else None
    out = {"m_fences": Fm, "k_fences": {}, "flags": {}}
    for s, v in subs.items():
        if Fm and v["m"] is not None and v["m"] > Fm["f3"] and v["m"] > 2 * Fm["median"]:
            out["flags"].setdefault(s, []).append("a")
    for a in arms:
        k = np.array([v["k"][a]["k"] for v in subs.values() if a in v["k"]])
        if not k.size:
            continue
        Fk = fences(k); out["k_fences"][a] = Fk
        for s, v in subs.items():
            x = v["k"].get(a)
            if x and x["docs"] >= 4 and x["k"] > Fk["f3"] and x["lo"] > Fk["f15"]:
                out["flags"].setdefault(s, []).append(f"b:{a}")
    return out


def report(arms):
    P = json.load(open(W() / "coverage" / "panel_report.json"))
    K = json.load(open(W() / "thor" / "KU312" / "keepset.json"))
    if K["sha256"] != KEEPSET_SHA:
        raise SystemExit(f"keepset sha {K['sha256']} != registered {KEEPSET_SHA}")
    keep = [np.asarray(K["keep"][str(L)], np.int64) for L in range(N_LAYERS)]
    subs = {s: {"family": v["family"], "label": v["label"], "docs": 0, "tokens": 0, "m": None, "k": {},
                "_dw": 0.0, "_tw": 0.0, "_ks": {}, "_kn": {}} for s, v in P["subdomains"].items()}
    missing, void, provenance = [], {}, {}
    for ch in P["chunks"]:
        tag = ch["tag"]
        C = metrics.corpus(corp(tag))
        tok_doc, docs = doc_table(C)
        if not teacher_ok(tag):
            void[tag] = "teacher pass missing or validation failed"
            missing += sorted({d["sub"] for d in docs})
            continue
        dw, tw = dropped_mass(tag, tok_doc, len(docs), keep)
        for i, d in enumerate(docs):
            S = subs[d["sub"]]
            S["docs"] += 1; S["tokens"] += d["n"]; S["_dw"] += dw[i]; S["_tw"] += tw[i]
        rows = rows_for(tag)
        for a in arms:
            md = score_root(tag) / a / "metrics"
            if not all((md / f"r{r:05d}.npz").exists() for r in rows):
                void[f"{tag}:{a}"] = "kl rows missing"
                continue
            provenance[f"{tag}:{a}"] = json.load(open(md.parent / "provenance.json"))
            ks, kn = doc_kl(tag, a, C, docs, tok_doc, rows)
            for i, d in enumerate(docs):
                S = subs[d["sub"]]
                S["_ks"].setdefault(a, []).append(ks[i]); S["_kn"].setdefault(a, []).append(kn[i])
    for s, S in subs.items():
        if S["_tw"] > 0:
            S["m"] = S["_dw"] / S["_tw"]
        for a in S["_ks"]:
            ks, kn = np.array(S["_ks"][a]), np.array(S["_kn"][a])
            u = kn > 0
            if u.any():
                lo, hi = boot_ci(ks[u], kn[u])
                S["k"][a] = {"k": float(ks.sum() / kn.sum()), "lo": lo, "hi": hi, "docs": int(u.sum()), "n": int(kn.sum())}
        for x in ("_dw", "_tw", "_ks", "_kn"):
            S.pop(x)
    R = apply_rule(subs, arms)
    res = {"ts": env.now(), "rule": "SPRINT_LOG 2026-12-04 12:18", "arms": arms, "keepset_sha256": K["sha256"],
           "void": void, "missing_subdomains": sorted(set(missing)), "provenance": provenance, **R, "subdomains": subs}
    env.atomic_json(W() / "coverage" / "results.json", res)
    write_md(res)
    return res


def write_md(res):
    subs, arms, F = res["subdomains"], res["arms"], res["flags"]
    L = ["# Knowledge coverage (queue item a): per-subdomain dropped-set mass and fidelity", "",
         f"Rule registered in SPRINT_LOG 2026-12-04 12:18 before any data; generated {res['ts']} by "
         "ops/coverage/report.py. m = share of the unpruned teacher's top-6 routing weight that lands on experts U312 "
         "dropped (all 40 layers). k = token-mean kl32 vs the teacher (doc-bootstrap 95% CI). Held-out panel, "
         "135 subdomains.", ""]
    if res["void"]:
        L += ["**VOID / missing:** " + "; ".join(f"{k}: {v}" for k, v in res["void"].items()), ""]
    if res["missing_subdomains"]:
        L += [f"**Missing subdomains ({len(res['missing_subdomains'])}):** " + ", ".join(res["missing_subdomains"]), ""]
    Fm = res["m_fences"]
    if Fm:
        L.append(f"m fences: median {Fm['median']:.4f}, Q3 {Fm['q3']:.4f}, IQR {Fm['iqr']:.4f}, Q3+3IQR {Fm['f3']:.4f}, "
                 f"2 x median {2 * Fm['median']:.4f}.")
    for a, Fk in res["k_fences"].items():
        L.append(f"k fences ({a}): median {Fk['median']:.4f}, Q3 {Fk['q3']:.4f}, Q3+1.5IQR {Fk['f15']:.4f}, "
                 f"Q3+3IQR {Fk['f3']:.4f}.")
    L += ["", "**Flagged:** " + (", ".join(f"{s} ({'/'.join(v)})" for s, v in F.items()) if F
                                 else "none. No subdomain is an outlier under the registered rule."), "",
          "| subdomain | family | label | docs | tokens | m | " + " | ".join(f"k {a} [95% CI]" for a in arms) + " | flag |",
          "|---|---|---|---:|---:|---:|" + "---|" * len(arms) + "---|"]
    order = sorted(subs, key=lambda s: -(subs[s]["m"] or -1))
    for s in order:
        S = subs[s]
        ks = []
        for a in arms:
            x = S["k"].get(a)
            ks.append(f"{x['k']:.4f} [{x['lo']:.4f}, {x['hi']:.4f}]" if x else "n/a")
        m = f"{S['m']:.4f}" if S["m"] is not None else "n/a"
        L.append(f"| {s} | {S['family']} | {S['label']} | {S['docs']} | {S['tokens']} | {m} | " + " | ".join(ks)
                 + f" | {'/'.join(F.get(s, []))} |")
    L += ["", "## Per family (informational)", "", "| family | subdomains | median m | max m |", "|---|---:|---:|---:|"]
    fam = {}
    for S in subs.values():
        if S["m"] is not None:
            fam.setdefault(S["family"], []).append(S["m"])
    for f, v in sorted(fam.items()):
        L.append(f"| {f} | {len(v)} | {np.median(v):.4f} | {max(v):.4f} |")
    (REPO / "docs" / "COVERAGE_RESULT.md").write_text("\n".join(L) + "\n")


def selftest():
    """synthetic chunk: 2 rows, 4 docs over 3 subdomains; routing puts weight on 'dropped' expert 7 only for sub z."""
    global REPO
    with tempfile.TemporaryDirectory() as td:
        os.environ["V41_WORK"] = td
        w = Path(td); real_repo = REPO; REPO = w / "repo"; (REPO / "docs").mkdir(parents=True)
        c = w / "coverage" / "corpus_cov_a"; c.mkdir(parents=True)
        docs = [[("x", 5), ("y", 4)], [("z", 6), ("x", 3)]]
        rows, off = [], 0
        for r, dl in enumerate(docs):
            n = sum(k for _, k in dl)
            rows.append({"row": r, "bucket": "general", "offset": off, "length": n, "heldout": True,
                         "docs": [{"subdomain": s, "tokens": k, "id": f"{r}{j}"} for j, (s, k) in enumerate(dl)]})
            off += n
        (c / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        np.save(c / "tokens.npy", np.arange(off, dtype=np.int32)); np.save(c / "types.npy", np.full(off, -1, np.int8))
        np.save(c / "valid.npy", np.ones(off, np.uint8))
        P = {"chunks": [{"tag": "cov_a"}], "subdomains": {s: {"family": "f", "label": s} for s in "xyz"}}
        json.dump(P, open(w / "coverage" / "panel_report.json", "w"))
        (w / "thor" / "KU312").mkdir(parents=True)
        json.dump({"sha256": KEEPSET_SHA, "keep": {str(L): list(range(7)) for L in range(N_LAYERS)}},
                  open(w / "thor" / "KU312" / "keepset.json", "w"))
        (w / "s1").mkdir(); (w / "s1" / "STATUS").write_text("x cov_a s03_rc=0 validation_rc=0\n")
        rd = s03("cov_a") / "routing"; rd.mkdir(parents=True)
        idx = np.tile(np.arange(TOPK, dtype=np.uint16), (off, 1)); wt = np.full((off, TOPK), 0.5, np.float16)
        z0 = rows[1]["offset"]; idx[z0:z0 + 6, 0] = 7                 # sub z: 1 of 6 equal weights dropped
        for L in range(N_LAYERS):
            np.save(rd / f"L{L}_idx.npy", idx); np.save(rd / f"L{L}_w.npy", wt)
        td_ = s03("cov_a") / "teacher"; td_.mkdir()
        np.save(td_ / "top32_ids.npy", np.zeros((off, 32), np.int32)); np.save(td_ / "top32_logprob.npy", np.zeros((off, 32), np.float32))
        np.save(td_ / "nll_next.npy", np.zeros(off, np.float32))
        md = score_root("cov_a") / "A" / "metrics"; md.mkdir(parents=True)
        json.dump({"t": 1}, open(md.parent / "provenance.json", "w"))
        for r in rows:
            kl = np.arange(r["length"], dtype=np.float32)          # kl at position t = t
            np.savez(md / f"r{r['row']:05d}.npz", kl32=kl, top1=np.zeros(r["length"], np.int32), nll=np.zeros(r["length"], np.float32))
        res = report(["A"])
        S = res["subdomains"]
        assert abs(S["z"]["m"] - 1 / 6) < 1e-6 and S["x"]["m"] == 0 and S["y"]["m"] == 0, S
        # row 0: x = tokens 0-4 (BOS 0), y = 5-8 (BOS 5). positions predicting x non-BOS targets 1-4: t = 0..3 -> sum 6
        # row 1: z = 0-5 (BOS 0) -> t = 0..4 sum 10; x = 6-8 (BOS 6) -> targets 7, 8: t = 6, 7 -> sum 13
        # y: targets 6, 7, 8 -> t = 5, 6, 7 -> sum 18 / 3
        assert S["x"]["k"]["A"]["n"] == 6 and abs(S["x"]["k"]["A"]["k"] - 19 / 6) < 1e-9, S["x"]
        assert S["y"]["k"]["A"]["n"] == 3 and abs(S["y"]["k"]["A"]["k"] - 6.0) < 1e-9, S["y"]
        assert S["z"]["k"]["A"]["n"] == 5 and abs(S["z"]["k"]["A"]["k"] - 2.0) < 1e-9, S["z"]
        # flag arithmetic on a fixed vector: 20 values at 0.10 +- spread, one at 0.5
        v = {f"s{i}": {"m": 0.10 + 0.001 * i, "k": {}} for i in range(20)}
        v["big"] = {"m": 0.5, "k": {}}
        assert list(apply_rule(v, [])["flags"]) == ["big"]
        REPO = real_repo
    print("selftest PASS")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "rows":
        print(",".join(map(str, rows_for(sys.argv[2]))))
    elif sys.argv[1] == "report":
        report(sys.argv[2:] or ["U312g"])
    elif sys.argv[1] == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)
