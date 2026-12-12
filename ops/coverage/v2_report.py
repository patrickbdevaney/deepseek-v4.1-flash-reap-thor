#!/usr/bin/env python3
"""Coverage panel v2 report (rule REGISTERED in docs/SPRINT_LOG.md before any v2 teacher data; see the
"Coverage panel v2" registration). CPU only (CUDA_VISIBLE_DEVICES=). Reuses ops/coverage/report.py's exact
accounting (doc_table, dropped_mass, doc_kl, boot_ci, fences, apply_rule), only the panel file differs.

  rows CHUNK          comma list of a v2 chunk's rows for the scorer (= report.py rows; every row held out)
  m                   m_s for the U312 keep-set (registered metric) and the ISTA Coder keep-set (reported) on every
                      v2 subdomain whose chunk's teacher pass validated; merged with v1 (results.json, m_ista.json);
                      flag (a) with v1's fences on the MERGED v1+v2 subdomain set -> $W/coverage/v2/m.json
  report [ARMS...]    m + k (default arm U312g) on merged v1+v2; flags (a) and (b) with v1's rule on the merged set
                      (primary) and on v2 alone (reported) -> $W/coverage/v2/results.json + docs/COVERAGE_RESULT_V2.md
  selftest            synthetic v1 + v2 panels: merge, fences, FDC-2 roll-up, VOID handling
"""
import ast
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "ops" / "coverage"))
import report as R  # noqa: E402
from ops.lib import env, metrics  # noqa: E402

ISTA_KEPT = Path("/home/patrickd/models/v41-work/h2h/ista/expert-selection/"
                 "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json")
DOC_MD = "COVERAGE_RESULT_V2.md"


def v2dir():
    return R.W() / "coverage" / "v2"


def panel():
    return json.load(open(v2dir() / "panel_report.json"))


def keepsets(with_ista=True):
    K = json.load(open(R.W() / "thor" / "KU312" / "keepset.json"))
    if K["sha256"] != R.KEEPSET_SHA:
        raise SystemExit(f"keepset sha {K['sha256']} != registered {R.KEEPSET_SHA}")
    out = {"U312": [np.asarray(K["keep"][str(L)], np.int64) for L in range(R.N_LAYERS)]}
    p = Path(os.environ.get("V2_ISTA_KEPT", ISTA_KEPT))
    if with_ista and p.exists():
        d = json.load(open(p))
        KI = d["kept_experts"]
        KI = ast.literal_eval(KI) if isinstance(KI, str) else KI
        out["ISTA"] = [np.asarray(KI[str(L)], np.int64) for L in range(R.N_LAYERS)]
        assert all(len(k) == 192 for k in out["ISTA"])
    return out


def collect(P, keeps, arms):
    """per subdomain accumulators over the chunks of panel P (v1 or v2 report json)."""
    subs = {s: {"family": v["family"], "label": v["label"], "docs": 0, "tokens": 0, "dw": {a: 0.0 for a in keeps},
                "tw": {a: 0.0 for a in keeps}, "ks": {}, "kn": {}} for s, v in P["subdomains"].items()}
    void, missing = {}, set()
    for ch in P["chunks"]:
        tag = ch["tag"]
        C = metrics.corpus(R.corp(tag))
        tok_doc, docs = R.doc_table(C)
        if not R.teacher_ok(tag):
            void[tag] = "teacher pass missing or validation failed"
            missing |= {d["sub"] for d in docs}
            continue
        for a, kp in keeps.items():
            dw, tw = R.dropped_mass(tag, tok_doc, len(docs), kp)
            for i, d in enumerate(docs):
                subs[d["sub"]]["dw"][a] += dw[i]; subs[d["sub"]]["tw"][a] += tw[i]
        for d in docs:
            subs[d["sub"]]["docs"] += 1; subs[d["sub"]]["tokens"] += d["n"]
        if arms:
            rows = R.rows_for(tag)
            for a in arms:
                md = R.score_root(tag) / a / "metrics"
                if not all((md / f"r{r:05d}.npz").exists() for r in rows):
                    void[f"{tag}:{a}"] = "kl rows missing"
                    continue
                ks, kn = R.doc_kl(tag, a, C, docs, tok_doc, rows)
                for i, d in enumerate(docs):
                    subs[d["sub"]]["ks"].setdefault(a, []).append(ks[i]); subs[d["sub"]]["kn"].setdefault(a, []).append(kn[i])
    out = {}
    for s, S in subs.items():
        o = {"family": S["family"], "label": S["label"], "docs": S["docs"], "tokens": S["tokens"],
             "m": {a: (S["dw"][a] / S["tw"][a] if S["tw"][a] > 0 else None) for a in keeps}, "k": {}}
        for a in S["ks"]:
            ks, kn = np.array(S["ks"][a]), np.array(S["kn"][a])
            u = kn > 0
            if u.any():
                lo, hi = R.boot_ci(ks[u], kn[u])
                o["k"][a] = {"k": float(ks.sum() / kn.sum()), "lo": lo, "hi": hi, "docs": int(u.sum()), "n": int(kn.sum())}
        out[s] = o
    return out, void, sorted(missing)


def flags(subs, arms, key="U312"):
    """v1's registered rule (report.apply_rule) on a {sub: {m, k}} view; m = the U312 keep-set value."""
    view = {s: {"m": v["m"].get(key), "k": v["k"]} for s, v in subs.items()
            if v["m"].get(key) is not None or v["k"]}
    return R.apply_rule(view, arms)


def fdc2_rollup(merged):
    """informational: FDC division = v1 fdc:NN + every v2 fdc3:NNx / fdc:NN, token-weighted m."""
    acc = {}
    for s, v in merged.items():
        if v["m"].get("U312") is None:
            continue
        if s.startswith("fdc3:"):
            div = s[5:7]
        elif s.startswith("fdc:"):
            div = s[4:6]
        else:
            continue
        a = acc.setdefault(div, {"subs": 0, "tokens": 0, "mw": 0.0})
        a["subs"] += 1; a["tokens"] += v["tokens"]; a["mw"] += v["m"]["U312"] * v["tokens"]
    return {d: {"subdomains": a["subs"], "tokens": a["tokens"], "m_U312": a["mw"] / a["tokens"]}
            for d, a in sorted(acc.items()) if a["tokens"]}


def v1_view(arms):
    """v1 numbers as already reported (results.json + m_ista.json), in the v2 schema."""
    res = json.load(open(R.W() / "coverage" / "results.json"))
    mi_p = R.W() / "coverage" / "m_ista.json"
    mi = json.load(open(mi_p)) if mi_p.exists() else {}
    out = {}
    for s, v in res["subdomains"].items():
        if v["m"] is None:
            continue
        out[s] = {"family": v["family"], "label": v["label"], "docs": v["docs"], "tokens": v["tokens"], "panel": "v1",
                  "m": {"U312": v["m"], **({"ISTA": mi[s]["m_ISTA"]} if s in mi else {})},
                  "k": {a: v["k"][a] for a in arms if a in v["k"]}}
    return out


def cmd_m():
    keeps = keepsets()
    P = panel()
    v2, void, missing = collect(P, keeps, [])
    for v in v2.values():
        v["panel"] = "v2"
    merged = {**v1_view([]), **{s: v for s, v in v2.items() if v["m"]["U312"] is not None}}
    res = {"ts": env.now(), "rule": "SPRINT_LOG coverage panel v2 registration (v1 rule 2026-12-04 12:18)",
           "manifest_sha256": P["manifest_sha256"], "keepsets": sorted(keeps), "void": void, "missing": missing,
           "flags_merged": flags(merged, []), "flags_v2_only": flags({s: v for s, v in merged.items()
                                                                      if v.get("panel") == "v2"}, []),
           "fdc2_rollup": fdc2_rollup(merged), "subdomains": merged}
    env.atomic_json(v2dir() / "m.json", res)
    fam = {}
    for v in merged.values():
        fam.setdefault((v["panel"], v["family"]), []).append(v["m"])
    for (p, f), ms in sorted(fam.items()):
        u = np.array([m["U312"] for m in ms]); i = [m["ISTA"] for m in ms if "ISTA" in m]
        print(f"  {p} {f:24s} n={len(ms):4d} m U312 median {np.median(u):.4f} max {u.max():.4f}"
              + (f"  ISTA median {np.median(i):.4f}" if i else ""))
    print("flags (a) merged:", res["flags_merged"]["flags"], "void:", void)
    return res


def cmd_report(arms):
    keeps = keepsets()
    P = panel()
    v2, void, missing = collect(P, keeps, arms)
    for v in v2.values():
        v["panel"] = "v2"
    merged = {**v1_view(arms), **{s: v for s, v in v2.items() if v["m"]["U312"] is not None}}
    res = {"ts": env.now(), "rule": "SPRINT_LOG coverage panel v2 registration (v1 rule 2026-12-04 12:18)",
           "manifest_sha256": P["manifest_sha256"], "arms": arms, "void": void, "missing": missing,
           "flags_merged": flags(merged, arms),
           "flags_v2_only": flags({s: v for s, v in merged.items() if v.get("panel") == "v2"}, arms),
           "fdc2_rollup": fdc2_rollup(merged), "subdomains": merged}
    env.atomic_json(v2dir() / "results.json", res)
    write_md(res)
    return res


def write_md(res):
    subs, arms, F = res["subdomains"], res["arms"], res["flags_merged"]
    L = ["# Knowledge coverage v1 + v2: per-subdomain dropped-set mass and fidelity", "",
         f"Rule: v1's registered fence rule (SPRINT_LOG 2026-12-04 12:18) applied to the merged v1+v2 panel, as "
         f"registered for v2 before any v2 data. Generated {res['ts']} by ops/coverage/v2_report.py; v2 manifest "
         f"sha256 {res['manifest_sha256'][:16]}. m = share of the unpruned teacher's top-6 routing weight on experts "
         f"the arm dropped (U312 registered; ISTA reported). k = token-mean kl32 vs the teacher (doc-bootstrap 95% CI).", ""]
    if res["void"]:
        L += ["**VOID:** " + "; ".join(f"{k}: {v}" for k, v in res["void"].items()), ""]
    Fm = F["m_fences"]
    if Fm:
        L.append(f"m fences (merged): median {Fm['median']:.4f}, Q3+3IQR {Fm['f3']:.4f}, 2 x median {2 * Fm['median']:.4f}.")
    for a, Fk in F["k_fences"].items():
        L.append(f"k fences ({a}, merged): median {Fk['median']:.4f}, Q3+1.5IQR {Fk['f15']:.4f}, Q3+3IQR {Fk['f3']:.4f}.")
    L += ["", "**Flagged (merged, primary):** " + (", ".join(f"{s} ({'/'.join(v)})" for s, v in F["flags"].items())
                                                    or "none"),
          "**Flagged (v2 only, reported):** " + (", ".join(f"{s} ({'/'.join(v)})" for s, v in
                                                          res["flags_v2_only"]["flags"].items()) or "none"), "",
          "| subdomain | panel | family | label | docs | tokens | m U312 | m ISTA | "
          + " | ".join(f"k {a} [95% CI]" for a in arms) + " | flag |",
          "|---|---|---|---|---:|---:|---:|---:|" + "---|" * len(arms) + "---|"]
    for s in sorted(subs, key=lambda s: -(subs[s]["m"].get("U312") or -1)):
        S = subs[s]
        ks = []
        for a in arms:
            x = S["k"].get(a)
            ks.append(f"{x['k']:.4f} [{x['lo']:.4f}, {x['hi']:.4f}]" if x else "n/a")
        mi = S["m"].get("ISTA")
        L.append(f"| {s} | {S.get('panel', '')} | {S['family']} | {str(S['label'])[:60]} | {S['docs']} | {S['tokens']} | "
                 f"{S['m']['U312']:.4f} | {'' if mi is None else f'{mi:.4f}'} | " + " | ".join(ks)
                 + f" | {'/'.join(F['flags'].get(s, []))} |")
    L += ["", "## FDC division roll-up (informational: v1 fdc:NN + v2 fdc3/fdc in the division)", "",
          "| division | subdomains | tokens | m U312 |", "|---|---:|---:|---:|"]
    for d, v in res["fdc2_rollup"].items():
        L.append(f"| {d} | {v['subdomains']} | {v['tokens']} | {v['m_U312']:.4f} |")
    (R.REPO / "docs" / DOC_MD).write_text("\n".join(L) + "\n")


def selftest():
    """synthetic v1 results + a one-chunk v2 panel; checks collect/merge/flags/roll-up/VOID through the real code."""
    with tempfile.TemporaryDirectory() as td:
        os.environ["V41_WORK"] = td
        w = Path(td)
        real = R.REPO
        R.REPO = w / "repo"; (R.REPO / "docs").mkdir(parents=True)
        (w / "coverage" / "v2").mkdir(parents=True)
        # v1: 20 subdomains with m 0.05..0.069
        v1 = {f"fdc:{10 + i}": {"family": "essential_web", "label": "x", "docs": 4, "tokens": 2048, "m": 0.05 + 0.001 * i,
                                "k": {"A": {"k": 0.5, "lo": 0.4, "hi": 0.6, "docs": 4, "n": 2000}}} for i in range(20)}
        json.dump({"subdomains": v1}, open(w / "coverage" / "results.json", "w"))
        # v2 chunk: 2 rows, docs of subdomains fdc3:101 (dropped-heavy), lang:x, cap:y (second chunk VOID)
        c = w / "coverage" / "corpus_cov_2a"; c.mkdir()
        docs = [[("fdc3:101", 5), ("lang:x", 4)], [("cap:y", 6)]]
        rows, off = [], 0
        for r, dl in enumerate(docs):
            n = sum(k for _, k in dl)
            rows.append({"row": r, "bucket": "general", "offset": off, "length": n, "heldout": True,
                         "docs": [{"subdomain": s, "tokens": k, "id": f"{r}{j}"} for j, (s, k) in enumerate(dl)]})
            off += n
        (c / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        np.save(c / "tokens.npy", np.arange(off, dtype=np.int32)); np.save(c / "types.npy", np.full(off, -1, np.int8))
        np.save(c / "valid.npy", np.ones(off, np.uint8))
        c2 = w / "coverage" / "corpus_cov_2b"; c2.mkdir()
        (c2 / "rows.jsonl").write_text(json.dumps({"row": 0, "bucket": "general", "offset": 0, "length": 3, "heldout": True,
                                                   "docs": [{"subdomain": "cap:z", "tokens": 3, "id": "z"}]}) + "\n")
        np.save(c2 / "tokens.npy", np.arange(3, dtype=np.int32)); np.save(c2 / "types.npy", np.full(3, -1, np.int8))
        np.save(c2 / "valid.npy", np.ones(3, np.uint8))
        P = {"manifest_sha256": "0" * 64, "chunks": [{"tag": "cov_2a"}, {"tag": "cov_2b"}],
             "subdomains": {s: {"family": s.split(":")[0], "label": s} for s in ("fdc3:101", "lang:x", "cap:y", "cap:z")}}
        json.dump(P, open(w / "coverage" / "v2" / "panel_report.json", "w"))
        (w / "thor" / "KU312").mkdir(parents=True)
        json.dump({"sha256": R.KEEPSET_SHA, "keep": {str(L): list(range(7)) for L in range(R.N_LAYERS)}},
                  open(w / "thor" / "KU312" / "keepset.json", "w"))
        (w / "s1").mkdir(); (w / "s1" / "STATUS").write_text("x cov_2a s03_rc=0 validation_rc=0\n")
        rd = R.s03("cov_2a") / "routing"; rd.mkdir(parents=True)
        idx = np.tile(np.arange(R.TOPK, dtype=np.uint16), (off, 1)); wt = np.full((off, R.TOPK), 0.25, np.float16)
        idx[0:5, :3] = [7, 8, 9]                      # fdc3:101: 3 of 6 equal weights on dropped experts
        for L in range(R.N_LAYERS):
            np.save(rd / f"L{L}_idx.npy", idx); np.save(rd / f"L{L}_w.npy", wt)
        os.environ["V2_ISTA_KEPT"] = str(w / "nope.json")
        res = cmd_m()
        S = res["subdomains"]
        assert abs(S["fdc3:101"]["m"]["U312"] - 0.5) < 1e-6 and S["lang:x"]["m"]["U312"] == 0, S
        assert "cap:z" not in S and res["void"] == {"cov_2b": "teacher pass missing or validation failed"}, res["void"]
        assert res["missing"] == ["cap:z"]
        assert "fdc3:101" in res["flags_merged"]["flags"], res["flags_merged"]
        assert res["fdc2_rollup"]["10"]["subdomains"] == 2 and res["fdc2_rollup"]["10"]["tokens"] == 2048 + 5
        assert S["fdc:10"]["panel"] == "v1" and S["fdc3:101"]["panel"] == "v2"
        R.REPO = real
    print("v2_report selftest PASS")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "rows":
        print(",".join(map(str, R.rows_for(sys.argv[2]))))
    elif sys.argv[1] == "m":
        cmd_m()
    elif sys.argv[1] == "report":
        cmd_report(sys.argv[2:] or ["U312g"])
    elif sys.argv[1] == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)
