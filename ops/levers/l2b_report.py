#!/usr/bin/env python3
"""Lever 2b gate report (docs/levers/LEVER2_PLAN.md "Arm 2b: REGISTERED", 2026-12-06 05:58, written before data).

G1  = the 2a gate verbatim (ops/levers/l2_report.py logic): U312g control vs U2b = KU312_2b + GPTQ overlay, same engine
      binary, every S10 L1 held-out row in $W/lever2/ab; PASS needs overall d CI-upper < 0, no bucket CI-lower > 0,
      2b 8k AR >= 24.0, expert bytes <= control; VOID if the control's kl32 drifts > 0.01 from lever 1's 0.4730.
C1  = code:CSS paired d of k (token-mean kl32 per doc, doc bootstrap 10,000 resamples, seed 0) CI-upper < 0.
C2  = lang:zul_Latn d k CI-upper < 0, ONLY if upgrades were bought (selection leftover > 0); skipped otherwise.
C3  = no subdomain newly flagged under the 12-04 12:18 rule (2b's m from 2b's own keep set, 2b's k fences from 2b's
      own results), AND no family-pooled d k (essential_web, fw2, github_code+hdl) with CI-lower > 0.
Does NOT touch $W/coverage/results.json or docs/COVERAGE_RESULT.md (the shipped U312g coverage report).
Writes docs/levers/LEVER2B_RESULT.md and $W/lever2/b/results.json. Run with cwd ~/v41-s5:
  python3 ~/deepseek-v4.1-flash-reap-thor/ops/levers/l2b_report.py [report|selftest]
"""
import json, sys
from pathlib import Path
V = Path.home() / "v41-s5"
MAIN = Path.home() / "deepseek-v4.1-flash-reap-thor"
sys.path.insert(0, str(V))
sys.path.insert(1, str(MAIN))
import numpy as np  # noqa: E402
from ops.lib import env, metrics, stats  # noqa: E402
from ops.s5 import s10_l1 as S  # noqa: E402

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("cov_report", MAIN / "ops" / "coverage" / "report.py")
CR = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(CR)

W = env.WORK
AB = W / "lever2" / "ab"
B2 = W / "lever2" / "b"
BENCH = MAIN / "ops" / "logs" / "fa" / "bench"
ARMS = ("U312g", "U2b")
SEED, DRAWS = 0, 10_000


def fam(sub):
    return {"fdc": "essential_web", "lang": "fw2", "code": "github_code+hdl", "hdl": "github_code+hdl"}[sub.split(":")[0]]


def paired_boot(sc, sb, n):
    """docs resampled jointly: d = sum(sb)/sum(n) - sum(sc)/sum(n). Returns mean, lo, hi."""
    rng = np.random.default_rng(SEED)
    k = n.size
    i = rng.integers(0, k, (DRAWS, k))
    v = (sb[i].sum(1) - sc[i].sum(1)) / n[i].sum(1)
    return float((sb.sum() - sc.sum()) / n.sum()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def g1():
    ref = json.load(open(W / "lever1" / "results.json"))["table"][0]["lever"]
    prov, data = {}, {a: [] for a in ARMS}
    for i, p in enumerate(S.PANELS):
        rows, _ = S.rowset(p)
        if not rows:
            continue
        C, T = metrics.corpus(S.corp(p)), metrics.teacher(S.teach(p))
        for a in ARMS:
            prov[f"{p}/{a}"] = json.load(open(AB / p / a / "provenance.json"))
            x = dict(metrics.load_arm(AB / p, a, rows, C, T))
            pre = "" if p == "old_confirm" else "s1_"
            x["bucket"] = np.array(["dsml50k" if p == "dsml50k" else pre + str(b) for b in x["bucket"]], dtype=object)
            x["row"] = x["row"] + i * 1_000_000
            data[a].append(x)
    shas = {v["bin_sha256"] for v in prov.values()}
    if len(shas) != 1:
        raise SystemExit(f"arms scored with different engine binaries: {shas}")
    for k, v in prov.items():
        if v["overlay"] is None or Path(v["overlay"]).name != "overlay_nvfp4_gptq":
            raise SystemExit(f"{k}: overlay {v['overlay']}, expected overlay_nvfp4_gptq")
        want = "KU312_2b" if k.endswith("U2b") else "KU312"
        if Path(v["ckpt"]).name != want:
            raise SystemExit(f"{k}: ckpt {v['ckpt']}, expected {want}")
    cat = {a: {k: np.concatenate([q[k] for q in v]) for k in v[0]} for a, v in data.items()}
    c, g = cat["U312g"], cat["U2b"]
    if not (np.array_equal(c["row"], g["row"]) and np.array_equal(c["pos"], g["pos"])):
        raise SystemExit("arms are not on the same tokens")
    table = []
    for b in ["overall"] + sorted(set(c["bucket"])):
        sel = np.ones(c["row"].size, bool) if b == "overall" else (c["bucket"] == b)
        d = stats.paired_diff(g["kl32"][sel], c["kl32"][sel], c["row"][sel])
        table.append({"bucket": b, "rows": int(np.unique(c["row"][sel]).size), "tokens": int(sel.sum()),
                      "control": float(c["kl32"][sel].mean()), "lever": float(g["kl32"][sel].mean()),
                      "top1_control": float(c["agree"][sel].mean()), "top1_lever": float(g["agree"][sel].mean()),
                      "d": {k: d[k] for k in ("mean", "lo", "hi", "excludes_zero")}})
    ov = table[0]
    sp = {}
    for a, tag in (("control", "KU312L2c_c8k_ar"), ("lever", "KU312L2b_c8k_ar")):
        f = BENCH / f"{tag}.json"
        sp[a] = json.load(open(f))["decode_tok_s"] if f.exists() else None
    eb = {a: json.load(open(W / p / "thor.json"))["expert_bytes"] for a, p in (("control", "thor/KU312"), ("lever", "lever2/b/KU312_2b"))}
    out = {"void": abs(ov["control"] - ref) > 0.01, "quality_pass": ov["d"]["hi"] < 0,
           "speed_pass": sp["lever"] is not None and sp["lever"] >= 24.0,
           "buckets_worse": [t["bucket"] for t in table[1:] if t["d"]["lo"] > 0],
           "bytes_pass": eb["lever"] <= eb["control"] and eb["lever"] <= 97_564_262_400,
           "expert_bytes": eb, "speed_8k_ar": sp, "lever1_u312g_kl32": ref, "table": table, "provenance": prov,
           "engine_sha256": next(iter(shas))}
    out["pass"] = (not out["void"]) and out["quality_pass"] and out["speed_pass"] and not out["buckets_worse"] and out["bytes_pass"]
    return out


def coverage():
    P = json.load(open(W / "coverage" / "panel_report.json"))
    shipped = json.load(open(W / "coverage" / "results.json"))
    K2 = json.load(open(W / "lever2" / "b" / "KU312_2b" / "keepset.json"))
    info = json.load(open(B2 / "plan_2b.info.json"))
    if K2["sha256"] != info["keepset_sha256"]:
        raise SystemExit("2b keepset sha != plan_2b.info.json")
    keep2 = [np.asarray(K2["keep"][str(L)], np.int64) for L in range(CR.N_LAYERS)]
    per = {s: {"c": [], "b": [], "n": [], "dw": 0.0, "tw": 0.0} for s in P["subdomains"]}
    prov = {}
    for ch in P["chunks"]:
        tag = ch["tag"]
        if not CR.teacher_ok(tag):
            raise SystemExit(f"{tag}: teacher not validated")
        C = metrics.corpus(CR.corp(tag))
        tok_doc, docs = CR.doc_table(C)
        rows = CR.rows_for(tag)
        ks = {}
        for a in ARMS:
            md = CR.score_root(tag) / a / "metrics"
            miss = [r for r in rows if not (md / f"r{r:05d}.npz").exists()]
            if miss:
                raise SystemExit(f"{tag}:{a}: {len(miss)} kl rows missing")
            prov[f"{tag}:{a}"] = json.load(open(md.parent / "provenance.json"))
            ks[a] = CR.doc_kl(tag, a, C, docs, tok_doc, rows)
        if not np.array_equal(ks["U312g"][1], ks["U2b"][1]):
            raise SystemExit(f"{tag}: arms scored different positions")
        dw, tw = CR.dropped_mass(tag, tok_doc, len(docs), keep2)
        for i, d in enumerate(docs):
            q = per[d["sub"]]
            q["c"].append(ks["U312g"][0][i]); q["b"].append(ks["U2b"][0][i]); q["n"].append(ks["U312g"][1][i])
            q["dw"] += dw[i]; q["tw"] += tw[i]
    if len({v["bin_sha256"] for v in prov.values()}) != 1:
        raise SystemExit("coverage arms scored with different engine binaries")
    subs, d_sub, famp = {}, {}, {}
    for s, q in per.items():
        c, b, n = (np.array(q[k]) for k in ("c", "b", "n"))
        u = n > 0
        subs[s] = {"m": q["dw"] / q["tw"] if q["tw"] > 0 else None, "k": {}}
        if u.any():
            lo, hi = CR.boot_ci(b[u], n[u])
            subs[s]["k"]["U2b"] = {"k": float(b.sum() / n.sum()), "lo": lo, "hi": hi, "docs": int(u.sum()), "n": int(n.sum())}
            mn, dlo, dhi = paired_boot(c[u], b[u], n[u])
            d_sub[s] = {"d": mn, "lo": dlo, "hi": dhi, "docs": int(u.sum())}
            f = famp.setdefault(fam(s), {"c": [], "b": [], "n": []})
            f["c"].append(c[u]); f["b"].append(b[u]); f["n"].append(n[u])
    d_fam = {}
    for f, q in famp.items():
        mn, lo, hi = paired_boot(*(np.concatenate(q[k]) for k in ("c", "b", "n")))
        d_fam[f] = {"d": mn, "lo": lo, "hi": hi}
    R2 = CR.apply_rule(subs, ["U2b"])
    old = shipped["flags"]
    new_flags = {}
    for s, fl in R2["flags"].items():
        for x in fl:
            was = ("a" in old.get(s, [])) if x == "a" else ("b:U312g" in old.get(s, []))
            if not was:
                new_flags.setdefault(s, []).append(x)
    sel = json.load(open(B2 / "selection.json"))
    c2_applies = sel["total_leftover_bytes"] > 0
    out = {"C1": d_sub.get("code:CSS"), "C1_pass": d_sub.get("code:CSS", {}).get("hi", 1.0) < 0,
           "C2_applies": c2_applies, "C2": d_sub.get("lang:zul_Latn"),
           "C2_pass": (d_sub.get("lang:zul_Latn", {}).get("hi", 1.0) < 0) if c2_applies else None,
           "new_flags": new_flags, "family_d": d_fam,
           "families_worse": [f for f, v in d_fam.items() if v["lo"] > 0],
           "m_2b": {s: v["m"] for s, v in subs.items()}, "fences_2b": {"m": R2["m_fences"], "k": R2["k_fences"]},
           "d_sub": d_sub, "provenance": prov}
    out["C3_pass"] = not new_flags and not out["families_worse"]
    out["pass"] = out["C1_pass"] and (out["C2_pass"] if c2_applies else True) and out["C3_pass"]
    return out


def report():
    G, Cv = g1(), coverage()
    verdict = "VOID" if G["void"] else ("PASS" if G["pass"] and Cv["pass"] else "FAIL")
    res = {"ts": env.now(), "verdict": verdict, "gate": "docs/levers/LEVER2_PLAN.md Arm 2b REGISTERED 2026-12-06 05:58",
           "G1": G, "coverage": Cv}
    env.atomic_json(B2 / "results.json", res)
    f4 = lambda x: "n/a" if x is None else f"{x:.4f}"
    ov = G["table"][0]
    ci = lambda v: "n/a" if not v else f"{v['d']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]"
    L = ["# Lever 2 result, arm 2b: byte-neutral expert swap (3 swaps, swap-only)", "",
         f"Gate registered 2026-12-06 05:58 (docs/levers/LEVER2_PLAN.md \"Arm 2b: REGISTERED\"), before data. Written "
         f"{res['ts']} by ops/levers/l2b_report.py. All numbers measured.", "",
         f"**Verdict: {verdict}.**", "",
         f"- G1 (2a gate verbatim): overall d = {ov['d']['mean']:+.4f} [{ov['d']['lo']:+.4f}, {ov['d']['hi']:+.4f}] "
         f"(upper < 0: {'yes' if G['quality_pass'] else 'no'}); buckets significantly worse: {G['buckets_worse'] or 'none'}; "
         f"8k AR 2b {G['speed_8k_ar']['lever']} vs control {G['speed_8k_ar']['control']} tok/s (floor 24.0: "
         f"{'yes' if G['speed_pass'] else 'no'}); expert bytes {G['expert_bytes']['lever']:,} vs {G['expert_bytes']['control']:,}; "
         f"control kl32 {ov['control']:.4f} vs lever-1 {G['lever1_u312g_kl32']:.4f} ({'VOID' if G['void'] else 'within 0.01'}).",
         f"- C1 code:CSS d k = {ci(Cv['C1'])} (upper < 0: {'yes' if Cv['C1_pass'] else 'no'}).",
         f"- C2 lang:zul_Latn d k = {ci(Cv['C2'])}: " + ("applies" if Cv["C2_applies"] else "skipped (swap-only: 0 leftover bytes, rule step 5)") +
         ("" if not Cv["C2_applies"] else f" (upper < 0: {'yes' if Cv['C2_pass'] else 'no'})") + ".",
         f"- C3: new flags {Cv['new_flags'] or 'none'}; families with d k CI-lower > 0: {Cv['families_worse'] or 'none'} "
         f"({'pass' if Cv['C3_pass'] else 'fail'}).", "",
         f"Engine sha256 {G['engine_sha256'][:16]}.", "",
         "| bucket | rows | tokens | control kl32 / top-1 | 2b kl32 / top-1 | d (2b - control) [95% CI] |", "|---|---|---|---|---|---|"]
    for t in G["table"]:
        L.append(f"| {t['bucket']} | {t['rows']} | {t['tokens']:,} | {f4(t['control'])} / {f4(t['top1_control'])} | "
                 f"{f4(t['lever'])} / {f4(t['top1_lever'])} | {t['d']['mean']:+.4f} [{t['d']['lo']:+.4f}, {t['d']['hi']:+.4f}] |")
    L += ["", "| coverage family | d k (2b - control) [95% CI] |", "|---|---|"]
    for f, v in sorted(Cv["family_d"].items()):
        L.append(f"| {f} | {ci(v)} |")
    (MAIN / "docs" / "levers" / "LEVER2B_RESULT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


def selftest():
    rng = np.random.default_rng(1)
    n = rng.integers(50, 200, 40).astype(float)
    c = n * rng.uniform(0.3, 0.6, 40)
    m, lo, hi = paired_boot(c, c, n)
    assert m == 0 and lo == 0 and hi == 0
    m, lo, hi = paired_boot(c, c - 0.05 * n, n)
    assert abs(m + 0.05) < 1e-12 and hi < 0, (m, lo, hi)
    assert fam("code:CSS") == fam("hdl:VHDL") and fam("lang:zul_Latn") == "fw2" and fam("fdc:500") == "essential_web"
    print("selftest PASS")


if __name__ == "__main__":
    {"report": report, "selftest": selftest}[(sys.argv[1:] or ["report"])[0]]()
