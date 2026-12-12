#!/usr/bin/env python3
"""Lever 3 gate report (gate text: docs/levers/LEVER3_PLAN.md "Gate text", REGISTERED 2026-12-07 tick 168; plumbing
P1-P3 registered tick 172; the DSML-position kl32 (reported only) registered tick 172; implementation choices below
registered in SPRINT_LOG tick 173 before any gate data). CPU only; reads what ops/levers/l3_gate.sh wrote.

Item 1 (loops, primary): the five L2 code-gen suites, candidate L3c.l2 vs the control tag in $W/lever3/gate/control_tag
  (U312g, or U312gR after a P3 FAIL). Pairing keys (suite, harness_version, item_ids_sha256, gen, seqmax) must be equal
  in both raw headers and both files complete, else the report refuses (SystemExit). Same item-id set required.
  Loop = finish_reason "length" and the last 3,000 chars of content repeat one non-empty line >= 5 times
  (ops/eval/l2_loops.repetitive, the S10 L2 definition; content from the raw file). Pass/fail per item from
  <suite>.rescored.jsonl for kernelbench (required in both arms), else the raw file (e2_stats.passed).
  PASS iff pooled loops(cand) < loops(ctrl) AND exact McNemar on the discordant loop pairs p < 0.05 AND the pooled
  pass-rate paired difference (cand - ctrl) has 95% CI lower bound > -0.02 (item bootstrap, 10,000 resamples, seed 0,
  percentile).
Item 2 (no knowledge loss): held-out L1 kl32 (replay.unit_head definition, as stored by s5_g3) of L3c vs U312g in
  $W/lever2/ab/<panel>/ over every panel with held-out rows; overall paired d (stats.paired_diff, row-cluster
  bootstrap, L3c - U312g) CI upper < +0.01 AND no S10 L1 bucket with d CI lower > 0; AND each guard.* suite not worse:
  fails iff the candidate passes fewer paired items AND exact McNemar p < 0.05.
Item 3 (speed): 8k AR decode tok/s KU312L3c_c8k_ar vs KU312L1g_c8k_ar (same argv); noise = max(control max-min,
  candidate max-min, 1% of the control mean); PASS iff cand mean >= control mean - noise.
Reported only: kl32 at DSML-block positions (scored position t whose target token t+1 has flags & 2, the
  validate_pass.py FLAGS["dsml_block"] convention) of the held-out L1 rows, with n positions.
Verdict PASS iff items 1-3 all PASS. A gate null (verdict.json "best step 0") is reported as FAIL (null).
Writes $W/lever3/gate/results.json and docs/levers/LEVER3_RESULT.md.

  .venv/bin/python -I ops/levers/l3_report.py [report|selftest]      (cwd = this repo)
"""
import json, os, sys
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2]
V = Path.home() / "v41-s5"
sys.path.insert(0, str(V))
sys.path.insert(1, str(MAIN / "ops" / "eval"))
import numpy as np  # noqa: E402

W = Path.home() / "models" / "v41-work"
G = W / "lever3" / "gate"
RES = W / "eval_results"
BENCH = MAIN / "ops" / "logs" / "fa" / "bench"
CODE = ["gamedev.humanevalpack_rust", "mlsys.kernelbench_l1", "quantum.qiskit_he_hard", "rtl.verilogeval_v2", "rtl.rtllm"]
GUARD = ["guard.ifeval", "guard.mmlu_pro", "guard.toolcall_parse", "guard.toolfmt"]
KEYS = ("suite", "harness_version", "item_ids_sha256", "gen", "seqmax")
SEED, DRAWS = 0, 10_000
DSML_FLAG = 2


def repetitive(text):
    import l2_loops
    return l2_loops.repetitive(text)


def mcnemar_exact(b, c):
    import e2_stats
    return e2_stats.mcnemar(b, c)


def raw_items(path):
    """items after the last header + that header; refuses an incomplete file"""
    h, items, done = None, {}, False
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            t = r.get("type")
            if t == "header":
                h, items, done = r, {}, False
            elif t == "summary":
                done = True
            elif "id" in r and (t == "item" or "finish_reason" in r):   # guard.toolfmt rows: type item, no finish_reason
                items[r["id"]] = r
    if not done:
        raise SystemExit(f"{path}: incomplete (no summary line)")
    return h, items


def scored_items(path):
    import e2_stats
    return e2_stats.load(path)


def suite_pair(cand_dir, ctrl_dir, s):
    """-> (ids, cand_raw, ctrl_raw, cand_scored, ctrl_scored)"""
    out = []
    for d in (cand_dir, ctrl_dir):
        raw = d / f"{s}.jsonl"
        h, it = raw_items(raw)
        resc = d / f"{s}.rescored.jsonl"
        if s.startswith("mlsys.kernelbench") and not resc.exists():
            raise SystemExit(f"{resc}: kernelbench not rescored")
        sc = scored_items(resc) if resc.exists() else it
        out.append((h, it, sc))
    (hc, ic, sc_c), (hk, ik, sc_k) = out
    bad = [k for k in KEYS if (hc or {}).get(k) != (hk or {}).get(k)]
    if bad:
        raise SystemExit(f"{s}: pairing keys differ {bad} (refused, as run.py compare)")
    if set(ic) != set(ik) or set(sc_c) != set(ic) or set(sc_k) != set(ik):
        raise SystemExit(f"{s}: item id sets differ")
    return sorted(ic), ic, ik, sc_c, sc_k


def is_loop(r):
    return r.get("finish_reason") == "length" and repetitive(r.get("content"))


def boot_diff_ci(x, y):
    """paired mean(x - y) over items, item bootstrap percentile 95% CI"""
    d = np.asarray(x, np.float64) - np.asarray(y, np.float64)
    rng = np.random.default_rng(SEED)
    i = rng.integers(0, d.size, (DRAWS, d.size))
    v = d[i].mean(1)
    return float(d.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def item1_stats(loop_c, loop_k, pass_c, pass_k):
    lc, lk = np.asarray(loop_c, bool), np.asarray(loop_k, bool)
    b, c = int((lc & ~lk).sum()), int((~lc & lk).sum())          # cand-only loops, ctrl-only loops
    p = mcnemar_exact(b, c)
    m, lo, hi = boot_diff_ci(np.asarray(pass_c, float), np.asarray(pass_k, float))
    out = {"n": int(lc.size), "loops_cand": int(lc.sum()), "loops_ctrl": int(lk.sum()), "cand_only": b, "ctrl_only": c,
           "mcnemar_p": p, "pass_cand": int(np.sum(pass_c)), "pass_ctrl": int(np.sum(pass_k)),
           "pass_diff": {"mean": m, "lo": lo, "hi": hi}}
    out["pass"] = bool(out["loops_cand"] < out["loops_ctrl"] and p < 0.05 and lo > -0.02)
    return out


def item1(ctrl, cand="L3c"):
    import e2_stats
    per, L = {}, {"lc": [], "lk": [], "pc": [], "pk": []}
    for s in CODE:
        ids, ic, ik, sc, sk = suite_pair(RES / f"{cand}.l2", RES / f"{ctrl}.l2", s)
        lc = [is_loop(ic[i]) for i in ids]; lk = [is_loop(ik[i]) for i in ids]
        pc = [e2_stats.passed(sc[i]) for i in ids]; pk = [e2_stats.passed(sk[i]) for i in ids]
        per[s] = {"n": len(ids), "loops_cand": sum(lc), "loops_ctrl": sum(lk), "trunc_cand": sum(ic[i].get("finish_reason") == "length" for i in ids),
                  "trunc_ctrl": sum(ik[i].get("finish_reason") == "length" for i in ids), "pass_cand": sum(pc), "pass_ctrl": sum(pk)}
        L["lc"] += lc; L["lk"] += lk; L["pc"] += pc; L["pk"] += pk
    out = item1_stats(L["lc"], L["lk"], L["pc"], L["pk"])
    out["suites"] = per
    return out


def guard_ok(c):
    return not (c["a"] < c["b"] and c["p"] < 0.05)


def guards(ctrl, cand="L3c"):
    import e2_stats
    out = {}
    for s in GUARD:
        ids, ic, ik, sc, sk = suite_pair(RES / f"{cand}.l2", RES / f"{ctrl}.l2", s)
        c = e2_stats.compare({i: sc[i] for i in ids}, {i: sk[i] for i in ids}, s)   # a = candidate, b = control
        if not ids:
            raise SystemExit(f"{s}: 0 paired items (guard would pass vacuously)")
        c["ok"] = guard_ok(c)
        out[s] = c
    return out


def item2(lever="L3c"):
    from ops.lib import metrics, stats
    from ops.s5 import s10_l1 as S
    AB = W / "lever2" / "ab"
    data, prov, dsml = {"U312g": [], lever: []}, {}, {"U312g": [], lever: []}
    noflags = set()
    for i, p in enumerate(S.PANELS):
        rows, _ = S.rowset(p)
        if not rows:
            continue
        C, T = metrics.corpus(S.corp(p)), metrics.teacher(S.teach(p))
        ff = Path(S.corp(p)) / "flags.npy"
        fl = np.load(ff, mmap_mode="r") if ff.exists() else None          # old_confirm (pre-S1 corpus) has no flags
        if fl is None:
            noflags.add(p)
        for a in data:
            pv = AB / p / a / "provenance.json"
            if not pv.exists():
                raise SystemExit(f"{pv} missing: item 2 rows not scored")
            prov[f"{p}/{a}"] = json.load(open(pv))
            x = dict(metrics.load_arm(AB / p, a, rows, C, T))
            pre = "" if p == "old_confirm" else "s1_"
            x["bucket"] = np.array(["dsml50k" if p == "dsml50k" else pre + str(b) for b in x["bucket"]], dtype=object)
            x["row"] = x["row"] + i * 1_000_000
            data[a].append(x)
            m = []
            for r in rows:
                f = metrics.row_frame(C, T, r)
                nxt = np.zeros(f["n"], bool)
                if fl is not None:
                    nxt[:-1] = (np.asarray(fl[f["g"]])[1:] & DSML_FLAG) > 0
                m.append(nxt[f["scored"]])
            dsml[a].append(np.concatenate(m) if m else np.zeros(0, bool))
    shas = {v["bin_sha256"] for v in prov.values()}
    if len(shas) != 1:
        raise SystemExit(f"arms scored with different engine binaries: {shas}")
    for k, v in prov.items():
        if v["overlay"] is None or Path(v["overlay"]).name != "overlay_nvfp4_gptq":
            raise SystemExit(f"{k}: overlay {v['overlay']}")
        want = "cand" if k.endswith("/L3c") else "KU312"
        if Path(v["ckpt"]).name != want:
            raise SystemExit(f"{k}: ckpt {v['ckpt']}, expected {want}")
    cat = {a: {k: np.concatenate([q[k] for q in v]) for k in v[0]} for a, v in data.items()}
    c, g = cat["U312g"], cat[lever]
    if not (np.array_equal(c["row"], g["row"]) and np.array_equal(c["pos"], g["pos"])):
        raise SystemExit("arms are not on the same tokens")
    table = []
    for b in ["overall"] + sorted(set(c["bucket"])):
        sel = np.ones(c["row"].size, bool) if b == "overall" else (c["bucket"] == b)
        d = stats.paired_diff(g["kl32"][sel], c["kl32"][sel], c["row"][sel])
        table.append({"bucket": b, "rows": int(np.unique(c["row"][sel]).size), "tokens": int(sel.sum()),
                      "control": float(c["kl32"][sel].mean()), "lever": float(g["kl32"][sel].mean()),
                      "d": {k: d[k] for k in ("mean", "lo", "hi", "excludes_zero")}})
    dm = np.concatenate(dsml["U312g"])
    assert dm.size == c["row"].size and np.array_equal(dm, np.concatenate(dsml[lever]))
    rep = {"n_positions": int(dm.sum()), "rows": int(np.unique(c["row"][dm]).size), "panels_without_flags": sorted(noflags)}
    if dm.any():
        d = stats.paired_diff(g["kl32"][dm], c["kl32"][dm], c["row"][dm])
        rep.update(control=float(c["kl32"][dm].mean()), lever=float(g["kl32"][dm].mean()),
                   d={k: d[k] for k in ("mean", "lo", "hi")})
    out = {"table": table, "overall_pass": table[0]["d"]["hi"] < 0.01,
           "buckets_worse": [t["bucket"] for t in table[1:] if t["d"]["lo"] > 0], "dsml_reported": rep,
           "engine_sha256": next(iter(shas)), "provenance": prov}
    out["kl_pass"] = out["overall_pass"] and not out["buckets_worse"]
    return out


def speed_verdict(ctrl, cand):
    noise = max(ctrl["max"] - ctrl["min"], cand["max"] - cand["min"], 0.01 * ctrl["mean"])
    return {"control": ctrl, "candidate": cand, "noise": noise, "pass": cand["mean"] >= ctrl["mean"] - noise}


def item3():
    def rd(tag):
        f = BENCH / f"{tag}.json"
        if not f.exists():
            raise SystemExit(f"{f} missing")
        d = json.load(open(f))
        return {"tag": tag, "mean": d["decode_tok_s"], "min": d["decode_tok_s_min"], "max": d["decode_tok_s_max"],
                "runs": d["runs"], "ckpt": d["ckpt"]}
    return speed_verdict(rd("KU312L1g_c8k_ar"), rd("KU312L3c_c8k_ar"))


def report():
    from ops.lib import env
    vf = G / "verdict.json"
    if vf.exists() and "best step 0" in json.load(open(vf)).get("reason", ""):
        res = {"ts": env.now(), "verdict": "FAIL", "null": True, "reason": json.load(open(vf))["reason"]}
        env.atomic_json(G / "results.json", res)
        (MAIN / "docs" / "levers" / "LEVER3_RESULT.md").write_text(
            "# Lever 3 result: norm-gain KD against loops\n\n**Verdict: FAIL (null).** Training's best evaluation was step 0 "
            "(unmodified gains), so there is no distinct candidate (rule registered tick 172). The release proceeds with "
            f"U312 + GPTQ.\n\nWritten {res['ts']} by ops/levers/l3_report.py.\n")
        print("FAIL (null)")
        return
    for f in ("p12.json", "p3.json", "control_tag"):
        if not (G / f).exists():
            raise SystemExit(f"{G / f} missing: gate job incomplete")
    ctrl = (G / "control_tag").read_text().strip()
    I1, I2, GU, I3 = item1(ctrl), item2(), guards(ctrl), item3()
    i2_pass = I2["kl_pass"] and all(v["ok"] for v in GU.values())
    verdict = "PASS" if I1["pass"] and i2_pass and I3["pass"] else "FAIL"
    res = {"ts": env.now(), "verdict": verdict, "control_tag": ctrl, "item1": I1, "item2": I2, "guards": GU,
           "item2_pass": i2_pass, "item3": I3, "p12": json.load(open(G / "p12.json")), "p3": json.load(open(G / "p3.json")),
           "gate": "docs/levers/LEVER3_PLAN.md Gate text REGISTERED 2026-12-07 tick 168"}
    env.atomic_json(G / "results.json", res)
    yn = lambda b: "yes" if b else "no"
    ov = I2["table"][0]
    pd = I1["pass_diff"]
    dr = I2["dsml_reported"]
    L = ["# Lever 3 result: norm-gain KD against loops (option A, 169 RMSNorm gains)", "",
         f"Gate registered 2026-12-07 tick 168 (docs/levers/LEVER3_PLAN.md \"Gate text\"), before data; plumbing checks "
         f"P1-P3 tick 172; report choices tick 173. Written {res['ts']} by ops/levers/l3_report.py. All numbers measured. "
         f"Control: {ctrl}.", "", f"**Verdict: {verdict}.**", "",
         f"- Item 1 (loops, 5 code-gen L2 suites pooled, n {I1['n']}): loops {I1['loops_cand']} vs {I1['loops_ctrl']} "
         f"(cand-only {I1['cand_only']}, ctrl-only {I1['ctrl_only']}, exact McNemar p {I1['mcnemar_p']:.3g}); pass rate "
         f"{I1['pass_cand']} vs {I1['pass_ctrl']}, paired diff {pd['mean']:+.4f} [{pd['lo']:+.4f}, {pd['hi']:+.4f}] "
         f"(lower > -0.02: {yn(pd['lo'] > -0.02)}). **{'PASS' if I1['pass'] else 'FAIL'}**.",
         f"- Item 2 (held-out L1 kl32): overall d {ov['d']['mean']:+.4f} [{ov['d']['lo']:+.4f}, {ov['d']['hi']:+.4f}] "
         f"(upper < +0.01: {yn(I2['overall_pass'])}); buckets significantly worse: {I2['buckets_worse'] or 'none'}; guards: "
         + ", ".join(f"{s} {v['a']}/{v['n']} vs {v['b']}/{v['n']} p {v['p']:.3g} ({'ok' if v['ok'] else 'WORSE'})" for s, v in GU.items())
         + f". **{'PASS' if i2_pass else 'FAIL'}**.",
         f"- Item 3 (8k AR): {I3['candidate']['mean']:.2f} ({I3['candidate']['min']:.2f}-{I3['candidate']['max']:.2f}) vs "
         f"{I3['control']['mean']:.2f} ({I3['control']['min']:.2f}-{I3['control']['max']:.2f}) tok/s, noise {I3['noise']:.2f}. "
         f"**{'PASS' if I3['pass'] else 'FAIL'}**.",
         f"- Reported only: kl32 at DSML-block positions (n {dr['n_positions']:,} in {dr['rows']} rows): "
         + (f"{dr['lever']:.4f} vs {dr['control']:.4f}, d {dr['d']['mean']:+.4f} [{dr['d']['lo']:+.4f}, {dr['d']['hi']:+.4f}]"
            if "d" in dr else "none") + f" (panels without token flags, excluded: {dr['panels_without_flags'] or 'none'}).", "",
         "| suite | n | loops cand / ctrl | trunc cand / ctrl | pass cand / ctrl |", "|---|---|---|---|---|"]
    for s, v in I1["suites"].items():
        L.append(f"| {s} | {v['n']} | {v['loops_cand']} / {v['loops_ctrl']} | {v['trunc_cand']} / {v['trunc_ctrl']} | "
                 f"{v['pass_cand']} / {v['pass_ctrl']} |")
    L += ["", "| L1 bucket | rows | tokens | control kl32 | lever kl32 | d [95% CI] |", "|---|---|---|---|---|---|"]
    for t in I2["table"]:
        L.append(f"| {t['bucket']} | {t['rows']} | {t['tokens']:,} | {t['control']:.4f} | {t['lever']:.4f} | "
                 f"{t['d']['mean']:+.4f} [{t['d']['lo']:+.4f}, {t['d']['hi']:+.4f}] |")
    L += ["", f"Engine sha256 {I2['engine_sha256'][:16]}."]
    (MAIN / "docs" / "levers" / "LEVER3_RESULT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


def selftest():
    # item 1 rule
    n = 600
    lk = np.zeros(n, bool); lk[:60] = True
    lc = np.zeros(n, bool); lc[:20] = True
    pk = np.zeros(n); pk[100:400] = 1
    r = item1_stats(lc, lk, pk.copy(), pk)
    assert r["pass"] and r["cand_only"] == 0 and r["ctrl_only"] == 40 and r["mcnemar_p"] < 1e-6, r
    assert not item1_stats(lk, lk, pk, pk)["pass"]                                   # no loop change
    pc = pk.copy(); pc[100:140] = 0                                                  # -0.067 pass rate
    assert not item1_stats(lc, lk, pc, pk)["pass"]
    lc2 = np.zeros(n, bool); lc2[:57] = True
    assert not item1_stats(lc2, lk, pk, pk)["pass"]                                  # 3 discordant: p >= 0.05
    m, lo, hi = boot_diff_ci(pk, pk)
    assert m == lo == hi == 0
    # loop detector (S10 definition)
    assert is_loop({"finish_reason": "length", "content": "x\n" + "same line\n" * 6})
    assert not is_loop({"finish_reason": "stop", "content": "same line\n" * 6})
    assert not is_loop({"finish_reason": "length", "content": "\n".join(f"l{i}" for i in range(50))})
    # guards
    assert guard_ok({"a": 50, "b": 50, "p": 1.0}) and guard_ok({"a": 60, "b": 50, "p": 0.001})
    assert not guard_ok({"a": 40, "b": 50, "p": 0.01}) and guard_ok({"a": 48, "b": 50, "p": 0.5})
    # speed
    c = {"mean": 25.08, "min": 25.02, "max": 25.13}
    assert speed_verdict(c, {"mean": 24.9, "min": 24.85, "max": 24.95})["pass"]          # within 1% floor
    assert not speed_verdict(c, {"mean": 24.6, "min": 24.55, "max": 24.65})["pass"]
    assert speed_verdict(c, {"mean": 26.0, "min": 25.9, "max": 26.1})["pass"]
    print("[l3-report] selftest PASS")


if __name__ == "__main__":
    {"report": report, "selftest": selftest}[(sys.argv[1:] or ["report"])[0]]()
