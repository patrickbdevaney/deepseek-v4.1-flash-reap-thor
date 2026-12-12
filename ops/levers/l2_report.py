#!/usr/bin/env python3
"""Lever 2 arm 2a A/B report (docs/levers/LEVER2_PLAN.md gate, registered 2026-12-03 16:55 before data).
U312g = KU312 + GPTQ overlay (control, re-run), U2a = KU312_2a (re-allocated upgrades) + GPTQ overlay, same engine binary,
every S10 L1 held-out text row. d = kl32(U2a) - kl32(U312g), 95% row-cluster bootstrap CI (stats.paired_diff).
PASS = CI upper < 0 AND no bucket with CI lower > 0 AND lever 8k AR >= 24.0 AND expert bytes <= control;
VOID if the control's overall kl32 is not within 0.01 of lever 1's measured 0.4730.
Writes docs/levers/LEVER2_RESULT.md and $W/lever2/results.json. Run with cwd ~/v41-s5."""
import json, sys
from pathlib import Path
V = Path.home() / "v41-s5"
sys.path.insert(0, str(V))
import numpy as np  # noqa: E402
from ops.lib import env, metrics, stats  # noqa: E402
from ops.s5 import s10_l1 as S  # noqa: E402

W = env.WORK
AB = W / "lever2" / "ab"
MAIN = Path.home() / "deepseek-v4.1-flash-reap-thor"
BENCH = MAIN / "ops" / "logs" / "fa" / "bench"
ARMS = ("U312g", "U2a")


def main():
    ref = json.load(open(W / "lever1" / "results.json"))["table"][0]["lever"]   # lever 1 measured U312+GPTQ, 0.4730
    prov = {}
    data = {a: [] for a in ARMS}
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
            raise SystemExit(f"{k}: scored with overlay {v['overlay']}, expected overlay_nvfp4_gptq")
        want = "KU312_2a" if k.endswith("U2a") else "KU312"
        if Path(v["ckpt"]).name != want:
            raise SystemExit(f"{k}: scored on ckpt {v['ckpt']}, expected {want}")
    cat = {a: {k: np.concatenate([q[k] for q in v]) for k in v[0]} for a, v in data.items()}
    c, g = cat["U312g"], cat["U2a"]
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
    for a, tag in (("control", "KU312L2c_c8k_ar"), ("lever", "KU312L2a_c8k_ar")):
        f = BENCH / f"{tag}.json"
        sp[a] = json.load(open(f))["decode_tok_s"] if f.exists() else None
    void = abs(ov["control"] - ref) > 0.01
    q_ok = ov["d"]["hi"] < 0
    s_ok = sp["lever"] is not None and sp["lever"] >= 24.0
    bad_b = [t["bucket"] for t in table[1:] if t["d"]["lo"] > 0]
    b_ok = not bad_b
    eb = {a: json.load(open(W / p / "thor.json"))["expert_bytes"] for a, p in (("control", "thor/KU312"), ("lever", "lever2/KU312_2a"))}
    y_ok = eb["lever"] <= eb["control"]
    verdict = "VOID" if void else ("PASS" if (q_ok and b_ok and s_ok and y_ok) else "FAIL")
    res = {"ts": env.now(), "verdict": verdict, "quality_pass": q_ok, "speed_pass": s_ok, "bucket_pass": b_ok, "buckets_worse": bad_b, "bytes_pass": y_ok, "expert_bytes": eb, "void": void,
           "lever1_u312g_kl32": ref, "speed_8k_ar": sp, "table": table, "provenance": prov}
    env.atomic_json(W / "lever2" / "results.json", res)
    f4 = lambda x: "n/a" if x is None else f"{x:.4f}"
    L = ["# Lever 2 result, arm 2a: re-allocated sensitive-expert upgrades (byte-neutral)", "",
         f"Gate registered 2026-12-03 16:55 (docs/levers/LEVER2_PLAN.md), before data. Written {res['ts']} by "
         "ops/levers/l2_report.py. All numbers measured.", "",
         f"**Verdict: {verdict}.** Quality d = {ov['d']['mean']:+.4f} [{ov['d']['lo']:+.4f}, {ov['d']['hi']:+.4f}] "
         f"(pass iff upper < 0: {'yes' if q_ok else 'no'}); 8k AR lever {sp['lever']} tok/s vs control {sp['control']} "
         f"(floor 24.0: {'yes' if s_ok else 'no'}); buckets significantly worse: {bad_b or 'none'}; expert bytes {eb['lever']:,} vs {eb['control']:,}; "
         f"control kl32 {ov['control']:.4f} vs lever-1 U312+GPTQ {ref:.4f} "
         f"({'VOID: harness drift' if void else 'within 0.01'}).", "",
         f"Engine sha256 {next(iter(shas))[:16]}.", "",
         "| bucket | rows | tokens | control kl32 / top-1 | 2a kl32 / top-1 | d (2a - control) [95% CI] |", "|---|---|---|---|---|---|"]
    for t in table:
        L.append(f"| {t['bucket']} | {t['rows']} | {t['tokens']:,} | {f4(t['control'])} / {f4(t['top1_control'])} | "
                 f"{f4(t['lever'])} / {f4(t['top1_lever'])} | {t['d']['mean']:+.4f} [{t['d']['lo']:+.4f}, {t['d']['hi']:+.4f}] |")
    L += ["", "Per-bucket: gate criterion 2 fails the lever if any bucket's CI lower bound is > 0 (buckets have 5-9 rows).", ""]
    summ = W / "lever2" / "no_summary.json"
    if summ.exists():
        s = json.load(open(summ))
        L += [f"Overlay build: {s['methods']}; calibration proxy ratio GPTQ/RTN median {s['proxy_ratio_median']:.3f} "
              f"(min {s['proxy_ratio_min']:.3f}, max {s['proxy_ratio_max']:.3f}); {s['config']['tokens']} calibration "
              f"tokens, rows {s['config']['rows']}.", ""]
    (MAIN / "docs" / "levers" / "LEVER2_RESULT.md").write_text("\n".join(L))
    print("\n".join(L[:8]))


if __name__ == "__main__":
    main()
