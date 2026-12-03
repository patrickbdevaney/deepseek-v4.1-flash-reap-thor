#!/usr/bin/env python3
"""Lever 1 A/B report (docs/levers/LEVER1_GPTQ_OVERLAY.md gate, registered 2026-12-02 19:09 before data).
U312c = U312 + RTN overlay (control, re-run), U312g = U312 + GPTQ overlay, both on the same engine binary, every S10 L1
held-out text row. d = kl32(U312g) - kl32(U312c), 95% row-cluster bootstrap CI (stats.paired_diff).
PASS = CI upper < 0 AND lever 8k AR >= 24.0 tok/s; VOID if the control's overall kl32 is not within 0.01 of S10 L1's U312.
Writes docs/levers/LEVER1_RESULT.md and $W/lever1/results.json. Run with cwd ~/v41-s5 (as s10_l1.sh's report)."""
import json, sys
from pathlib import Path
V = Path.home() / "v41-s5"
sys.path.insert(0, str(V))
import numpy as np  # noqa: E402
from ops.lib import env, metrics, stats  # noqa: E402
from ops.s5 import s10_l1 as S  # noqa: E402

W = env.WORK
AB = W / "lever1" / "ab"
MAIN = Path.home() / "deepseek-v4.1-flash-reap-thor"
BENCH = MAIN / "ops" / "logs" / "fa" / "bench"
ARMS = ("U312c", "U312g")
S10_U312 = 0.490          # docs/S10_L1.md overall U312 kl32 (the VOID check); exact value read from results_s10_l1.json


def main():
    s10 = json.load(open(W / "s5" / "h2h" / "results_s10_l1.json"))
    ref = next(t for t in s10["table"] if t["bucket"] == "overall")["arms"]["U312"]["kl32"]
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
        want = "overlay_nvfp4_gptq" if k.endswith("U312g") else "overlay_nvfp4"
        if v["overlay"] is None or Path(v["overlay"]).name != want:
            raise SystemExit(f"{k}: scored with overlay {v['overlay']}, expected {want}")
    cat = {a: {k: np.concatenate([q[k] for q in v]) for k in v[0]} for a, v in data.items()}
    c, g = cat["U312c"], cat["U312g"]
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
    for a, tag in (("control", "KU312L1c_c8k_ar"), ("lever", "KU312L1g_c8k_ar")):
        f = BENCH / f"{tag}.json"
        sp[a] = json.load(open(f))["decode_tok_s"] if f.exists() else None
    void = abs(ov["control"] - ref) > 0.01
    q_ok = ov["d"]["hi"] < 0
    s_ok = sp["lever"] is not None and sp["lever"] >= 24.0
    verdict = "VOID" if void else ("PASS" if (q_ok and s_ok) else "FAIL")
    res = {"ts": env.now(), "verdict": verdict, "quality_pass": q_ok, "speed_pass": s_ok, "void": void,
           "s10_l1_u312_kl32": ref, "speed_8k_ar": sp, "table": table, "provenance": prov}
    env.atomic_json(W / "lever1" / "results.json", res)
    f4 = lambda x: "n/a" if x is None else f"{x:.4f}"
    L = ["# Lever 1 result: GPTQ-rounded NVFP4 overlay (U312)", "",
         f"Gate registered 2026-12-02 19:09 (docs/levers/LEVER1_GPTQ_OVERLAY.md), before data. Written {res['ts']} by "
         "ops/levers/l1_report.py. All numbers measured.", "",
         f"**Verdict: {verdict}.** Quality d = {ov['d']['mean']:+.4f} [{ov['d']['lo']:+.4f}, {ov['d']['hi']:+.4f}] "
         f"(pass iff upper < 0: {'yes' if q_ok else 'no'}); 8k AR lever {sp['lever']} tok/s vs control {sp['control']} "
         f"(floor 24.0: {'yes' if s_ok else 'no'}); control kl32 {ov['control']:.4f} vs S10 L1 U312 {ref:.4f} "
         f"({'VOID: harness drift' if void else 'within 0.01'}).", "",
         f"Engine sha256 {next(iter(shas))[:16]}.", "",
         "| bucket | rows | tokens | control kl32 / top-1 | GPTQ kl32 / top-1 | d (GPTQ - control) [95% CI] |", "|---|---|---|---|---|---|"]
    for t in table:
        L.append(f"| {t['bucket']} | {t['rows']} | {t['tokens']:,} | {f4(t['control'])} / {f4(t['top1_control'])} | "
                 f"{f4(t['lever'])} / {f4(t['top1_lever'])} | {t['d']['mean']:+.4f} [{t['d']['lo']:+.4f}, {t['d']['hi']:+.4f}] |")
    L += ["", "Per-bucket rows are informational only (buckets have 5-9 rows; wide CIs).", ""]
    summ = W / "lever1" / "summary.json"
    if summ.exists():
        s = json.load(open(summ))
        L += [f"Overlay build: {s['methods']}; calibration proxy ratio GPTQ/RTN median {s['proxy_ratio_median']:.3f} "
              f"(min {s['proxy_ratio_min']:.3f}, max {s['proxy_ratio_max']:.3f}); {s['config']['tokens']} calibration "
              f"tokens, rows {s['config']['rows']}.", ""]
    (MAIN / "docs" / "levers" / "LEVER1_RESULT.md").write_text("\n".join(L))
    print("\n".join(L[:8]))


if __name__ == "__main__":
    main()
