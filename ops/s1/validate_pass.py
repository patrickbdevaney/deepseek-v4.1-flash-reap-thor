#!/usr/bin/env python3
"""S1 data, step 4: validate one S1 teacher pass (s03 with V41_S1=<tag>) before the next one starts. CPU only.

Checks (all written to $V41_WORK/s1/s03_<tag>/validation.json; exit 1 if a hard check fails):
  logits    top-32 log-probs finite, <= 0, sorted; logsumexp(top-32) <= 0; lse finite; entropy >= 0;
            teacher NLL finite except each row's last position; per-bucket mean NLL and teacher top-1 hit rate
            (next token == teacher argmax), split by the S1 decision flags (assistant, DSML structure, tool name,
            parameter key/value, assistant EOS, knowledge answer span)
  stops     special_logprob.npy present; log P(EOS) at positions that precede an assistant EOS, log P(｜DSML｜) where
            the next token is ｜DSML｜; how often the true next token is outside top-32 at decision positions
  dsml      ｜DSML｜ tokens present in the corpus and inside flagged blocks
  routing   per layer: routing ids in range, weights finite and > 0, experts hit, per-expert token counts
            (min / p10 / median), experts with >= 5,120 routed tokens, top experts on DSML-block tokens vs the rest
  bank      every layer bank has x2g_in / x2g_mid [B, E, *] (zero rows if the pass is all held out)
  coverage  with --bank: the existing s03 bank's per-expert routed tokens + this pass, the >= 5,120 count per layer

    .venv/bin/python -I ops/s1/validate_pass.py dsml50k [--bank ~/models/v41-work/s03/bank]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
N_LAYERS, E, K = 40, 384, 6
FLAGS = {"assistant": 1, "dsml_block": 2, "tool_name": 4, "param_key": 8, "param_value": 16, "dsml_struct": 32,
         "assistant_eos": 64, "answer_span": 128}
N_EFF_MIN = 5120


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--bank", default=str(WORK / "s03" / "bank"))
    a = ap.parse_args()
    C = WORK / "s1" / f"corpus_{a.tag}"
    D = WORK / "s1" / f"s03_{a.tag}"
    man = json.load(open(C / "manifest.json"))
    rows = [json.loads(l) for l in open(C / "rows.jsonl")]
    tok = np.load(C / "tokens.npy")
    fl = np.load(C / "flags.npy")
    T = tok.size
    tdir = D / "teacher"
    lp = np.load(tdir / "top32_logprob.npy", mmap_mode="r")
    ti = np.load(tdir / "top32_ids.npy", mmap_mode="r")
    lse = np.load(tdir / "lse.npy", mmap_mode="r")
    nll = np.load(tdir / "nll_next.npy", mmap_mode="r")
    sp = np.load(tdir / "special_logprob.npy", mmap_mode="r")
    ent = np.load(tdir / "entropy.npy", mmap_mode="r")
    sp_ids = json.load(open(tdir / "special_ids.json"))
    out, fail = {"tag": a.tag, "tokens": int(T), "rows": len(rows)}, []

    # ---------------- logits
    last = np.zeros(T, bool)
    for r in rows:
        last[r["offset"] + r["length"] - 1] = True
    lpa = np.asarray(lp)
    chk = {
        "top32_finite": bool(np.isfinite(lpa).all()),
        "top32_le0": bool((lpa <= 1e-4).all()),
        "top32_sorted": bool((np.diff(lpa, axis=1) <= 1e-5).all()),
        "top32_mass_le1": bool((np.log(np.exp(lpa.astype(np.float64)).sum(1)) <= 1e-4).all()),
        "lse_finite": bool(np.isfinite(lse).all()),
        "entropy_ge0": bool((np.asarray(ent) >= -1e-3).all() and np.isfinite(ent).all()),
        "nll_finite_except_row_end": bool(np.isfinite(np.asarray(nll)[~last]).all() and np.isnan(np.asarray(nll)[last]).all()),
    }
    out["logit_checks"] = chk
    fail += [k for k, v in chk.items() if not v]
    nxt = np.empty(T, np.int64); nxt[:-1] = tok[1:]; nxt[-1] = -1
    nfl = np.zeros(T, np.uint8); nfl[:-1] = fl[1:]          # flags of the token being predicted at position t
    ok = ~last
    # 1214 SHIP mixed corpus (old s02 rows carry image spans and pad): score only positions whose next token is a valid
    # text token. S1/L1b corpora are all text and all valid, so this changes nothing for them.
    ty, va = np.load(C / "types.npy"), np.load(C / "valid.npy")
    txt = (ty == -1) & (va == 1)
    nxt_txt = np.zeros(T, bool); nxt_txt[:-1] = txt[1:]
    ok &= nxt_txt & (va == 1)
    hit1 = np.asarray(ti)[:, 0] == nxt
    in32 = (np.asarray(ti) == nxt[:, None]).any(1)
    nl = np.asarray(nll)
    out["mass_top32_mean"] = float(np.exp(lpa.astype(np.float64)).sum(1).mean())
    per = {}
    for name, bit in [("all", 0)] + list(FLAGS.items()):
        m = ok if bit == 0 else ok & ((nfl & bit) > 0)
        if m.sum() == 0:
            continue
        per[name] = {"n": int(m.sum()), "nll": float(nl[m].mean()), "top1": float(hit1[m].mean()),
                     "in_top32": float(in32[m].mean()), "entropy": float(np.asarray(ent)[m].mean())}
    out["by_flag"] = per
    bucket_of = np.empty(T, object)
    for r in rows:
        bucket_of[r["offset"]:r["offset"] + r["length"]] = r["bucket"]
    out["by_bucket"] = {b: {"n": int((ok & (bucket_of == b)).sum()), "nll": float(nl[ok & (bucket_of == b)].mean()),
                            "top1": float(hit1[ok & (bucket_of == b)].mean())} for b in sorted(set(bucket_of))}

    # ---------------- stop / DSML tokens
    names = list(sp_ids)
    spa = np.asarray(sp)
    ie, idsml = names.index("<｜end▁of▁sentence｜>"), names.index("｜DSML｜")
    m_eos = ok & ((nfl & FLAGS["assistant_eos"]) > 0)
    m_dsml = ok & (nxt == sp_ids["｜DSML｜"]) & ((nfl & FLAGS["dsml_block"]) > 0)
    out["stops"] = {
        "special_tokens": sp_ids,
        "eos_positions": int(m_eos.sum()),
        "eos_mean_p": float(np.exp(spa[m_eos, ie]).mean()) if m_eos.any() else None,
        "eos_median_logp": float(np.median(spa[m_eos, ie])) if m_eos.any() else None,
        "eos_in_top32": float(in32[m_eos].mean()) if m_eos.any() else None,
        "dsml_positions": int(m_dsml.sum()),
        "dsml_mean_p": float(np.exp(spa[m_dsml, idsml]).mean()) if m_dsml.any() else None,
        "special_logprob_finite": bool(np.isfinite(spa).all()),
        "special_matches_nll": float(np.abs(-spa[m_eos, ie] - nl[m_eos]).max()) if m_eos.any() else None,
    }
    if not out["stops"]["special_logprob_finite"]:
        fail.append("special_logprob_finite")
    if out["stops"]["special_matches_nll"] is not None and out["stops"]["special_matches_nll"] > 1e-2:
        fail.append("special_logprob != nll at EOS positions")
    n_dsml = int((tok == sp_ids["｜DSML｜"]).sum())
    out["dsml"] = {"dsml_tokens": n_dsml, "dsml_tokens_in_blocks": int(((tok == sp_ids["｜DSML｜"]) & ((fl & 2) > 0)).sum()),
                   "block_tokens": int(((fl & 2) > 0).sum()), "decision_tokens": int(((fl & (4 | 8 | 16 | 64)) > 0).sum()),
                   "share_block": float(((fl & 2) > 0).mean())}
    # Coverage-panel chunks (cov_*, queue item a) are held-out general text with no tool calls by construction
    # (amendment 2026-12-05, supervisor tick 136): the DSML-presence check applies to S1/L1b corpora only.
    # Amendment 2026-12-07 (supervisor tick 172, after the l3op teacher pass, before any lever 3 training): the
    # lever 3 stream (tag l3op) is the registered tick-168 mix (128 on-policy OpenCodeInstruct generations + 13
    # off-policy $W/corpus rows); none of its source rows carry DSML (checked row by row: 0 DSML tokens, 0 block
    # flags), so the presence check (a guard against the A192 tool-call stripping in S1/L1b corpora) does not apply.
    if n_dsml == 0 and not a.tag.startswith("cov_") and a.tag != "l3op":
        fail.append("no DSML tokens")

    # ---------------- routing
    rdir = D / "routing"
    blk = (fl & 2) > 0
    lay = {}
    for L in range(N_LAYERS):
        idx = np.load(rdir / f"L{L}_idx.npy", mmap_mode="r")
        w = np.load(rdir / f"L{L}_w.npy", mmap_mode="r")
        ia, wa = np.asarray(idx).astype(np.int64), np.asarray(w).astype(np.float32)
        # Weights are stored fp16: when one expert takes ~all the mass (1.5 = route scale) the others can be
        # < 6e-8 and underflow to exactly 0 (dsml50k L38: 3 of 315k). Require finite, >= 0, every row's top
        # weight > 0; count exact zeros instead of failing on them.
        n_zero = int((wa == 0).sum())
        # Amendment 2026-12-05 (tick 136; cov_a L38 had 152 zeros > cap 52): zeros above the count cap are still
        # accepted when they are provably underflow: every zero-bearing row sums to the route scale (|sum-1.5|<=2e-3)
        # and its top weight holds >= 0.95 of it. Corruption (dropped/garbled weights) breaks the row sum.
        # Amendment 2 2026-12-05 (tick 141; cov_c L38 row 10238 = [1.07, 0.43, ~1e-6.., 0]): two experts can share the
        # mass, so the concentration test is on the top-2 weights (>= 0.95 of 1.5); the row-sum test is unchanged.
        zr = (wa == 0).any(1)
        underflow_only = bool(zr.any() and (np.abs(wa[zr].sum(1) - 1.5) <= 2e-3).all()
                              and (np.sort(wa[zr], 1)[:, -2:].sum(1) >= 0.95 * 1.5).all())
        good = bool(ia.max() < E and np.isfinite(wa).all() and (wa >= 0).all() and (wa.max(1) > 0).all()
                    and (n_zero <= max(16, wa.size // 10000) or underflow_only))
        if not good:
            fail.append(f"routing L{L}")
        cnt = np.bincount(ia.reshape(-1), minlength=E)
        cb = np.bincount(ia[blk].reshape(-1), minlength=E)
        dsml_lift = (cb / max(cb.sum(), 1)) / np.maximum(cnt / cnt.sum(), 1e-12)
        top = np.argsort(-dsml_lift * (cb >= 20))[:8]
        lay[L] = {"ok": good, "w_underflow_zero": n_zero, "experts_hit": int((cnt > 0).sum()), "min": int(cnt.min()),
                  "p10": float(np.percentile(cnt, 10)), "median": float(np.median(cnt)), "max": int(cnt.max()),
                  "n_ge_5120": int((cnt >= N_EFF_MIN).sum()),
                  "dsml_top_experts": [[int(e), round(float(dsml_lift[e]), 2), int(cb[e])] for e in top]}
    out["routing"] = lay
    out["routing_summary"] = {"experts_hit_min": min(v["experts_hit"] for v in lay.values()),
                              "median_count_median": float(np.median([v["median"] for v in lay.values()]))}

    # ---------------- bank
    bk = {}
    for L in range(N_LAYERS):
        p = D / "bank" / f"L{L}.npz"
        if not p.exists():
            fail.append(f"bank L{L} missing"); continue
        with np.load(p) as z:
            bk[L] = {"x2g_in": list(z["x2g_in"].shape) if "x2g_in" in z else None,
                     "x2g_mid": list(z["x2g_mid"].shape) if "x2g_mid" in z else None,
                     "buckets": [str(x) for x in z["buckets"]], "n_tok_sum": float(z["n_tok"].sum())}
        if bk[L]["x2g_in"] is None:
            fail.append(f"bank L{L} lacks x2g_in")
    out["bank"] = {"layers": len(bk), "example": bk.get(20)}

    # ---------------- coverage: existing bank + this pass
    bp = Path(a.bank)
    if bp.exists():
        cov = {}
        for L in range(N_LAYERS):
            p = bp / f"L{L}.npz"
            if not p.exists():
                continue
            with np.load(p) as z:
                old = z["n_tok"]                                   # valid routed tokens per expert (held-out excluded)
                g, g2 = z["gat"].sum(0), z["gsq"].sum(0)
            idx = np.asarray(np.load(D / "routing" / f"L{L}_idx.npy", mmap_mode="r")).astype(np.int64)
            held = np.zeros(T, bool)
            for r in rows:
                if r["heldout"]:
                    held[r["offset"]:r["offset"] + r["length"]] = True
            new = np.bincount(idx[~held].reshape(-1), minlength=E)
            kish = g ** 2 / np.maximum(g2, 1e-30)                  # gate-weighted effective n of the old bank
            cov[L] = {"old_ge": int((old >= N_EFF_MIN).sum()), "old_kish_ge": int((kish >= N_EFF_MIN).sum()),
                      "with_pass_ge": int((old + new >= N_EFF_MIN).sum()),
                      "old_p10": float(np.percentile(old, 10)), "old_min": float(old.min())}
        out["coverage_vs_bank"] = cov
        tot = sum(v["with_pass_ge"] for v in cov.values())
        out["coverage_summary"] = {"experts": E * len(cov), "with_pass_ge_5120": tot,
                                   "old_ge_5120": sum(v["old_ge"] for v in cov.values()),
                                   "old_kish_ge_5120": sum(v["old_kish_ge"] for v in cov.values())}
    # ---------------- gates (pre-registered in docs/S1_DATA.md before the first pass ran)
    g = {}
    if "dsml_struct" in per:
        g["dsml_struct_top1>=0.90"] = per["dsml_struct"]["top1"] >= 0.90
    if "tool_name" in per:
        g["tool_name_in_top32>=0.80"] = per["tool_name"]["in_top32"] >= 0.80
    if out["stops"]["eos_mean_p"] is not None:
        g["assistant_eos_mean_p>=0.50"] = out["stops"]["eos_mean_p"] >= 0.50
    g["all_nll_in_[0.2,4.0]"] = 0.2 <= per["all"]["nll"] <= 4.0
    g["experts_hit_min>=256"] = out["routing_summary"]["experts_hit_min"] >= 256
    out["gates"] = g
    fail += [k for k, v in g.items() if not v]
    out["hard_failures"] = fail
    (D / "validation.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("logit_checks", "by_flag", "by_bucket", "stops", "dsml", "routing_summary",
                                          "gates", "hard_failures") if k in out}, indent=1, ensure_ascii=False))
    if "coverage_summary" in out:
        print("coverage", out["coverage_summary"])
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
