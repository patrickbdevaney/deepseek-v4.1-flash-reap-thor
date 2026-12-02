#!/usr/bin/env python3
"""Iso-byte sweep: how robust is the proxy's optimum kept-count to its two uncalibrated knobs?

For gamma (quant/prune exchange rate, fit on ONE measured pair) x eps_power (kl ~ eps^p) it re-solves the
uniform-count, per-layer-level GGUF-ladder allocation at every count and reports the best count and the
spread. The answer decides how many arms the GPU sweep must carry (ISOBYTE_SWEEP.md section 3).

    python3 ops/isobyte/sensitivity.py  -> ops/isobyte/out/sensitivity.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.isobyte import budget as BU, solver as S  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", default="gguf")
    ap.add_argument("--counts", type=int, nargs="+", default=[192, 224, 256, 288, 320])
    ap.add_argument("--gamma-mult", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--eps-power", type=float, nargs="+", default=[0.5, 1.0])
    a = ap.parse_args(argv)
    base = S.main.__globals__  # noqa: F841  (module namespace; keeps flake quiet)
    ns = argparse.Namespace(stat="sum", norm="layer", qerr=str(S.OUT / "qerr.json"), runtime=a.runtime,
                            weights=None, rho=1.0, gamma=None, eps_power=1.0, anchor="a192", guards=True,
                            pin_super=True)
    val = json.loads((S.OUT / "validate.json").read_text())
    g0 = val["quant"]["gamma_median"]
    rows = []
    for gm in a.gamma_mult:
        for ep in a.eps_power:
            ns.gamma, ns.eps_power = g0 * gm, ep
            M, _ = S.build_model(ns)
            per = {}
            for n in a.counts:
                r = S.solve(M, BU.iso_budget_a192(), granularity="layer", runtime=a.runtime, uniform_count=n)
                per[n] = r["eval"]["pred_kl_weighted"] if r["feasible"] else None
            ok = {n: v for n, v in per.items() if v is not None}
            best = min(ok, key=ok.get)
            rows.append({"gamma": ns.gamma, "gamma_mult": gm, "eps_power": ep, "pred_by_count": per, "best_count": best})
            print(f"gamma x{gm:<4} eps^{ep:<4} best {best}  " + "  ".join(f"{n}:{v:.3f}" for n, v in ok.items()), flush=True)
    (S.OUT / "sensitivity.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    sys.exit(main())
