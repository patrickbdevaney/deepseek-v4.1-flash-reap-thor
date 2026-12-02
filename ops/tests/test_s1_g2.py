#!/usr/bin/env python3
"""S1 g^2-weighted imatrix (FFNStats g2=True) == brute force over the recorded routing, on the tiny reference MoE.
Also: g2=False keeps exactly the original statistic keys, and sum over buckets of x2g_mid == x2_mid. CPU only.

    .venv/bin/python ops/tests/test_s1_g2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import hooks as H  # noqa: E402
from ops.tests.test_s03_vectorized import tiny_moe  # noqa: E402
from ops.tests.test_s11 import ref, tiny_args  # noqa: E402


def main(seed=3, n=128, B=5):
    M, _ = ref()
    args = tiny_args(M)
    moe = tiny_moe(M, args, seed)
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(n, args.dim, generator=g).bfloat16()
    bucket = torch.randint(0, B, (n,), generator=g)
    valid = torch.rand(n, generator=g) > 0.3
    inter = moe.experts[0].w2.weight.shape[1] * (2 if moe.experts[0].w2.weight.dtype == torch.float4_e2m1fn_x2 else 1)
    out = {}
    for g2 in (False, True):
        so = {}
        H.instrument_moe(M, so, group_rows=7)
        st = H.FFNStats(B, moe.n_routed_experts, moe.dim, inter, "cpu", g2=g2)
        so[id(moe)] = st
        st.start_row(bucket, valid)
        with torch.inference_mode():
            y = torch.cat([moe(x[:50]), moe(x[50:])])
        out[g2] = (y, st)
    (y0, s0), (y1, s1) = out[False], out[True]
    assert torch.equal(y0, y1), "forward changed with g2"
    k0, k1 = set(s0.state()), set(s1.state())
    assert k1 - k0 == {"x2g_in", "x2g_mid"} and k0 <= k1, (k1 - k0)
    for k in k0:
        assert torch.equal(s0.state()[k], s1.state()[k]), k
    idx = torch.cat([i for i, _ in s1.route]).long()
    w = torch.cat([w for _, w in s1.route]).float()
    want = torch.zeros(B, moe.n_routed_experts, moe.dim, dtype=torch.float64)
    xf = x.float()
    for t in range(n):
        if not valid[t]:
            continue
        for j in range(idx.size(1)):
            want[bucket[t], idx[t, j]] += (w[t, j] ** 2 * xf[t] ** 2).double()
    got = s1.state()["x2g_in"]
    rel = float((got - want).abs().max() / want.abs().max())
    assert rel < 1e-5, rel
    mid_rel = float((s1.state()["x2g_mid"].sum(0) - s1.state()["x2_mid"]).abs().max() / s1.state()["x2_mid"].abs().max())
    assert mid_rel < 1e-9, mid_rel
    print(f"x2g_in max rel diff {rel:.2e}; sum_b x2g_mid vs x2_mid {mid_rel:.2e}; g2=False keys unchanged\nOK")


if __name__ == "__main__":
    main()
