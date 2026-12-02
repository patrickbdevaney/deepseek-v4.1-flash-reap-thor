"""torch port of d2_ref.quantize_iq2 (same algorithm: parity flip, sigma sweep, one LS refine, 4-bit sub-scales on
an fp16 d, re-assignment), plus a torch dequant of D2 codes. The search matmuls are fp64 on cpu and fp32 on cuda by
default: the search is float-precision independent except at near-ties, so the codes are NOT claimed identical to the
numpy reference (selftest reports the fraction that differ and the eps of both). Writer and S2-lite must use the SAME
backend, so a fake-quant arm and its build are the same bytes."""
from __future__ import annotations

import numpy as np

from . import quant as Q

R = Q.R


def quantize_iq2_t(x: np.ndarray, fmt: str, levels, nsig: int, imat: np.ndarray, device: str = "cpu", dtype=None, rows: int = 64) -> dict:
    """x [N, K] fp32 -> the code dict of d2_ref (numpy arrays)"""
    import torch
    dt = dtype or (torch.float64 if device == "cpu" else torch.float32)
    N, K = x.shape
    grids = R.load_grids()
    lv = torch.from_numpy(grids["iq2xxs_lv" if fmt == "iq2_xxs" else "iq2xs_lv"].astype(np.int64)).to(device)
    C = torch.tensor(levels, dtype=dt, device=device)[lv]                              # (n, 8)
    CC = C * C
    gs = 32 if fmt == "iq2_xxs" else 16
    epg = gs // 8
    nsb = K // Q.QK
    wmean = float((x.astype(np.float64) ** 2).mean()) * 1e-3                            # d2_ref._weights' floor: whole tensor
    ws = torch.from_numpy(np.asarray(imat, np.float64)).to(device, dt)
    facs = [float(f) for f in np.linspace(0.4, 1.25, nsig)]
    out = {"d": np.empty((N, nsb), np.float16), "grid": np.empty((N, K // 8), np.uint16), "s7": np.empty((N, K // 8), np.uint8),
           "ls": np.empty((N, K // gs), np.uint8)}
    for r0 in range(0, N, rows):
        X = torch.from_numpy(np.ascontiguousarray(x[r0:r0 + rows])).to(device, dt)
        n = X.shape[0]
        g8 = X.reshape(-1, 8)
        w = (ws[None, :].expand(n, K).reshape(-1, 8)) + wmean
        neg = g8 < 0
        a = g8.abs()
        odd = (neg.sum(1) & 1).bool()
        jmin = (w * g8 * g8).argmin(1)
        flip = torch.zeros_like(neg)
        flip[torch.arange(len(g8), device=device)[odd], jmin[odd]] = True
        t = torch.where(flip, -a, a)
        negf = neg ^ flip
        A = (w * t) @ C.T                                                               # (G, n)
        B = w @ CC.T
        G = len(g8)
        ng = G // epg
        amax = a.reshape(ng, gs).amax(1)
        best = torch.full((ng,), float("inf"), dtype=dt, device=device)
        sig_best = torch.zeros(ng, dtype=dt, device=device)

        def err_at(sig):                                                                # per group min error (minus the sum w t^2 constant)
            sg = sig[:, None]
            e = sg * (sg * B - 2.0 * A)
            v, ix = e.min(1)
            return ix, v
        for f in facs:
            sig = torch.clamp_min(amax * f / levels[2], 1e-30)
            _, v = err_at(sig.repeat_interleave(epg))
            e = v.reshape(ng, epg).sum(1)
            m = e < best
            best = torch.where(m, e, best)
            sig_best = torch.where(m, sig, sig_best)
        ix, _ = err_at(sig_best.repeat_interleave(epg))
        q = C[ix]
        num = (w * t * q).reshape(ng, -1).sum(1)
        den = (w * q * q).reshape(ng, -1).sum(1)
        sig_ls = torch.where(den > 0, num / den.clamp_min(1e-300), sig_best).clamp_min(0.0)
        sub = sig_ls.reshape(n, nsb, -1)
        d = (sub.amax(2) / (15.5 / 4.0)).to(torch.float32).to(torch.float16)
        dd = d.to(dt)
        dsafe = torch.where(dd > 0, dd, torch.ones_like(dd))
        ls = torch.round(sub * 4.0 / dsafe[..., None] - 0.5).clamp(0, 15)
        sigq = (dd[..., None] * (0.5 + ls) * 0.25).reshape(-1)
        ix, _ = err_at(sigq.repeat_interleave(epg))
        s7 = (negf[:, :7].to(torch.int32) * (1 << torch.arange(7, device=device))).sum(1)
        sl = slice(r0, r0 + n)
        out["d"][sl] = d.cpu().numpy()
        out["grid"][sl] = ix.reshape(n, -1).to(torch.int32).cpu().numpy().astype(np.uint16)
        out["s7"][sl] = s7.reshape(n, -1).cpu().numpy().astype(np.uint8)
        out["ls"][sl] = ls.reshape(n, -1).to(torch.int32).cpu().numpy().astype(np.uint8)
    out["fmt"] = fmt
    return out


_G = {}


def dequant_codes_t(c: dict, levels, device: str = "cuda"):
    """codes -> float32 [N, K] on device; exact: 11-bit d x 6-bit scale x <= 6-bit magnitude fits fp32 exactly"""
    import torch
    fmt = c["fmt"]
    N, ne = c["grid"].shape
    K = ne * 8
    gr = R.load_grids()
    if (fmt, device) not in _G:
        if fmt == "iq1_m":
            _G[(fmt, device)] = torch.from_numpy(gr["iq1s_tern"].astype(np.float32)).to(device)
        else:
            lv = gr["iq2xxs_lv" if fmt == "iq2_xxs" else "iq2xs_lv"].astype(np.int64)
            _G[(fmt, device)] = torch.from_numpy(np.asarray(levels, np.float32)[lv]).to(device)
    T = _G[(fmt, device)]
    g = torch.from_numpy(c["grid"].astype(np.int64)).to(device)
    d = torch.from_numpy(c["d"].astype(np.float32)).to(device)
    ls = torch.from_numpy(c["ls"].astype(np.float32)).to(device)
    if fmt == "iq1_m":
        sig = d.repeat_interleave(16, 1) * (2.0 * ls + 1.0)
        dl = torch.from_numpy(np.where(c["dneg"].astype(bool), -0.125, 0.125).astype(np.float32)).to(device)
        return ((T[g] + dl[..., None]) * sig.repeat_interleave(2, 1)[..., None]).reshape(N, K)
    gs = 32 if fmt == "iq2_xxs" else 16
    sig = d.repeat_interleave(Q.QK // gs, 1) * (0.5 + ls) * 0.25
    s7 = torch.from_numpy(c["s7"].astype(np.int64)).to(device)
    bits = ((s7[..., None] >> torch.arange(7, device=device)) & 1)
    par = bits.sum(-1, keepdim=True) & 1
    sgn = 1.0 - 2.0 * torch.cat([bits, par], -1).to(torch.float32)
    return (T[g] * sgn * sig.repeat_interleave(gs // 8, 1)[..., None]).reshape(N, K)


def selftest(L=20, e=7, rows=256):
    """torch(cpu fp64 / fp32) vs the numpy reference on real rows; dequant exactness; IQ1_M via ggml C decode"""
    import time
    import torch
    lv = R.chosen_levels()
    imp = Q.importance(L)
    ok = True
    for proj in ("w1", "w2"):
        W = Q.master_f32(L, e, proj)[:rows]
        A = imp["mid" if proj == "w2" else "in"][e]
        wd = A.astype(np.float64)
        eps = lambda w: float(((W - w) ** 2 * wd).sum() / (W.astype(np.float64) ** 2 * wd).sum())
        for fmt in ("iq2_xxs", "iq2_xs"):
            ns = Q.NSIG[fmt]
            t0 = time.time(); ref = R.quantize_iq2(W, fmt, lv[fmt], R.load_grids(), nsig=ns, imat=A); t1 = time.time()
            e_ref = eps(R.dequant_codes(ref, lv[fmt], R.load_grids()))
            for name, dt in (("fp64", torch.float64), ("fp32", torch.float32)):
                t2 = time.time(); c = quantize_iq2_t(W, fmt, lv[fmt], ns, A, "cpu", dt); t3 = time.time()
                diff = float((c["grid"] != ref["grid"]).mean())
                e_t = eps(R.dequant_codes(c, lv[fmt], R.load_grids()))
                dq = dequant_codes_t(c, lv[fmt], "cpu").numpy()
                exact = np.array_equal(dq.astype(np.float64), R.dequant_codes(c, lv[fmt], R.load_grids()))
                good = abs(e_t - e_ref) <= 0.002 * e_ref and exact
                ok &= good
                print(f"{proj} {fmt} torch-{name}: grid codes differing {diff:.4%}, eps {e_t:.5f} vs numpy {e_ref:.5f}, dequant exact {exact}, "
                      f"{t3 - t2:.1f}s vs numpy {t1 - t0:.1f}s {'ok' if good else 'FAIL'}", flush=True)
        blocks = Q.gg().blocks("IQ1_M", W, A)
        c = R.from_ggml_blocks(blocks.reshape(-1), "iq1_m", *W.shape)
        dq = dequant_codes_t(c, None, "cpu").numpy()
        ex = np.array_equal(dq.astype(np.float64), R.dequant_codes(c, None, R.load_grids()))
        ok &= ex
        print(f"{proj} iq1_m ggml C: eps {eps(dq):.5f}, torch dequant exact {ex}")
    print("quant_torch selftest:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if selftest() else 1)
