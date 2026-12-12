"""GPTQ (and imatrix RTN) rounding into ggml IQ1_M blocks, batched over experts (torch, CPU or CUDA).

Wave B3 of docs/research/LEVER_PROGRAM.md (GPTQ-IQ1M). U312's routed experts are D2_IQ1_M = ggml IQ1_M bit for bit
(cuda/tools/d2/d2_ref.py), written by s5_build as ggml imatrix RTN. This module rounds the same format with error
feedback, so the bytes ship to the engine and to the GGUF unchanged in layout.

IQ1_M (ggml-common.h block_iq1_m, 56 B per 256 weights = 1.75 bpw):
  per 256-weight super-block   d, fp16 (packed into the top nibbles of the 4 scale words)
  per 16 weights               ls, 3 bits: sub-scale s = d * (2 * ls + 1)
  per 8 weights                an 11-bit index into iq1s_grid (2048 ternary 8-vectors) + a delta sign bit:
                               w = s * (grid + delta), delta = +1/8 (bit 0) or -1/8 (bit 1)
The codes dict used here is d2_ref's: {"fmt": "iq1_m", "d": f16 [N, K/256], "grid": u16 [N, K/8],
"dneg": u8 [N, K/8], "ls": u8 [N, K/16]}; d2_ref.to_ggml_blocks / d2_convert.ggml_to_d2 pack it.

Rounding of one 8-weight group (one row): candidates = the `k` nearest iq1s_grid entries (L2 on the ternary lattice,
precomputed for each of the 3^8 ternary patterns, ties by grid index) of the unconstrained ternary rounding of
y/s - delta, for both delta signs (2k candidates). `ops/levers/gptq_iq1m.py selftest` measures how often this misses
the exhaustive 4096-candidate optimum.

GPTQ mode (`gptq`): columns in natural order. Scales (d, ls) are chosen when a super-block is reached, from the
CURRENT error-updated weights with diag(H) as column importance (lib/gptq.py's convention for K-quants): `nsig` scale
candidates per 16-group, the best weighted error, a least-squares refit, then fp16 d and 3-bit ls exactly as
d2_ref.quantize_iq1m. Each 8-column group is then quantized jointly (vector GPTQ, GPTVQ-style): the candidate is scored
by the exact OBS loss of quantizing those 8 columns given the remaining ones, ||(y - q) U_gg^-1||^2 (U = upper
Cholesky factor of H^-1), and the error Err = (y - q) U_gg^-1 is pushed onto every later column (W -= Err U[g, later]).
RTN mode (`rtn`): the same scale fit and grid choice with a diagonal importance and no feedback.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

QK = 256
DELTA = 0.125
_D2 = Path(os.environ.get("V41_D2_TOOLS", Path(__file__).resolve().parents[2] / "cuda" / "tools" / "d2"))


def d2ref():
    if str(_D2) not in sys.path:
        sys.path.insert(0, str(_D2))
    import d2_ref
    return d2_ref


def ternary_patterns() -> np.ndarray:
    """(6561, 8) int8: every ternary 8-vector; row p has digit j = (p // 3**j) % 3 - 1"""
    p = np.arange(3 ** 8)[:, None]
    return ((p // (3 ** np.arange(8))[None]) % 3 - 1).astype(np.int8)


class Tables:
    """iq1s_grid (ternary form) + the per-pattern neighbour lists, on one device."""

    def __init__(self, device="cpu", kmax: int = 64):
        import torch
        g = d2ref().load_grids()
        tern = g["iq1s_tern"].astype(np.float32)                             # (2048, 8) in {-1, 0, 1}
        pats = ternary_patterns().astype(np.float32)
        d2 = ((pats[:, None, :] - tern[None]) ** 2).sum(-1)                   # (6561, 2048), integers
        order = np.argsort(d2 * 4096 + np.arange(2048)[None], axis=1, kind="stable")[:, :kmax]
        self.device, self.kmax = device, kmax
        self.tern = torch.from_numpy(tern).to(device)
        self.nb = torch.from_numpy(order.astype(np.int64)).to(device)          # (6561, kmax)
        self.pow3 = torch.tensor([3 ** j for j in range(8)], dtype=torch.int64, device=device)

    def values(self, idx, dneg):
        """unit codes (grid + delta) [..., 8] for grid idx [...] and dneg [...] (bool / 0-1)"""
        import torch
        dl = torch.where(dneg.bool(), -DELTA, DELTA).to(self.tern.dtype)
        return self.tern[idx] + dl[..., None]


def search(y, s, tab: Tables, k: int, *, wt=None, uinv=None, exhaustive: bool = False, chunk_elems: int = 1 << 26):
    """Best IQ1_M code per 8-group.
    y [B, R, G, 8] current weights; s [B, R, G] sub-scale (>= 0); scoring: wt [B, 1|R, G, 8] diagonal weights, or
    uinv [B, 8, 8] (full metric ||(y - q) uinv||^2, G must be 1). -> (idx long [B,R,G], dneg bool [B,R,G], err [B,R,G])"""
    import torch
    B, R, G, _ = y.shape
    ncand = 4096 if exhaustive else 2 * k
    per_row = G * ncand * 8 * (2 if uinv is not None else 1)
    rc = max(1, min(R, chunk_elems // max(B * per_row, 1)))
    idx_o = torch.empty(B, R, G, dtype=torch.int64, device=y.device)
    dn_o = torch.empty(B, R, G, dtype=torch.bool, device=y.device)
    err_o = torch.empty(B, R, G, dtype=y.dtype, device=y.device)
    for r0 in range(0, R, rc):
        r1 = min(R, r0 + rc)
        yy, ss = y[:, r0:r1], s[:, r0:r1]
        ssafe = torch.where(ss > 0, ss, torch.ones_like(ss))
        cands, dnegs = [], []
        for dneg, dl in ((False, DELTA), (True, -DELTA)):
            if exhaustive:
                c = torch.arange(2048, device=y.device).expand(*yy.shape[:3], 2048)
            else:
                t = torch.clamp(torch.round(yy / ssafe[..., None] - dl), -1, 1).to(torch.int64)
                p = ((t + 1) * tab.pow3).sum(-1)
                c = tab.nb[p, :k]                                               # [B, r, G, k]
            cands.append(c)
            dnegs.append(torch.full_like(c, int(dneg), dtype=torch.bool))
        c = torch.cat(cands, -1)
        dn = torch.cat(dnegs, -1)
        q = tab.values(c, dn) * ss[..., None, None]                             # [B, r, G, nc, 8]
        e = yy[..., None, :] - q
        if uinv is not None:
            el = torch.einsum("brgcj,bjl->brgcl", e, uinv)
            err = (el * el).sum(-1)
        else:
            w = wt if wt.shape[1] == 1 else wt[:, r0:r1]
            err = (w[..., None, :] * e * e).sum(-1)
        best = err.argmin(-1, keepdim=True)
        idx_o[:, r0:r1] = c.gather(-1, best)[..., 0]
        dn_o[:, r0:r1] = dn.gather(-1, best)[..., 0]
        err_o[:, r0:r1] = err.gather(-1, best)[..., 0]
    return idx_o, dn_o, err_o


def f16r(x):
    import torch
    return x.to(torch.float16).to(x.dtype)


def fit_scales(Wsb, imp, tab: Tables, *, nsig: int = 7, k: int = 8, exhaustive: bool = False):
    """One super-block: Wsb [B, R, 256], imp [B, 1|R, 256] column importance.
    -> (d [B, R] fp16-exact float, ls long [B, R, 16], sigq [B, R, 16] = d * (2 ls + 1))"""
    import torch
    B, R, _ = Wsb.shape
    Gw = Wsb.reshape(B, R, 32, 8)
    wt = imp.reshape(B, imp.shape[1], 32, 8)
    amax = Wsb.abs().reshape(B, R, 16, 16).amax(-1)
    best = torch.full((B, R, 16), float("inf"), dtype=Wsb.dtype, device=Wsb.device)
    sigb = torch.zeros_like(best)
    for f in np.linspace(0.4, 1.25, nsig):
        sig = torch.clamp(amax * float(f) / 1.125, min=1e-30)
        _, _, err = search(Gw, sig.repeat_interleave(2, -1), tab, k, wt=wt, exhaustive=exhaustive)
        e16 = err.reshape(B, R, 16, 2).sum(-1)
        better = e16 < best
        best = torch.where(better, e16, best)
        sigb = torch.where(better, sig, sigb)
    idx, dn, _ = search(Gw, sigb.repeat_interleave(2, -1), tab, k, wt=wt, exhaustive=exhaustive)
    c = tab.values(idx, dn)                                                    # unit codes [B, R, 32, 8]
    num = (wt * Gw * c).reshape(B, R, 16, 16).sum(-1)
    den = (wt * c * c).expand_as(c).reshape(B, R, 16, 16).sum(-1)
    sig_ls = torch.clamp(torch.where(den > 0, num / torch.clamp(den, min=1e-30), sigb), min=0.0)
    d = f16r(sig_ls.amax(-1) / 15.0)
    dsafe = torch.where(d > 0, d, torch.ones_like(d))
    ls = torch.clamp(torch.round((sig_ls / dsafe[..., None] - 1.0) / 2.0), 0, 7).to(torch.int64)
    return d, ls, d[..., None] * (2.0 * ls + 1.0)


def _alloc_codes(B, R, C, device):
    import torch
    return {"d": torch.zeros(B, R, C // QK, device=device), "ls": torch.zeros(B, R, C // 16, dtype=torch.int64, device=device),
            "grid": torch.zeros(B, R, C // 8, dtype=torch.int64, device=device),
            "dneg": torch.zeros(B, R, C // 8, dtype=torch.bool, device=device)}


def rtn(W, imp, tab: Tables, *, nsig: int = 7, k_fit: int = 8, k: int = 32, exhaustive: bool = False):
    """imatrix-weighted IQ1_M rounding, no feedback. W [B, R, C] float32, imp [B, 1|R, C] -> (codes, Wq [B, R, C])"""
    import torch
    B, R, C = W.shape
    out = _alloc_codes(B, R, C, W.device)
    Wq = torch.empty_like(W)
    for sb in range(C // QK):
        c0, c1 = sb * QK, (sb + 1) * QK
        d, ls, sigq = fit_scales(W[:, :, c0:c1], imp[:, :, c0:c1], tab, nsig=nsig, k=k_fit, exhaustive=exhaustive)
        wt = imp[:, :, c0:c1].reshape(B, imp.shape[1], 32, 8)
        idx, dn, _ = search(W[:, :, c0:c1].reshape(B, R, 32, 8), sigq.repeat_interleave(2, -1), tab, k, wt=wt,
                            exhaustive=exhaustive)
        out["d"][:, :, sb] = d
        out["ls"][:, :, c0 // 16:c1 // 16] = ls
        out["grid"][:, :, c0 // 8:c1 // 8] = idx
        out["dneg"][:, :, c0 // 8:c1 // 8] = dn
        Wq[:, :, c0:c1] = (tab.values(idx, dn) * sigq.repeat_interleave(2, -1)[..., None]).reshape(B, R, QK)
    return out, Wq


def hinv_upper(H, damp: float):
    """U upper with U^T U = (H + damp * mean diag)^-1, and the damped diagonal. lib/gptq.py's damping rule (dead columns
    get diag 1, damping escalates only if H itself does not factor), but U comes from H without forming H^-1:
    H = R R^T with R upper (Cholesky of the index-reversed H), so U = R^-1. gptq._hinv_upper factors a float32 H^-1,
    which loses positive definiteness when H is nearly rank-deficient (experts with fewer tokens than columns)."""
    import torch
    B, C, _ = H.shape
    H = H.clone()
    d = torch.diagonal(H, dim1=-2, dim2=-1)
    d[d <= 0] = 1.0
    mean = d.mean(-1, keepdim=True)
    H += torch.diag_embed((damp * mean).expand(B, C))
    for attempt in range(6):
        L, info = torch.linalg.cholesky_ex(torch.flip(H, (-2, -1)))
        if not bool(info.any()):
            break
        H += torch.diag_embed((damp * mean * 10 ** attempt).expand(B, C))
    else:
        raise RuntimeError("H not positive definite after damping")
    eye = torch.eye(C, dtype=H.dtype, device=H.device).expand(B, C, C)
    U = torch.linalg.solve_triangular(torch.flip(L, (-2, -1)), eye, upper=True)
    return U, torch.diagonal(H, dim1=-2, dim2=-1)


def gptq(W, H, tab: Tables, *, damp: float = 0.01, nsig: int = 7, k_fit: int = 8, k: int = 32, imp=None):
    """W [B, R, C] float32 (modified in place: ends as the dequantized result), H [B, C, C] float32 (sum x x^T).
    imp [B, 1, C] scale-fit importance (default: the damped diag(H)). -> (codes, W)"""
    import torch
    B, R, C = W.shape
    assert C % QK == 0
    U, diagH = hinv_upper(H.float(), damp)
    imp = diagH[:, None, :] if imp is None else imp
    out = _alloc_codes(B, R, C, W.device)
    eye = torch.eye(8, dtype=W.dtype, device=W.device).expand(B, 8, 8)
    for sb in range(C // QK):
        c0, c1 = sb * QK, (sb + 1) * QK
        d, ls, sigq = fit_scales(W[:, :, c0:c1], imp[:, :, c0:c1], tab, nsig=nsig, k=k_fit)
        out["d"][:, :, sb] = d
        out["ls"][:, :, c0 // 16:c1 // 16] = ls
        Err = torch.empty(B, R, QK, dtype=W.dtype, device=W.device)
        for g in range(QK // 8):
            a, b = c0 + 8 * g, c0 + 8 * g + 8
            Ugg = U[:, a:b, a:b]
            Uinv = torch.linalg.solve_triangular(Ugg, eye, upper=True)          # Ugg^-1 (upper)
            y = W[:, :, a:b]
            s = sigq[:, :, g // 2]
            idx, dn, _ = search(y[:, :, None, :], s[:, :, None], tab, k, uinv=Uinv)
            idx, dn = idx[:, :, 0], dn[:, :, 0]
            q = tab.values(idx, dn) * s[..., None]
            Eg = torch.bmm(y - q, Uinv)                                          # Err_g = (y - q) Ugg^-1
            Err[:, :, 8 * g:8 * g + 8] = Eg
            if b < c1:
                W[:, :, b:c1] -= torch.bmm(Eg, U[:, a:b, b:c1])
            W[:, :, a:b] = q
            out["grid"][:, :, a // 8] = idx
            out["dneg"][:, :, a // 8] = dn
        if c1 < C:
            W[:, :, c1:] -= torch.bmm(Err, U[:, c0:c1, c1:])
    return out, W


def dequant(codes: dict, tab: Tables):
    """codes (torch, [..., n] layout of _alloc_codes) -> float [..., C]"""
    s16 = codes["d"].repeat_interleave(16, -1) * (2.0 * codes["ls"] + 1.0)
    s8 = s16.repeat_interleave(2, -1)
    w = tab.values(codes["grid"], codes["dneg"]) * s8[..., None]
    return w.reshape(*w.shape[:-2], -1)


def to_d2ref(codes: dict, b: int) -> dict:
    """expert b of a torch codes batch -> d2_ref's numpy codes dict (packable by to_ggml_blocks)"""
    return {"fmt": "iq1_m", "d": codes["d"][b].cpu().numpy().astype(np.float16),
            "grid": codes["grid"][b].cpu().numpy().astype(np.uint16),
            "dneg": codes["dneg"][b].cpu().numpy().astype(np.uint8),
            "ls": codes["ls"][b].cpu().numpy().astype(np.uint8)}


def from_d2ref(c: dict, device="cpu") -> dict:
    """d2_ref numpy codes (one matrix) -> torch codes with a leading batch dim of 1"""
    import torch
    return {"d": torch.from_numpy(c["d"].astype(np.float32))[None].to(device),
            "grid": torch.from_numpy(c["grid"].astype(np.int64))[None].to(device),
            "dneg": torch.from_numpy(c["dneg"].astype(bool))[None].to(device),
            "ls": torch.from_numpy(c["ls"].astype(np.int64))[None].to(device)}


def pack_d2(codes: dict, b: int, rows: int, cols: int) -> np.ndarray:
    """expert b -> D2_IQ1_M bytes (the pooled build's `.d2` row for this expert), via ggml blocks with
    d2_convert's own round-trip assertion"""
    R_ = d2ref()
    import d2_convert as DC
    blocks = R_.to_ggml_blocks(to_d2ref(codes, b)).reshape(rows, -1)
    return DC.ggml_to_d2(blocks[None], "iq1_m", rows, cols, verify=True)[0]


def h_err(Wa, Wb, H):
    """sum over rows of (Wa - Wb) H (Wa - Wb)^T per batch entry: the output squared error on the inputs behind H"""
    import torch
    D = (Wa - Wb).float()
    return torch.einsum("brc,brc->b", torch.bmm(D, H), D)
