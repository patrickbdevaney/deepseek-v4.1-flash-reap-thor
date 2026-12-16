#!/usr/bin/env python3
"""Lever 1 (docs/levers/LEVER1_GPTQ_OVERLAY.md): GPTQ-rounded NVFP4 dense overlay for U312.

Same format, bytes and scales as the RTN overlay ($W/thor/overlay_nvfp4, ops/s07_quant.py `overlay`): the E4M3
block scales and the FP32 global scale are COPIED from the RTN overlay file; only the E2M1 code of each element is
re-chosen by GPTQ error feedback against the linear's input Hessian H = sum x x^T.

Hessians come from the teacher replay stream (lib/replay arm "teacher": keep None, FP8 dense, all 384 MXFP4
experts from the source shards) on held-in rows of the s03 calibration corpus ($W/corpus, heldout == false), one
row per text bucket, asserted token-disjoint from every S10 L1 held-out row and every L1b panel row. The row
count is bounded by the NVMe floor (one 41 KB/token stream; L0 embeds inline, no _embed copy), see the plan doc.

  prep          CPU   pick rows, disjointness assert, write $LV/config.json and the replay run.json
  selftest      CPU   GPTQ with H = I reproduces the RTN codes bit-exactly; pack round trip; scale copy
  layer L       GPU   one forward of every row through layer L with input hooks (payloads kept in RAM) ->
                      GPTQ every overlay linear -> write $OUT/L<LL>.safetensors (atomic) -> apply the rows
                      (journal protocol) -> finish the layer. Crash before the overlay file: nothing applied,
                      the layer reruns. Crash after it: the advance resumes from the journal/ledger.
  finish        CPU   overlay.json + summary.json (per-linear proxy error GPTQ vs RTN, fallbacks)
Run the GPU commands through ops/zenith/gpuq.sh (GPUQ_MIN_GIB=108); ops/levers/l1_run.sh is the driver.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import env, ggml_quants as G, st_io  # noqa: E402

W = env.WORK
LV = Path(os.environ.get("V41_LEVER1_ROOT", W / "lever1"))
RUN = LV / "run"
# 1214 SHIP: V41_LEVER1_RTN / V41_LEVER1_OUT (the 1214 sweep keeps both overlays inside the build dir); defaults = 1017
RTN = Path(os.environ.get("V41_LEVER1_RTN", str(W / "thor" / "overlay_nvfp4")))
OUT = Path(os.environ.get("V41_LEVER1_OUT", str(W / "thor" / "overlay_nvfp4_gptq")))
N_LAYERS = 40
DAMP = 0.01            # registered (plan doc)
BLOCK = 128            # GPTQ lazy-batch block (columns)
TEXT_BUCKETS = tuple(os.environ.get("V41_LEVER1_BUCKETS", "general,agentic,code,multilingual,math,science").split(","))  # 6 x 8192 tok
L1_PANELS = ("old_confirm", "full_a", "full_b", "full_c", "full_d", "full_e", "dsml50k")
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
MID = np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.0], np.float32)


def log(m):
    env.log(m, "lever1")


# ----------------------------------------------------------------------------------------- prep
def _row_hashes(corpus_dir: Path, select) -> dict:
    rows = [json.loads(l) for l in open(corpus_dir / "rows.jsonl")]
    tok = np.load(corpus_dir / "tokens.npy", mmap_mode="r")
    out = {}
    for R in rows:
        if select(R):
            out[hashlib.sha256(np.ascontiguousarray(tok[R["offset"]:R["offset"] + R["length"]]).tobytes()).hexdigest()] = R["row"]
    return out


def heldout_hashes() -> dict:
    """Every row S10 L1 or L1b could score: L1 = heldout rows of the 7 panels (dsml50k: all rows, as s10_l1.rowset),
    L1b = every row of every corpus_l1b_* panel."""
    hs = {}
    for p in L1_PANELS:
        d = W / "corpus" if p == "old_confirm" else W / "s1" / f"corpus_{p}"
        if not (d / "rows.jsonl").exists():          # 1214: the 1017 panels are not under $V41_WORK
            log(f"heldout check: {d} absent, skipped")
            continue
        hs.update({k: f"{p}:{v}" for k, v in _row_hashes(d, lambda R, p=p: R.get("heldout") or p == "dsml50k").items()})
    if os.environ.get("V41_LEVER1_HELDOUT_GLOB") == "1":   # 1214: every held-out row of every $V41_WORK/s1 corpus
        for d in sorted((W / "s1").glob("corpus_*")):
            if (d / "rows.jsonl").exists():
                hs.update({k: f"{d.name}:{v}" for k, v in _row_hashes(d, lambda R: bool(R.get("heldout"))).items()})
    for d in sorted((W / "s1").glob("corpus_l1b_*")):
        hs.update({k: f"{d.name}:{v}" for k, v in _row_hashes(d, lambda R: True).items()})
    return hs


def cmd_prep(a):
    from ops.lib import replay, rowsets
    corpus = replay.s03mod().CORPUS                  # the corpus the replay reads (1017 default: $V41_WORK/corpus)
    rows, man = rowsets.load_rows(corpus)
    rng = np.random.default_rng(a.seed)
    pick = []
    for b in TEXT_BUCKETS:
        cand = [R for R in rows if R["bucket"] == b and not R.get("heldout") and not R.get("images")]
        if not cand:
            raise SystemExit(f"no held-in text row in bucket {b}")
        pick.append(cand[int(rng.integers(len(cand)))])
    tok = np.load(corpus / "tokens.npy", mmap_mode="r")
    mine = {hashlib.sha256(np.ascontiguousarray(tok[R["offset"]:R["offset"] + R["length"]]).tobytes()).hexdigest(): R["row"]
            for R in pick}
    ho = heldout_hashes()
    clash = {mine[k]: ho[k] for k in mine if k in ho}
    if clash:
        raise SystemExit(f"calibration rows overlap held-out rows: {clash}")
    T = sum(R["length"] for R in pick)
    need = replay.bytes_per_arm(T) + (1 << 30)       # one stream (no _embed copy: L0 embeds inline) + states
    free = shutil.disk_usage(W).free
    if free - need < 60 * 2**30:
        raise SystemExit(f"NVMe: {free / 2**30:.1f} GiB free, run needs {need / 2**30:.1f}: below the 60 GiB floor")
    LV.mkdir(parents=True, exist_ok=True)
    cfg = {"rows": sorted(R["row"] for R in pick), "buckets": {R["row"]: R["bucket"] for R in pick}, "tokens": T,
           "corpus": str(corpus), "source_revision": env.REVISION,
           "seed": a.seed, "damp": DAMP, "block": BLOCK, "heldout_rows_checked": len(ho),
           "spec_hash": man.get("spec_hash") or man["tokens_sha256"], "ts": env.now()}
    env.atomic_json(LV / "config.json", cfg)
    replay.prepare(RUN, cfg["rows"], [{"name": "teacher"}], cfg["spec_hash"])
    print(f"rows {cfg['rows']} ({T} tok), disjoint from {len(ho)} held-out rows; streams {need / 2**30:.1f} GiB, "
          f"free {free / 2**30:.1f} GiB")


# ----------------------------------------------------------------------------------------- GPTQ (torch)
def rtn_codes(w, s):
    """E2M1 code of w against per-element scale s (same rule as ggml_quants.nvfp4_quantize). -> (code u8, q f32)."""
    import torch
    mid = torch.as_tensor(MID, device=w.device)
    e2 = torch.as_tensor(E2M1, device=w.device)
    x = torch.where(s > 0, w / torch.where(s > 0, s, torch.ones_like(s)), torch.zeros_like(w))
    idx = torch.searchsorted(mid, x.abs().contiguous())
    neg = x < 0
    q = torch.where(neg, -e2[idx], e2[idx]) * s
    return (idx | (neg.to(idx.dtype) << 3)).to(torch.uint8), q


def gptq_nvfp4(Wt, H, S, damp=DAMP, block=BLOCK):
    """Wt [R, C] f32 cuda (not modified), H [C, C] f32 cuda, S [R, C/16] f32 cuda (block scale x global).
    -> codes u8 [R, C] cuda."""
    import torch
    R, C = Wt.shape
    Wk = Wt.clone()
    H = H.clone()
    d = torch.diagonal(H)
    dead = d <= 0
    H[dead, dead] = 1.0
    Wk[:, dead] = 0.0
    H += torch.eye(C, device=H.device, dtype=torch.float32) * (damp * torch.diagonal(H).mean())
    for attempt in range(6):
        Lc, info = torch.linalg.cholesky_ex(H)
        if int(info) == 0:
            break
        H += torch.eye(C, device=H.device, dtype=torch.float32) * (damp * torch.diagonal(H).mean() * 10 ** attempt)
    else:
        raise RuntimeError("H not positive definite after damping")
    U = torch.linalg.cholesky(torch.cholesky_inverse(Lc), upper=True)
    Sx = S.repeat_interleave(16, dim=1)
    Q = torch.empty(R, C, dtype=torch.uint8, device=Wt.device)
    for i1 in range(0, C, block):
        i2 = min(C, i1 + block)
        W1 = Wk[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]
            c, q = rtn_codes(w, Sx[:, i1 + i])
            Q[:, i1 + i] = c
            err = (w - q) / U1[i, i]
            W1[:, i:] -= err[:, None] * U1[i, i:][None, :]
            E1[:, i] = err
        Wk[:, i2:] -= E1 @ U[i1:i2, i2:]
    return Q


def dequant_codes(Q, S):
    import torch
    e2 = torch.as_tensor(E2M1, device=Q.device)
    v = e2[(Q & 7).long()]
    v = torch.where((Q & 8) > 0, -v, v)
    return v * S.repeat_interleave(16, dim=1)


def proxy(Wt, Qd, H):
    D = Wt - Qd
    return float(((D @ H) * D).sum())


def pack(codes: np.ndarray) -> np.ndarray:
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)


def source_weight(rd, L: int, mod: str) -> np.ndarray:
    """The FP8 source weight dequantized exactly as s07 `overlay` does before its RTN."""
    n = f"layers.{L}.{mod}.weight"
    w = rd.get(n).view(np.uint8)
    s = rd.get(n[:-len("weight")] + "scale")
    return G.e4m3_decode(w) * np.repeat(np.repeat(G.e8m0(s), 32, 0), 32, 1)[: w.shape[0], : w.shape[1]]


# ----------------------------------------------------------------------------------------- capture
class Capture:
    """Forward pre-hooks accumulate H = sum x x^T (f32, on the GPU) for every overlay linear; wo_a (read by an einsum,
    block-diagonal over o_groups) is captured by wrapping torch.einsum and gets one H per group."""

    def __init__(self, blk, names: list[str]):
        import torch
        self.torch = torch
        self.H, self.n, self.handles = {}, {}, []
        mods = dict(blk.named_modules())
        self.wo_a = {}
        for n in names:
            if n.endswith("wo_a"):
                self.wo_a[mods[n].weight.data_ptr()] = n
                continue
            if n not in mods:
                continue
            self.handles.append(mods[n].register_forward_pre_hook(self._hook(n)))
        self._einsum = torch.einsum
        cap = self

        def einsum(eq, *ops):
            if eq == "bsgd,grd->bsgr" and len(ops) == 2 and ops[1].data_ptr() in cap.wo_a:
                x = ops[0].detach()
                n = cap.wo_a[ops[1].data_ptr()]
                g = x.shape[2]
                xf = x.reshape(-1, g, x.shape[3]).float()
                if n not in cap.H:
                    cap.H[n] = torch.zeros(g, x.shape[3], x.shape[3], device=x.device, dtype=torch.float32)
                    cap.n[n] = 0
                xt = xf.transpose(0, 1)                                  # [g, t, d]
                cap.H[n] += torch.bmm(xt.transpose(1, 2), xt)
                cap.n[n] += xf.shape[0]
            return cap._einsum(eq, *ops)
        torch.einsum = einsum

    def _hook(self, n):
        torch = self.torch

        def hook(mod, inputs):
            x = inputs[0].detach()
            xf = x.reshape(-1, x.shape[-1]).float()
            if n not in self.H:
                self.H[n] = torch.zeros(x.shape[-1], x.shape[-1], device=x.device, dtype=torch.float32)
                self.n[n] = 0
            self.H[n].addmm_(xf.t(), xf)
            self.n[n] += xf.shape[0]
        return hook

    def close(self):
        for h in self.handles:
            h.remove()
        self.torch.einsum = self._einsum


def gptq_layer(L: int, cap: Capture, names: list[str]) -> dict:
    """GPTQ every overlay linear of layer L, write $OUT/L<LL>.safetensors atomically. -> per-linear report."""
    import torch
    from ops import s07_quant as S7
    rd_src = S7.src_reader(L)
    rtn = st_io.Reader(RTN / f"L{L:02d}.safetensors")
    items, rep = [], {}
    for n in names:
        wq_rtn = rtn.get(n + ".weight")
        sb = rtn.get(n + ".weight_scale")
        g = float(rtn.get(n + ".weight_scale_2").reshape(-1)[0])
        Wn = source_weight(rd_src, L, n)
        c_rtn = _codes_np(Wn)
        if not np.array_equal(pack(c_rtn), wq_rtn):
            raise SystemExit(f"L{L} {n}: RTN recomputed from the source differs from the shipped overlay")
        S = (G.e4m3_decode(sb) * g).astype(np.float32)
        Wt = torch.from_numpy(Wn.astype(np.float32)).cuda()
        St = torch.from_numpy(S).cuda()
        Qr = torch.from_numpy(c_rtn).cuda()
        r = {"tokens": int(cap.n.get(n, 0))}
        if n not in cap.H:
            codes, r["method"] = Qr, "rtn (no input captured)"
        else:
            Hn = cap.H[n]
            if Hn.dim() == 2:
                Qg = gptq_nvfp4(Wt, Hn, St)
                pr, pg = proxy(Wt, dequant_codes(Qr, St), Hn), proxy(Wt, dequant_codes(Qg, St), Hn)
            else:                                   # wo_a: block-diagonal, one H per group of rows
                G_, C = Hn.shape[0], Hn.shape[1]
                rg = Wt.shape[0] // G_
                parts, pr, pg = [], 0.0, 0.0
                for k in range(G_):
                    sl = slice(k * rg, (k + 1) * rg)
                    q = gptq_nvfp4(Wt[sl], Hn[k], St[sl])
                    parts.append(q)
                    pr += proxy(Wt[sl], dequant_codes(Qr[sl], St[sl]), Hn[k])
                    pg += proxy(Wt[sl], dequant_codes(q, St[sl]), Hn[k])
                Qg = torch.cat(parts)
            r.update(proxy_rtn=pr, proxy_gptq=pg, ratio=pg / pr if pr > 0 else None)
            if pg <= pr:
                codes, r["method"] = Qg, "gptq"
            else:
                codes, r["method"] = Qr, "rtn (gptq proxy worse)"
            r["codes_changed"] = float((codes != Qr).float().mean())
        items += [(n + ".weight", "U8", pack(codes.cpu().numpy())), (n + ".weight_scale", "F8_E4M3", sb),
                  (n + ".weight_scale_2", "F32", np.asarray([g], np.float32))]
        rep[n] = r
        del Wt, St, Qr
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"L{L:02d}.safetensors.tmp"
    st_io.write(tmp, items, metadata={"format": "thor-overlay-nvfp4", "layer": str(L), "rounding": "gptq",
                                      "lever": "docs/levers/LEVER1_GPTQ_OVERLAY.md"})
    os.replace(tmp, OUT / f"L{L:02d}.safetensors")
    env.atomic_json(LV / "report" / f"L{L:02d}.json", rep)
    return rep


def _codes_np(Wn: np.ndarray) -> np.ndarray:
    """Unpacked RTN codes [R, C] (ggml_quants.nvfp4_quantize, unpacked)."""
    p = G.nvfp4_quantize(Wn)["weight"]
    c = np.empty((p.shape[0], p.shape[1] * 2), np.uint8)
    c[:, 0::2], c[:, 1::2] = p & 15, p >> 4
    return c


def overlay_names(L: int) -> list[str]:
    rd = st_io.Reader(RTN / f"L{L:02d}.safetensors")
    return sorted({n.rsplit(".", 1)[0] for n in rd.names()})


def cmd_layer(a):
    import torch
    from ops.lib import replay
    L = a.layer
    run = replay.Run(RUN)
    arm = "teacher"
    if run.led.done(f"{arm}/L{L}"):
        print(f"L{L} done"); return
    if L > 0 and not run.led.done(f"{arm}/L{L - 1}"):
        raise SystemExit(f"layer {L - 1} not finished")
    env.assert_no_gpu_server("lever1")
    M = replay.load_reference("tilelang", a.chunk)
    replay.install_fq_linear(M)
    blk, args = replay.build_layer(M, L, run.C.max_len)
    torch.set_default_device("cuda")
    al = replay.arm_layer_for(M, args, run, run.arm(arm), L)
    replay.configure(blk, al)
    names = overlay_names(L)
    t0 = time.time()
    payloads = None
    emb = None
    if L == 0:
        from ops.lib import shards
        emb = shards.ShardIndex().get("embed.weight").cuda()

    def fwd(r):
        if emb is None:
            return replay.forward_row(M, blk, run, arm, L, r, a.chunk)
        s03 = replay.s03mod()
        ids = torch.from_numpy(run.C.tokens[run.gsl(r)].astype(np.int64)).cuda()
        if run.C.rows[r]["images"]:
            raise SystemExit(f"row {r} has images (prep admits text rows only)")
        h = torch.nn.functional.embedding(ids, emb)
        x = h.unsqueeze(1).repeat(1, s03.HC, 1)[None].contiguous()          # as replay.unit_embed writes it
        pm = torch.zeros(1, h.size(0), s03.HC, dtype=torch.float32, device="cuda"); pm[..., 0] = 1.0
        return replay.forward_row(M, blk, run, arm, L, r, a.chunk, x=x, pm=pm, im=replay.image_mask(run, r))
    if not (OUT / f"L{L:02d}.safetensors").exists() or not run.led.done(f"lever1/L{L}"):
        if any(run.led.done(f"{arm}/L{L}/r{r}") for r in run.rows) or any((RUN / arm / "journal" / f"L{L}").glob("r*.npz")):
            raise SystemExit(f"L{L}: rows applied without a finished overlay (protocol violated)")
        cap = Capture(blk, names)
        payloads = {}
        try:
            for r in run.rows:
                payloads[r] = fwd(r)
        finally:
            cap.close()
        t1 = time.time()
        rep = gptq_layer(L, cap, names)
        del cap
        torch.cuda.empty_cache()
        run.led.finish(f"lever1/L{L}")
        k = sum(v["method"] == "gptq" for v in rep.values())
        log(f"L{L}: capture {t1 - t0:.0f}s, gptq {time.time() - t1:.0f}s; {k}/{len(rep)} linears gptq; " +
            ", ".join(f"{n.split('.')[-1]} {v.get('ratio') or 0:.3f}" for n, v in rep.items()))
    replay.reconcile(run, arm, L)
    for r in run.rows:
        if run.led.done(f"{arm}/L{L}/r{r}"):
            continue
        p = payloads[r] if payloads is not None else fwd(r)
        replay.apply_row(run, arm, L, r, replay.journal_row(run, arm, L, r, p))
    replay.finish_layer(run, arm, L)
    log(f"L{L} done in {time.time() - t0:.0f}s")


def cmd_finish(a):
    rep = {L: json.load(open(LV / "report" / f"L{L:02d}.json")) for L in range(N_LAYERS)}
    missing = [L for L in range(N_LAYERS) if not (OUT / f"L{L:02d}.safetensors").exists()]
    if missing:
        raise SystemExit(f"overlay layers missing: {missing}")
    for L in range(N_LAYERS):
        a_ = st_io.Reader(RTN / f"L{L:02d}.safetensors"); b_ = st_io.Reader(OUT / f"L{L:02d}.safetensors")
        if sorted(a_.names()) != sorted(b_.names()):
            raise SystemExit(f"L{L}: tensor set differs from the RTN overlay")
        for n in a_.names():
            if a_.get(n).shape != b_.get(n).shape or (not n.endswith(".weight") and not np.array_equal(a_.get(n), b_.get(n))):
                raise SystemExit(f"L{L} {n}: shape or scale differs from the RTN overlay")
    methods = {}
    for L, r in rep.items():
        for n, v in r.items():
            methods[v["method"]] = methods.get(v["method"], 0) + 1
    ratios = [v["ratio"] for r in rep.values() for v in r.values() if v.get("ratio")]
    summ = {"methods": methods, "proxy_ratio_median": float(np.median(ratios)) if ratios else None,
            "proxy_ratio_min": float(min(ratios)) if ratios else None, "proxy_ratio_max": float(max(ratios)) if ratios else None,
            "config": json.load(open(LV / "config.json")), "ts": env.now()}
    env.atomic_json(LV / "summary.json", summ)
    env.atomic_json(OUT / "overlay.json", {"format": "thor-overlay-nvfp4", "layers": N_LAYERS, "rounding": "gptq",
                                           "rule": "codes GPTQ-rounded; scales copied from overlay_nvfp4 (RTN)",
                                           "lever": "docs/levers/LEVER1_GPTQ_OVERLAY.md", "ts": env.now()})
    print(json.dumps(summ, indent=1))


def cmd_selftest(a):
    import torch
    rng = np.random.default_rng(0)
    Wn = (rng.standard_normal((64, 512)) * 0.02).astype(np.float32)
    Wn[3, 17] = 0.5
    q = G.nvfp4_quantize(Wn)
    S = (G.e4m3_decode(q["weight_scale"]) * float(q["weight_scale_2"])).astype(np.float32)
    dev = "cuda" if torch.cuda.is_available() and a.cuda else "cpu"
    Wt, St = torch.from_numpy(Wn).to(dev), torch.from_numpy(S).to(dev)
    c_rtn = _codes_np(Wn)
    c_t, _ = rtn_codes(Wt, St.repeat_interleave(16, 1))
    assert np.array_equal(c_t.cpu().numpy(), c_rtn), "torch RTN codes != numpy RTN codes"
    torch.set_default_dtype(torch.bfloat16)          # as replay.load_reference leaves it: must not leak into GPTQ
    Qi = gptq_nvfp4(Wt, torch.eye(512, device=dev, dtype=torch.float32), St)
    assert np.array_equal(Qi.cpu().numpy(), c_rtn), "GPTQ with H = I is not RTN"
    assert np.array_equal(pack(c_rtn), q["weight"]), "pack != nvfp4_quantize packing"
    deq = G.nvfp4_dequant(q["weight"], q["weight_scale"], float(q["weight_scale_2"]))
    assert np.allclose(dequant_codes(torch.from_numpy(c_rtn).to(dev), St).cpu().numpy(), deq), "dequant mismatch"
    X = torch.from_numpy((rng.standard_normal((4096, 512)) @ rng.standard_normal((512, 512)) * 0.1).astype(np.float32)).to(dev)
    H = X.t() @ X
    Qg = gptq_nvfp4(Wt, H, St)
    pr, pg = proxy(Wt, dequant_codes(torch.from_numpy(c_rtn).to(dev), St), H), proxy(Wt, dequant_codes(Qg, St), H)
    assert pg < pr, f"GPTQ proxy {pg} not below RTN {pr} on correlated inputs"
    torch.set_default_dtype(torch.float32)
    print(f"selftest OK ({dev}): H=I -> RTN exact; correlated H: proxy gptq/rtn = {pg / pr:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep"); p.add_argument("--seed", type=int, default=0); p.set_defaults(f=cmd_prep)
    p = sp.add_parser("selftest"); p.add_argument("--cuda", action="store_true"); p.set_defaults(f=cmd_selftest)
    p = sp.add_parser("layer"); p.add_argument("layer", type=int); p.add_argument("--chunk", type=int, default=8192)
    p.set_defaults(f=cmd_layer)
    p = sp.add_parser("finish"); p.set_defaults(f=cmd_finish)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
