#!/usr/bin/env python3
"""s03: layer-major saliency pass over the s02 corpus. One pass banks every statistic later stages
need, so the 475 GiB teacher is never forwarded twice (PLAN.md stage 2).

ORDER. Layer-major, the opposite of GLM's chunk-major order, because the backbone is 3x the free
disk: each unit loads ONE decoder layer (one ~7.4 GB shard) and pushes every corpus row through
it. The residual stream (4 hyper-connection copies, bf16, 40,960 B/token) and pre_mix (fp32
[4]) live in one on-disk array updated in place, so the corpus size is bounded by NVMe, not RAM.

UNITS (each its own process; `run` executes them in order with a verified reclaim between):
  hash          token ids -> Engram hash ids [T, 2, 24] (reference NgramHashState, CPU)
  engram L      rows of the layer-L Engram table for those ids, one sequential sweep of shard
                47 (L=1) or 48 (L=14); fp8 values [T, 24, 256] + E8M0 scales [T, 24, 8]. CPU/IO
                only; the tables can live on another drive (--engram-dir).
  embed         embedding (+ ViT/aligner for vision rows) -> stream, identity pre_mix
  layer L       one decoder layer over every row (0..39): Engram first for L in {1, 14}, then
                the reference Block with the instrumented MoE; banks the statistics below
  head          final hc_pre + norm + head -> teacher top-32 log-probs, logsumexp, next-token NLL

CRASH SAFETY (layer units). A row's outputs go to a journal file first; the stream file is only
overwritten after the accumulator checkpoint that already includes the row is on disk:
  compute row -> journal (atomic) -> [every --ckpt-rows rows] accumulators + covered-row list
  (atomic) -> apply journals to the stream / routing / state files -> mark applied -> delete
On restart, rows in the checkpoint are re-applied from their journals (idempotent); rows after
it are recomputed from the untouched stream, and their stale journals are discarded. Nothing is
counted twice and nothing is lost (GLM lesson: a (chunk, block) ledger against double counting).

CROSS-LAYER STATE. Attention in V4.1 is shared down the stack: KV-source layers 2/8/14/20 publish
the compressed KV and index keys, index-source layers 2,8,...,36 publish top-k indices, layer 20
publishes candidate blocks. Under layer-major order those are saved per row by the publishing
layer (state/<kind>_L<src>/r<row>.npy) and re-installed into model.shared_attn before each row of
a consuming layer; a state directory is deleted once its last consumer has finished.

STATISTICS (bank/L<L>.npz + routing/L<L>_*.npy), held-out rows excluded from every accumulator:
  REAP family per pool and expert (sum/sq of g*||f||, nrm/nsq, gat/gsq, cnt), log-saliency hist,
  gated-output vector sum (heal gain), HOPE F (384 x 384, sum and count), Super-Expert max
  down_proj output, input amax of w1|w3 and w2 (NVFP4 activation scales), per-column sum x^2 of
  both expert inputs (imatrix), the same for the shared expert; teacher routing (top-6 ids and
  weights) for every token of every row, held-out included (heal replay, drift test, s04 KL).

MEMORY. One layer resident (~7.4 GB MXFP4/FP8) plus one row's activations. Rows are 8k except the
long-context pool (32k-128k); attention runs over the whole row, every per-token part runs in
8k token chunks (hooks.chunked_block), the indexer is query-chunked (hooks.chunked_indexer), and
memfence.require() is called with the row's predicted peak before each row.

RUN (only with no model server up; the stage refuses otherwise):
    setsid nohup python3 ops/s03_saliency.py run > ops/logs/s03.log 2>&1 &
    python3 ops/s03_saliency.py status
Options of note: --kernels torch (if TileLang fails s01), --engram-dir /mnt/seagate/v41,
--fetch-shards / --drop-shards (stream one layer shard at a time when the disk cannot hold 475 GiB).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ops import corpus_spec as spec  # noqa: E402
from ops.lib import env  # noqa: E402

# Domain-REAP track (docs/domain/PLAN.md, ops/dom/README.md): V41_DOM=1 reads the 6-bucket domain corpus
# and writes stream, journals, routing, state, bank and ledger under $V41_WORK/dom/s03; unset, the spec
# and every path are exactly the original ones.
DOM = os.environ.get("V41_DOM") == "1"
if DOM:
    from ops.dom import corpus_spec_dom as spec  # noqa: E402,F811

# V41_DOM_PASS=<p> (ops/dom/passes.py): one pass over a bucket subset, corpus dom/corpus_<p>, work dir dom/s03_<p>.
# Every pass banks all len(spec.BUCKETS) buckets (absent ones stay zero), so pass banks merge by summation.
PASS = os.environ.get("V41_DOM_PASS", "") if DOM else ""
# V41_EASYEP_REC=1 (domain track only; ops/dom/easyep.py, docs/domain/EASYEP_BASELINE.md): the layer units also
# record EASY-EP's per-token terms (hooks.EasyEPRec) to <work dir>/easyep/L<L>_{gn,cos}.npy. Unset: no change.
EASYEP = DOM and os.environ.get("V41_EASYEP_REC") == "1"
STAGE = "s03"
CORPUS = env.WORK / "dom" / (f"corpus_{PASS}" if PASS else "corpus") if DOM else env.WORK / "corpus"
D = env.WORK / "dom" / (f"s03_{PASS}" if PASS else "s03") if DOM else env.WORK / "s03"
LEDGER = D / "s03_ledger.json" if DOM else env.LOGS / "s03_ledger.json"
# Accumulator rows: the original pass banks per bucket; the domain pass banks per sub-area (spec.SUBAREAS, row
# field sub_id), so masks can weight sub-areas and bucket totals are sums over a bucket's sub-areas.
STAT_BUCKETS = spec.SUBAREAS if DOM else spec.BUCKETS
STAT_KEY = "sub_id" if DOM else "bucket_id"
# S1 data stage (docs/S1_DATA.md, ops/s1/): V41_S1=<tag> reads $V41_WORK/s1/corpus_<tag> and writes $V41_WORK/s1/s03_<tag>
# with its own ledger there. Accumulator rows are the corpus manifest's `buckets`; the layer units also bank the per-bucket
# g^2-weighted imatrix (FFNStats g2=True) and the head also writes the teacher's log-prob of SPECIAL_IDS (stop / DSML /
# turn tokens, which top-32 often misses) and its full-vocab entropy. Unset (or with V41_DOM): no change at all.
S1 = "" if DOM else os.environ.get("V41_S1", "")
if S1:
    CORPUS = env.WORK / "s1" / f"corpus_{S1}"
    D = env.WORK / "s1" / f"s03_{S1}"
    LEDGER = D / "s03_ledger.json"
    S1_BUCKETS = json.load(open(CORPUS / "manifest.json"))["buckets"]
    STAT_BUCKETS = S1_BUCKETS
# token -> id; asserted against the tokenizer in unit_head
SPECIAL_IDS = {"<｜end▁of▁sentence｜>": 1, "</think>": 128822, "<think>": 128821, "｜DSML｜": 128825, "<｜User｜>": 128803,
               "<｜System｜>": 128799, "<｜Assistant｜>": 128804, "</": 1718, "<": 30}
CFG = json.load(open(env.INFERENCE / "config.json"))
N_LAYERS, HC, DIM, INTER, E, K = CFG["n_layers"], CFG["hc_mult"], CFG["dim"], CFG["moe_inter_dim"], CFG["n_routed_experts"], CFG["n_activated_experts"]
ENGRAM_LAYERS = CFG["engram_layer_ids"]                    # [1, 14]
N_COLS = (CFG["engram_max_ngram_size"] - 1) * CFG["engram_n_heads"]   # 24
EHD = CFG["engram_head_dim"]                               # 256
TOPK_LOGITS = 32
BYTES_PER_TOKEN_PEAK = 240_000       # s01 must replace this estimate with the measured value


# ----------------------------------------------------------------------------- corpus layout
class Corpus:
    def __init__(self):
        man = json.load(open(CORPUS / "manifest.json"))
        if DOM:   # bucket ids in rows.jsonl index this order; the bank records it as `buckets`
            assert man.get("buckets") == spec.BUCKETS, ("domain corpus bucket order", man.get("buckets"), spec.BUCKETS)
            assert man.get("subareas") == spec.SUBAREAS, "domain corpus sub-area order differs from the spec"
        self.rows = [json.loads(l) for l in open(CORPUS / "rows.jsonl")]
        self.T = man["tokens_total"]
        self.max_len = man["max_row_len"]
        self.tokens = np.load(CORPUS / "tokens.npy", mmap_mode="r")
        self.types = np.load(CORPUS / "types.npy", mmap_mode="r")
        self.valid = np.load(CORPUS / "valid.npy", mmap_mode="r")
        assert self.tokens.shape[0] == self.T

    def sl(self, r: int) -> slice:
        o = self.rows[r]["offset"]
        return slice(o, o + self.rows[r]["length"])


def mm(path: Path, dtype, shape, mode="r+"):
    """Open (creating if missing) a .npy memmap."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    a = np.load(path, mmap_mode=mode)
    assert a.shape == tuple(shape) and a.dtype == np.dtype(dtype), (path, a.shape, shape, a.dtype, dtype)
    return a


def stream_files(T):
    return mm(D / "h.npy", np.uint16, (T, HC, DIM)), mm(D / "pre_mix.npy", np.float32, (T, HC))


# ----------------------------------------------------------------------------- shared state
def sources_for(L: int) -> dict:
    """Which earlier layers' published state layer L reads (kind -> source layer)."""
    r = CFG["compress_ratios"][L]
    if not r:
        return {}
    kv = max(s for s in CFG["kv_source_layers"] if s <= L)
    ix = max(s for s in CFG["index_source_layers"] if s <= L)
    need = {}
    if kv != L:
        need["kv"] = kv
    if L in CFG["index_source_layers"] and L not in CFG["kv_source_layers"]:
        need["ik"] = kv
    if L not in CFG["index_source_layers"]:
        need["topk"] = ix
    cs = CFG["candidate_source_layer"]
    if L in CFG["index_source_layers"] and 0 <= cs < L:
        need["cand"] = cs
    return need


def published_by(L: int) -> list[str]:
    out = []
    if CFG["compress_ratios"][L] and L in CFG["kv_source_layers"]:
        out += ["kv", "ik"]
    if CFG["compress_ratios"][L] and L in CFG["index_source_layers"]:
        out += ["topk"]
    if L == CFG["candidate_source_layer"]:
        out += ["cand"]
    return out


def last_consumer(kind: str, src: int) -> int:
    users = [L for L in range(N_LAYERS) if sources_for(L).get(kind) == src]
    return max(users) if users else src


def state_path(kind: str, src: int, r: int) -> Path:
    return D / "state" / f"{kind}_L{src}" / f"r{r:05d}.npy"


# ----------------------------------------------------------------------------- units
def unit_hash(a):
    import torch
    M = env.import_reference(a.kernels)
    from ops.lib.tok import Tok
    C = Corpus()
    args = env.model_args(M, max_batch_size=1, max_seq_len=C.max_len)
    layout = M.EngramLayout.from_args(args)
    hs = M.NgramHashState(args, layout, Tok(env.SRC))      # asserts the 99,092 compressed vocab
    out = mm(D / "engram" / "hash.npy", np.int32, (C.T, len(ENGRAM_LAYERS), N_COLS))
    led = env.Ledger(LEDGER)
    for r in range(len(C.rows)):
        u = f"hash/r{r}"
        if led.done(u):
            continue
        s = C.sl(r)
        ids = torch.from_numpy(C.tokens[s].astype(np.int64))[None]
        text = torch.from_numpy(C.types[s] < 0)[None]
        mask = None if bool(text.all()) else text          # Transformer: engram_mask = ~image_mask
        h = hs(ids, 0, mask)[0]                             # [n, 2, 24] int64
        assert int(h.max()) < 2 ** 31
        out[s] = h.numpy().astype(np.int32)
        if r % 16 == 15 or r == len(C.rows) - 1:
            out.flush()
            for rr in range(r - (r % 16), r + 1):
                led.finish(f"hash/r{rr}")
    out.flush()
    led.finish("hash", tokens=C.T)


def unit_engram(a):
    from ops.lib.engram_rows import tensor_memmap, gather_windowed
    L = a.layer
    li = ENGRAM_LAYERS.index(L)
    C = Corpus()
    shard = Path(a.engram_dir) / f"model-{47 + li:05d}-of-00048.safetensors"
    hashes = np.load(D / "engram" / "hash.npy", mmap_mode="r")[:, li, :]            # [T, 24]
    ids = np.ascontiguousarray(hashes).reshape(-1)
    led = env.Ledger(LEDGER)
    rowfile = env.WORK / "engram_rows" / f"engram_L{L}.v41rows"
    if not shard.exists() and rowfile.exists():
        # Shards 47/48 deleted 2026-11-24 (redownloadable); the NVMe row store is the same bytes, same order.
        from ops.lib.engram_rows import rowfile_memmap, gather_windowed_split
        tab = rowfile_memmap(rowfile)
        names = ("vals", "scales")
        if all(led.done(f"engram/L{L}/{n}") for n in names):
            return
        ov = mm(D / "engram" / f"L{L}_vals.npy", np.uint8, (C.T * N_COLS, EHD))
        osc = mm(D / "engram" / f"L{L}_scales.npy", np.uint8, (C.T * N_COLS, 264 - EHD))
        u = f"engram/L{L}/rows"
        start = led.get(u, {}).get("next_window", 0)

        def on_window_r(w):
            ov.flush(); osc.flush()
            led.mark(u, next_window=w + 1)
        t0 = time.time()
        gather_windowed_split(tab, ids, [(ov, 0, EHD), (osc, EHD, 264)], start_window=start, on_window=on_window_r)
        ov.flush(); osc.flush()
        for n in names:
            led.finish(f"engram/L{L}/{n}", seconds=round(time.time() - t0, 1), shard=str(rowfile))
        return
    vals_t = tensor_memmap(shard, f"layers.{L}.engram.embed.weight")
    scl_t = tensor_memmap(shard, f"layers.{L}.engram.embed.scale")
    for name, table, width in (("vals", vals_t, EHD), ("scales", scl_t, scl_t.shape[1])):
        u = f"engram/L{L}/{name}"
        if led.done(u):
            continue
        out = mm(D / "engram" / f"L{L}_{name}.npy", np.uint8, (C.T * N_COLS, width))
        start = led.get(u, {}).get("next_window", 0)

        def on_window(w, out=out, u=u):
            out.flush()
            led.mark(u, next_window=w + 1)
        t0 = time.time()
        gather_windowed(table, ids, out, start_window=start, on_window=on_window)
        out.flush()
        led.finish(u, seconds=round(time.time() - t0, 1), shard=str(shard))


def unit_embed(a):
    import torch
    M = env.import_reference(a.kernels)
    from ops.lib import shards
    C = Corpus()
    env.assert_no_gpu_server(STAGE)
    idx = shards.ShardIndex()
    torch.set_default_dtype(torch.bfloat16)
    W = idx.get("embed.weight").cuda()
    H, PM = stream_files(C.T)
    led = env.Ledger(LEDGER)
    vis = None
    for r, row in enumerate(C.rows):
        u = f"embed/r{r}"
        if led.done(u):
            continue
        s = C.sl(r)
        ids = torch.from_numpy(C.tokens[s].astype(np.int64)).cuda()
        h = torch.nn.functional.embedding(ids, W)                      # [n, dim]
        if row["images"]:
            vis = vis or build_vision(M, idx)
            merge_images(M, vis, row, h, C.types[s])
        H[s] = h.unsqueeze(1).repeat(1, HC, 1).view(torch.int16).cpu().numpy().view(np.uint16)
        pm = np.zeros((h.size(0), HC), np.float32); pm[:, 0] = 1.0     # make_identity_pre_mix
        PM[s] = pm
        H.flush(); PM.flush()
        led.finish(u)
    led.finish("embed", tokens=C.T)


def build_vision(M, idx):
    import torch
    args = env.model_args(M, max_batch_size=1)
    from ops.lib import shards  # noqa: F401
    with torch.device("cuda"):
        vit, aligner = M.ViT(args), M.Aligner(args)
    for mod, pre in ((vit, "vision."), (aligner, "aligner.")):
        sd = {n[len(pre):]: idx.get(n) for n in idx.names(pre)}
        missing, unexpected = mod.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, (pre, missing[:5], unexpected[:5])
        mod.eval()
    delim = {k: idx.get(k).cuda() for k in ("image_start", "image_end", "image_newline")}
    return {"args": args, "vit": vit, "aligner": aligner, **delim}


def merge_images(M, vis, row, h, types_np):
    """Transformer.merge_image_embeddings for one row, with a cross-check that s02's span layout
    equals what the reference load_image produces for the same file."""
    import torch
    from image_processor import IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START, load_image
    types = torch.from_numpy(types_np.astype(np.int64)).cuda()
    for im in row["images"]:
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image({"url": im["path"]}, vis["args"])
        assert (n_llm_h, n_llm_w) == (im["n_llm_h"], im["n_llm_w"]), ("s02/s03 image grid mismatch", im)
        sl = slice(im["start"], im["start"] + im["n"])
        t = types[sl]
        span = h[sl]
        span[t == IMAGE_START] = vis["image_start"].to(h.dtype)
        span[t == IMAGE_END] = vis["image_end"].to(h.dtype)
        span[t == IMAGE_NEW_LINE] = vis["image_newline"].to(h.dtype)
        # vision.py builds its rotary cos/sin (lru-cached) on the default device; generate.py runs with
        # cuda as the default, so do the same here (2026-10-19: cpu cos/sin vs cuda q in the s03 embed)
        with torch.inference_mode(), torch.device("cuda"):
            emb = vis["aligner"](vis["vit"](patches.cuda(), n_vit_h, n_vit_w), n_vit_h, n_vit_w)
        span[t == IMAGE] = emb.to(h.dtype)
        h[sl] = span


def unit_layer(a):
    import torch
    from ops.lib import memfence, shards
    from ops.lib.hooks import FFNStats, chunked_block, chunked_indexer, instrument_moe
    if EASYEP:
        from ops.lib.hooks import EasyEPRec, instrument_easyep
    L = a.layer
    env.assert_no_gpu_server(STAGE)
    M = env.import_reference(a.kernels)
    if a.kernels == "torch":
        from ops.lib import torch_kernels
        torch_kernels.install(M, "torch")
    chunked_indexer(M)
    chunked_block(M, a.token_chunk)
    stats_of: dict = {}
    instrument_moe(M, stats_of)
    C = Corpus()
    args = env.model_args(M, max_batch_size=1, max_seq_len=C.max_len)
    torch.set_default_dtype(torch.bfloat16)
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    idx = shards.ShardIndex()
    blk = shards.build_block(M, args, L, idx, "cuda", with_engram=True)
    idx.close()
    st = FFNStats(len(STAT_BUCKETS), E, DIM, INTER, "cuda", **({"g2": True} if S1 else {}))
    stats_of[id(blk.ffn)] = st
    rec = None
    if EASYEP:
        rec = st.rec = EasyEPRec()
        instrument_easyep(M, rec)
    # model.py creates some tensors without a device (get_window_topk_idxs); generate.py runs with
    # cuda as the default device, so do the same for the forward
    torch.set_default_device("cuda")

    H, PM = stream_files(C.T)
    rid = mm(D / "routing" / f"L{L}_idx.npy", np.uint16, (C.T, K))
    rw = mm(D / "routing" / f"L{L}_w.npy", np.float16, (C.T, K))
    jdir = D / "journal" / f"L{L}"; jdir.mkdir(parents=True, exist_ok=True)
    (D / "bank").mkdir(parents=True, exist_ok=True)
    ck = D / "bank" / f"L{L}.ckpt.pt"
    lst = env.Ledger(D / "bank" / f"L{L}.rows.json")       # per-layer applied-row ledger
    covered: set[int] = set()
    if ck.exists():
        blob = torch.load(ck, map_location="cuda")
        st.load(blob["state"]); covered = set(blob["rows"])
    # reconcile: re-apply covered-but-unapplied journals, drop stale ones
    for f in sorted(jdir.glob("r*.npz")):
        r = int(f.stem[1:])
        if r in covered and not lst.done(f"r{r}"):
            with np.load(f) as j:
                apply_payload(C, r, {k: j[k] for k in j.files}, H, PM, rid, rw, L)
            sync_stream(H, PM, rid, rw); lst.finish(f"r{r}"); f.unlink()
        elif r not in covered:
            f.unlink()
    for f in jdir.glob("*.tmp"):
        f.unlink()
    need = sources_for(L)
    pending: dict[int, dict] = {}        # row -> payload, applied from RAM at the checkpoint
    jw = JournalWriter()                  # journals are written + fsynced off the GPU's critical path
    taps = L in CFG["dspark_target_layer_ids"] and a.taps != "none"
    t_start, n_done = time.time(), 0
    tm = dict.fromkeys(("load", "fwd", "out", "drain", "ckpt", "apply_wait"), 0.0)   # phase seconds
    from concurrent.futures import ThreadPoolExecutor
    from ops.lib.engram_rows import read_rows
    io = ThreadPoolExecutor(max_workers=1)        # prefetches the next row's stream input (pread)
    ap = ThreadPoolExecutor(max_workers=1)        # applies a checkpoint's rows + syncs + marks, in order
    ap_fut = None
    todo = [r for r in range(len(C.rows)) if r not in covered]
    pre = {todo[0]: io.submit(read_rows, H, C.sl(todo[0]).start, C.sl(todo[0]).stop)} if todo else {}

    def apply_batch(batch: dict, L=L):
        for pr, pl in batch.items():
            apply_payload(C, pr, pl, H, PM, rid, rw, L)
        sync_stream(H, PM, rid, rw)              # durable before any row is marked applied
        lst.finish_many([f"r{pr}" for pr in batch])
        for pr in batch:
            (jdir / f"r{pr:05d}.npz").unlink()

    for ti, r in enumerate(todo):
        row = C.rows[r]
        t0 = time.time()
        s = C.sl(r)
        n = s.stop - s.start
        memfence.require(n * BYTES_PER_TOKEN_PEAK / 2**30 + 2.0, f"L{L} r{r} ({n} tok)")
        hx = pre.pop(r).result()
        if ti + 1 < len(todo):
            nx = C.sl(todo[ti + 1]); pre[todo[ti + 1]] = io.submit(read_rows, H, nx.start, nx.stop)
        x = torch.from_numpy(hx).cuda().view(torch.bfloat16)[None]   # [1, n, 4, dim]
        del hx
        pm = torch.from_numpy(np.ascontiguousarray(PM[s])).cuda()[None]
        ty = C.types[s]
        image_mask = torch.from_numpy(ty >= 0).cuda()[None] if (ty >= 0).any() else None
        for kind, src in need.items():
            install_state(M, kind, src, r)
        valid = torch.from_numpy(C.valid[s].astype(bool)).cuda()
        if row["heldout"]:
            valid = torch.zeros_like(valid)
        st.start_row(torch.full((n,), row[STAT_KEY], dtype=torch.long, device="cuda"), valid)
        if rec is not None:
            rec.start_row()
        torch.cuda.synchronize(); t1 = time.time(); tm["load"] += t1 - t0
        with torch.inference_mode():
            if blk.engram is not None:
                x = run_engram(blk, x, L, s, image_mask, a.token_chunk)
            tap = x.mean(dim=2)[0] if taps and (a.taps == "all" or row["heldout"]) else None
            y, ffn_pre = blk(x, 0, pm, image_mask)
        torch.cuda.synchronize(); t2 = time.time(); tm["fwd"] += t2 - t1
        ridx = torch.cat([i for i, _ in st.route]).cpu().numpy().astype(np.uint16)
        rwt = torch.cat([w for _, w in st.route]).cpu().numpy().astype(np.float16)
        assert ridx.shape == (n, K)
        payload = {"h": y[0].contiguous().view(torch.int16).cpu().numpy(), "pre_mix": ffn_pre[0].float().cpu().numpy(),
                   "ridx": ridx, "rw": rwt}
        for kind in published_by(L):
            payload["state_" + kind] = grab_state(M, blk, kind, n)
        if tap is not None:
            payload["tap"] = tap.contiguous().view(torch.int16).cpu().numpy()
        if rec is not None:
            gn, cos = rec.take()
            assert gn.shape == (n, K) and cos.shape == (n, 2), (gn.shape, cos.shape, n)
            payload["ez_gn"], payload["ez_cos"] = gn.cpu().numpy(), cos.cpu().numpy()
        jw.put(jdir / f"r{r:05d}.npz", payload)
        pending[r] = payload
        del x, y, ffn_pre
        n_done += n
        tm["out"] += time.time() - t2
        if len(pending) >= a.ckpt_rows or r == len(C.rows) - 1:
            t3 = time.time()
            jw.drain()                               # every pending row's journal durable first
            t4 = time.time(); tm["drain"] += t4 - t3
            if ap_fut is not None:                   # the previous checkpoint's apply must have landed
                ap_fut.result()
            t4b = time.time(); tm["apply_wait"] += t4b - t4; t4 = t4b
            covered |= set(pending)
            tmp = ck.with_suffix(".tmp")
            torch.save({"state": {k: v.clone() for k, v in st.state().items()}, "rows": sorted(covered)}, tmp)
            os.replace(tmp, ck)
            t5 = time.time(); tm["ckpt"] += t5 - t4
            ap_fut = ap.submit(apply_batch, pending)  # overlaps the next rows' compute
            pending = {}
            el = time.time() - t_start
            env.log(f"L{L}: {len(covered)}/{len(C.rows)} rows, {n_done / max(el, 1e-9):.0f} tok/s, "
                    f"cuda peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, phase s "
                    + " ".join(f"{k}={v:.0f}" for k, v in tm.items()), STAGE)
    if ap_fut is not None:
        ap_fut.result()
    io.shutdown(); ap.shutdown()
    jw.close()
    finalize_layer(L, st, C)


class JournalWriter:
    """One background thread that writes row journals (savez to .tmp, fsync, rename) in order while
    the GPU computes the next rows. drain() blocks until every queued journal is durable and re-raises
    a writer error, so the crash-safety order is unchanged: journal durable -> accumulator checkpoint
    -> apply to the stream -> mark applied. The payload arrays are the ones held for the RAM apply,
    so the queue costs no extra memory."""

    def __init__(self):
        import queue
        import threading
        self.q, self.err = queue.Queue(), None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while True:
            item = self.q.get()
            try:
                if item is None:
                    return
                if self.err is None:
                    jf, payload = item
                    with open(jf.with_suffix(".tmp"), "wb") as fh:
                        np.savez(fh, **payload)
                        fh.flush(); os.fsync(fh.fileno())
                    os.replace(jf.with_suffix(".tmp"), jf)
            except BaseException as e:      # surfaced by drain(); later items are skipped
                self.err = e
            finally:
                self.q.task_done()

    def put(self, jf, payload):
        if self.err is not None:
            raise RuntimeError("journal writer failed") from self.err
        self.q.put((jf, payload))

    def drain(self):
        self.q.join()
        if self.err is not None:
            raise RuntimeError("journal writer failed") from self.err

    def close(self):
        self.drain()
        self.q.put(None)
        self.t.join()


def run_engram(blk, x, L, s, image_mask, chunk):
    """Engram over token chunks (it is per-token), with rows served from the s03 engram files."""
    import torch
    vals = np.load(D / "engram" / f"L{L}_vals.npy", mmap_mode="r")
    scl = np.load(D / "engram" / f"L{L}_scales.npy", mmap_mode="r")
    n = x.size(1)
    out = torch.empty_like(x)
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        a0, a1 = (s.start + c0) * N_COLS, (s.start + c1) * N_COLS
        v = torch.from_numpy(np.ascontiguousarray(vals[a0:a1])).cuda().view(torch.float8_e4m3fn)
        sc = torch.from_numpy(np.ascontiguousarray(scl[a0:a1])).cuda().view(torch.float8_e8m0fnu)
        blk.engram.embed.rows_fp8 = v.view(1, c1 - c0, N_COLS, EHD)
        blk.engram.embed.rows_scale = sc.view(1, c1 - c0, N_COLS, -1)
        dummy = torch.zeros(1, c1 - c0, N_COLS, dtype=torch.long, device=x.device)
        mask = None if image_mask is None else ~image_mask[:, c0:c1]
        out[:, c0:c1] = blk.engram(x[:, c0:c1], dummy, mask)
    blk.engram.embed.rows_fp8 = blk.engram.embed.rows_scale = None
    return out


def grab_state(M, blk, kind, n):
    import torch
    r = CFG["compress_ratios"][blk.layer_id]
    if kind == "kv":
        t = blk.attn.compress_kv_cache[0, : n // r]
    elif kind == "ik":
        t = blk.attn.indexer.k_cache[0, : n // r]
    elif kind == "topk":
        return M.shared_attn.topk_idxs[0].cpu().numpy()
    else:  # cand: None when the candidate mask is the identity at this length
        b = M.shared_attn.candidate_bits
        return np.zeros((0,), np.uint8) if b is None else b[0].cpu().numpy()
    return t.contiguous().view(torch.int16).cpu().numpy()


def install_state(M, kind, src, r):
    import torch
    a = np.load(state_path(kind, src, r))
    sa = M.shared_attn
    if kind in ("kv", "ik"):
        t = torch.from_numpy(a).cuda().view(torch.bfloat16)[None]
        if kind == "kv":
            sa.compress_kv = t
        else:
            sa.index_k = t
    elif kind == "topk":
        sa.topk_idxs = torch.from_numpy(a).cuda()[None]
    else:
        sa.candidate_bits = None if a.size == 0 else torch.from_numpy(a).cuda()[None]


def _pwrite_rows(mm_arr: np.memmap, s: slice, data: np.ndarray) -> None:
    """mm_arr[s] = data through pwrite on the backing file. Assigning into the 204 GB memmap
    page-faulted every target page in from disk before overwriting it (22% of a layer unit,
    2026-10-19 profile); pwrite shares the page cache with the mapping, so readers stay coherent."""
    row_bytes = int(np.prod(mm_arr.shape[1:])) * mm_arr.itemsize
    buf = np.ascontiguousarray(data).view(np.uint8).reshape(-1)
    assert buf.size == (s.stop - s.start) * row_bytes
    fd = os.open(mm_arr.filename, os.O_WRONLY)
    try:
        off, done = mm_arr.offset + s.start * row_bytes, 0
        while done < buf.size:
            done += os.pwrite(fd, buf[done:done + (256 << 20)], off + done)
    finally:
        os.close(fd)


_EZ: dict = {}      # (L, name) -> EASY-EP recorder memmap (V41_EASYEP_REC only)


def _ez_mm(L: int, name: str, T: int):
    if (L, name) not in _EZ:
        _EZ[(L, name)] = mm(D / "easyep" / f"L{L}_{name}.npy", np.float32, (T, K if name == "gn" else 2))
    return _EZ[(L, name)]


def sync_stream(H, PM, rid, rw) -> None:
    fd = os.open(H.filename, os.O_RDONLY)
    try:
        os.fdatasync(fd)
    finally:
        os.close(fd)
    PM.flush(); rid.flush(); rw.flush()
    for a in _EZ.values():
        a.flush()


def apply_payload(C, r, j: dict, H, PM, rid, rw, L):
    """Write one row's outputs (from RAM, or a journal on resume). The caller syncs once per
    checkpoint (sync_stream) before marking rows applied."""
    s = C.sl(r)
    _pwrite_rows(H, s, j["h"].view(np.uint16))
    PM[s] = j["pre_mix"]
    rid[s] = j["ridx"]
    rw[s] = j["rw"]
    for k in j:
        if k.startswith("state_"):
            p = state_path(k[6:], L, r)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, j[k])
        elif k.startswith("ez_"):
            _ez_mm(L, k[3:], C.T)[s] = j[k]
        elif k == "tap":
            p = D / "taps" / f"L{L}" / f"r{r:05d}.npy"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, j[k].view(np.uint16))


def finalize_layer(L, st, C):
    import torch
    out = {k: v.double().cpu().numpy() if v.dtype.is_floating_point else v.cpu().numpy() for k, v in st.state().items()}
    extra = {"subareas": np.array(spec.SUBAREAS)} if DOM else {}   # domain bank rows are sub-areas, not buckets
    # an all-held-out pass (dsml50k, the S10 L1b panels) banks only zeros by design: store them compressed
    # (~150 KB instead of 155 MB per layer; np.load reads both forms identically)
    save = np.savez_compressed if all(r["heldout"] for r in C.rows) else np.savez
    save(D / "bank" / f"L{L}.npz", **out, buckets=np.array(S1_BUCKETS if S1 else spec.BUCKETS),
             rows=np.array(len(C.rows)), heldout_rows=np.array(sum(r["heldout"] for r in C.rows)), **extra)
    led = env.Ledger(LEDGER)
    led.finish(f"layer/L{L}", tokens_counted=float(out["n_tok_sh"][0]))
    # retire published state whose last consumer is this layer
    for src in range(L + 1):
        for kind in published_by(src):
            if last_consumer(kind, src) <= L and (D / "state" / f"{kind}_L{src}").exists():
                shutil.rmtree(D / "state" / f"{kind}_L{src}")
    (D / "bank" / f"L{L}.ckpt.pt").unlink(missing_ok=True)
    torch.cuda.empty_cache()


def unit_head(a):
    import torch
    from ops.lib import shards
    from ops.lib.hooks import topk_logprobs
    env.assert_no_gpu_server(STAGE)
    C = Corpus()
    idx = shards.ShardIndex()
    norm_w = idx.get("norm.weight").float().cuda()
    W = idx.get("head.weight").float().cuda()                     # fp32, as ParallelHead keeps it
    H, PM = stream_files(C.T)
    lp = mm(D / "teacher" / "top32_logprob.npy", np.float32, (C.T, TOPK_LOGITS))
    ti = mm(D / "teacher" / "top32_ids.npy", np.int32, (C.T, TOPK_LOGITS))
    lse = mm(D / "teacher" / "lse.npy", np.float32, (C.T,))
    nll = mm(D / "teacher" / "nll_next.npy", np.float32, (C.T,))
    if S1:
        from ops.lib.tok import Tok
        tk = Tok(env.SRC)
        for name, i in SPECIAL_IDS.items():
            assert tk.convert_tokens_to_ids(name) == i, (name, i)
        sp_ids = torch.tensor(list(SPECIAL_IDS.values()), device="cuda")
        sp = mm(D / "teacher" / "special_logprob.npy", np.float32, (C.T, len(SPECIAL_IDS)))
        ent = mm(D / "teacher" / "entropy.npy", np.float32, (C.T,))
        (D / "teacher" / "special_ids.json").write_text(json.dumps(SPECIAL_IDS, ensure_ascii=False))
    led = env.Ledger(LEDGER)
    eps = CFG["norm_eps"]
    for r in range(len(C.rows)):
        u = f"head/r{r}"
        if led.done(u):
            continue
        s = C.sl(r)
        for c0 in range(s.start, s.stop, 1024):
            c1 = min(s.stop, c0 + 1024)
            x = torch.from_numpy(np.ascontiguousarray(H[c0:c1])).cuda().view(torch.bfloat16)
            pm = torch.from_numpy(np.ascontiguousarray(PM[c0:c1])).cuda()
            h = torch.sum(pm.unsqueeze(-1) * x.float(), dim=1).to(torch.bfloat16)       # Block.hc_pre
            hf = h.float()
            hn = (norm_w * (hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps))).to(torch.bfloat16)
            logits = torch.nn.functional.linear(hn.float(), W)
            v, i, z = topk_logprobs(logits, TOPK_LOGITS)
            lp[c0:c1], ti[c0:c1], lse[c0:c1] = v.cpu().numpy(), i.cpu().numpy(), z.cpu().numpy()
            nxt = np.full(c1 - c0, -1, np.int64)
            m = min(c1, s.stop - 1) - c0
            nxt[:m] = C.tokens[c0 + 1:c0 + 1 + m]
            have = torch.from_numpy(nxt >= 0).cuda()
            tgt = torch.from_numpy(np.maximum(nxt, 0)).cuda()
            nl = z - logits.gather(1, tgt[:, None])[:, 0]
            nll[c0:c1] = torch.where(have, nl, torch.full_like(nl, float("nan"))).cpu().numpy()
            if S1:
                sp[c0:c1] = (logits[:, sp_ids] - z[:, None]).cpu().numpy()
                lpf = logits - z[:, None]
                ent[c0:c1] = (-(lpf.exp() * lpf).sum(-1)).cpu().numpy()
                del lpf
        for f in (lp, ti, lse, nll) + ((sp, ent) if S1 else ()):
            f.flush()
        led.finish(u)
    led.finish("head", tokens=C.T)


# ----------------------------------------------------------------------------- orchestration
def units(a) -> list[tuple[str, list[str], bool]]:
    """(ledger key, argv, uses_gpu)."""
    u = [("hash", ["unit", "hash"], False)]
    u += [(f"engram/L{L}/scales", ["unit", "engram", "--layer", str(L)], False) for L in ENGRAM_LAYERS]
    u += [("embed", ["unit", "embed"], True)]
    u += [(f"layer/L{L}", ["unit", "layer", "--layer", str(L)], True) for L in range(N_LAYERS)]
    u += [("head", ["unit", "head"], True)]
    return u


def run(a):
    env.assert_no_gpu_server(STAGE)
    if not (CORPUS / "manifest.json").exists():
        raise SystemExit("no s02 corpus (manifest.json missing)")
    common = ["--kernels", a.kernels, "--engram-dir", a.engram_dir, "--ckpt-rows", str(a.ckpt_rows),
              "--token-chunk", str(a.token_chunk), "--taps", a.taps]
    for key, argv, gpu in units(a):
        led = env.Ledger(LEDGER)
        if led.done(key):
            continue
        if key.startswith("layer/") and a.fetch_shards:
            fetch_shard(int(key.split("L")[-1]))
        env.log(f"start {key}", STAGE)
        t0 = time.time()
        rc = subprocess.run([sys.executable, __file__, *argv, *common]).returncode
        if gpu:
            env.reclaim(STAGE, expect_gib=a.min_avail_gib)
        if rc != 0:
            raise SystemExit(f"{key} failed rc={rc}; fix and re-run `run` (it resumes)")
        env.log(f"done {key} in {time.time() - t0:.0f}s", STAGE)
        if key.startswith("layer/") and a.drop_shards:
            p = env.SRC / f"model-{int(key.split('L')[-1]) + 3:05d}-of-00048.safetensors"
            p.unlink(missing_ok=True)          # inside this project's own download; re-fetchable
    env.log("s03 complete", STAGE)


def fetch_shard(L: int):
    name = f"model-{L + 3:05d}-of-00048.safetensors"
    if (env.SRC / name).exists():
        return
    from huggingface_hub import hf_hub_download
    hf_hub_download("deepseek-ai/DeepSeek-V4.1-Flash-1017", name, revision=env.REVISION, local_dir=env.SRC)


def status(a):
    led = env.Ledger(LEDGER)
    for key, _, _ in units(a):
        print(f"{'done' if led.done(key) else '----'}  {key}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "status", "unit"])
    ap.add_argument("unit", nargs="?", choices=["hash", "engram", "embed", "layer", "head"])
    ap.add_argument("--layer", type=int)
    ap.add_argument("--kernels", choices=["tilelang", "torch"], default="tilelang")
    ap.add_argument("--engram-dir", default=str(env.SRC), help="directory holding shards 47/48")
    ap.add_argument("--ckpt-rows", type=int, default=8)
    ap.add_argument("--token-chunk", type=int, default=8192)
    ap.add_argument("--taps", choices=["none", "heldout", "all"], default="heldout",
                    help="DSpark target-layer taps (mean over hc copies at layers 37-39) for s11")
    ap.add_argument("--min-avail-gib", type=float, default=100.0, help="reclaim must restore at least this")
    ap.add_argument("--fetch-shards", action="store_true")
    ap.add_argument("--drop-shards", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        return run(a)
    if a.cmd == "status":
        return status(a)
    {"hash": unit_hash, "engram": unit_engram, "embed": unit_embed, "layer": unit_layer, "head": unit_head}[a.unit](a)


if __name__ == "__main__":
    main()
