#!/usr/bin/env python3
"""H2H-ISTA Engram row store (CPU, plus one fill step inside the H2H gpuq job).

Why: ISTA's Engram table (shard 6, 110.6 GB, ONE IQ4_NL tensor per_layer_token_embd [256, 768,022,850]) is read lazily
by upstream llama.cpp via mmap: 2 Engram layers x 24 heads = 48 rows of 144 B per token. On the Seagate (fuseblk/NTFS
HDD) a 144 B read at a random offset ran at ~6/s (measured 12-07 14:4x: 400 sorted random preads in 61.8 s while the
download was writing), so the 406,969 scored tokens (19.5M row reads) cannot be served from there, and the NVMe has no
room for 110 GB (60 GiB floor). The rows a token row needs are a pure function of its token ids, so:
  1. plan:    the hash (line-by-line port of upstream b11870 src/models/deepseek41.cpp engram_hash; teacher-forced rows
              start at position 0) -> the unique table rows of each batch of scored rows. The port equals the reference
              NgramHashState (s03 engram/hash.npy) on 14,036 tokens x 48 heads (dsml50k r0 + full_a r10), 0 mismatches,
              checked 12-07 before any H2H data.
  2. extract: ONE sequential pass over shard 6 (64 MiB preads) copies every planned row into a compact NVMe store
              (13.0M rows x 144 B = 1.9 GB) + the GGUF header bytes. CPU scope, outside the GPU lane.
  3. fill:    inside the H2H gpuq job: a SPARSE file of shard 6's exact size on /dev/shm (tmpfs) holding the header and
              exactly one batch's rows (~10 GiB of 4 KiB pages; holes read as zeros); the previous batch's pages are
              punched out first, so the mapped file never holds more than one batch. llama.cpp maps this file as
              shard 6 (link dir, README: shard 6 = the Engram file).

  plan     OUT.npz SHARD1 SHARD6 spec...        spec = <panel>:<row> (validate panels) or cov_<x>:<row>
  extract  STORE SHARD6 PLAN.npz...             union of the plans -> STORE/{rows.npy,payload.npy,header.bin,meta.json}
  verify   STORE SHARD6 N                       N random stored rows (seed 1207) re-read from SHARD6, must be equal
  fill     DST STORE PLAN.npz                   (re)fill the sparse DST with PLAN's rows (punch old pages first)
  selftest
"""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "llamacpp" / "upstream-h2h" / "gguf-py"))
from ops.lib import env, metrics  # noqa: E402

W = env.WORK
PAGE = 4096
DEAD = -1
WIN = 64 << 20


def meta(shard1: str) -> dict:
    from gguf import GGUFReader
    r = GGUFReader(shard1)
    f = lambda k: r.fields[k].contents()  # noqa: E731
    A = "deepseek41."
    m = {"layers": list(f(A + "ple.layers")), "n_gram": int(f(A + "ple.ngram_size")), "n_head": int(f(A + "ple.heads_per_ngram")),
         "mult": np.array(f(A + "ple.layer_multipliers"), np.uint64), "offs": np.array(f(A + "ple.head_offsets"), np.uint64),
         "primes": np.array(f(A + "ple.head_vocab_sizes"), np.uint64), "pad_id": int(f(A + "engram.pad_token_id")),
         "token_map": np.array(f(A + "engram.token_map"), np.int64)}
    m["n_cols"] = (m["n_gram"] - 1) * m["n_head"]
    assert m["mult"].size == len(m["layers"]) * m["n_gram"] and m["primes"].size == len(m["layers"]) * m["n_cols"]
    return m


def tensor_info(shard6: str):
    from gguf import GGUFReader
    r = GGUFReader(shard6)
    (t,) = [t for t in r.tensors if t.name == "per_layer_token_embd.weight"]
    rows = int(t.shape[1]); rb = int(t.n_bytes) // rows
    assert rb * rows == int(t.n_bytes) and len(r.tensors) == 1
    return int(t.data_offset), rb, rows, os.path.getsize(shard6)


def engram_rows(m: dict, tok: np.ndarray) -> np.ndarray:
    """all table rows read for one sequence starting at position 0 -> [n_tokens, n_modules * n_cols] int64"""
    tm = m["token_map"]
    cid = np.where((tok >= 0) & (tok < tm.size), tm[np.clip(tok, 0, tm.size - 1)], DEAD)
    pad = np.uint64(tm[m["pad_id"]])
    n, G = tok.size, m["n_gram"]
    toks = np.empty((n, G), np.uint64)
    blocked = cid == DEAD
    toks[:, 0] = np.where(blocked, pad, cid.astype(np.uint64))
    for s in range(1, G):
        c = np.full(n, DEAD, np.int64); c[s:] = cid[:-s]
        blocked = blocked | (c == DEAD)
        toks[:, s] = np.where(blocked, pad, c.astype(np.uint64))
    out = []
    with np.errstate(over="ignore"):
        for e in range(len(m["layers"])):
            mult = m["mult"][e * G:(e + 1) * G]
            P = m["primes"][e * m["n_cols"]:(e + 1) * m["n_cols"]]; O = m["offs"][e * m["n_cols"]:(e + 1) * m["n_cols"]]
            rolling = toks[:, 0] * mult[0]
            for o in range(1, G):
                rolling = rolling ^ (toks[:, o] * mult[o])
                for h in range(m["n_head"]):
                    col = (o - 1) * m["n_head"] + h
                    out.append((rolling % P[col] + O[col]).astype(np.int64))
    return np.stack(out, 1)


def row_tokens(spec: str) -> np.ndarray:
    panel, r = spec.split(":"); r = int(r)
    if panel.startswith("cov_"):
        corp = W / "coverage" / f"corpus_{panel}"
    else:
        from ops.gguf import validate
        corp = validate.paths(panel)[0]
    C = metrics.corpus(corp)
    R = C["rows"][r]
    return np.asarray(C["tokens"][R["offset"]:R["offset"] + R["length"]]).astype(np.int64)


def cmd_plan(out, shard1, shard6, specs):
    m = meta(shard1)
    off, rb, nrows, size = tensor_info(shard6)
    allr, n_tok = [], 0
    for s in specs:
        t = row_tokens(s); n_tok += t.size
        allr.append(np.unique(engram_rows(m, t)))
    rows = np.unique(np.concatenate(allr))
    assert rows.min() >= 0 and rows.max() < nrows
    a = off + rows * rb
    pages = np.unique(np.concatenate([a // PAGE, (a + rb - 1) // PAGE]))
    np.savez(out, rows=rows, n_pages=pages.size, data_offset=off, row_bytes=rb, n_rows=nrows, size=size, specs=np.array(specs))
    print(f"[ista-engram] plan {Path(out).name}: {len(specs)} rows, {n_tok} tokens -> {rows.size} table rows, "
          f"{pages.size * PAGE / 2**30:.2f} GiB sparse", flush=True)


def cmd_extract(store, shard6, plans):
    store = Path(store); store.mkdir(parents=True, exist_ok=True)
    off, rb, nrows, size = tensor_info(shard6)
    rows = np.unique(np.concatenate([np.load(p)["rows"] for p in plans]))
    prog = store / "progress.json"
    if (store / "meta.json").exists():
        print("[ista-engram] extract: store complete, skip", flush=True); return
    if not prog.exists() or json.load(open(prog)).get("n") != int(rows.size):
        np.save(store / "rows.npy", rows)
        np.lib.format.open_memmap(store / "payload.npy", "w+", np.uint8, (rows.size, rb)).flush()
        env.atomic_json(prog, {"n": int(rows.size), "next_win": 0})
    pay = np.lib.format.open_memmap(store / "payload.npy", "r+")
    start = json.load(open(prog))["next_win"]
    rows_per_win = WIN // rb
    n_win = -(-nrows // rows_per_win)
    fd = os.open(shard6, os.O_RDONLY)
    t0 = time.time()
    try:
        with open(store / "header.bin", "wb") as f:
            f.write(os.pread(fd, off, 0))
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
        for w in range(start, n_win):
            a, b = w * rows_per_win, min(nrows, (w + 1) * rows_per_win)
            i, j = np.searchsorted(rows, a), np.searchsorted(rows, b)
            if j > i:
                n = (b - a) * rb
                buf = bytearray(n); mv = memoryview(buf); done = 0
                while done < n:
                    k = os.preadv(fd, [mv[done:]], off + a * rb + done)
                    if k <= 0:
                        raise IOError(f"short read at {off + a * rb + done}")
                    done += k
                blk = np.frombuffer(buf, np.uint8).reshape(b - a, rb)
                pay[i:j] = blk[rows[i:j] - a]
            if w % 50 == 49 or w == n_win - 1:
                pay.flush(); env.atomic_json(prog, {"n": int(rows.size), "next_win": w + 1})
                print(f"[ista-engram] extract window {w + 1}/{n_win} ({time.time() - t0:.0f}s)", flush=True)
            os.posix_fadvise(fd, off + a * rb, (b - a) * rb, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    pay.flush()
    env.atomic_json(store / "meta.json", {"shard6": str(shard6), "size": size, "data_offset": off, "row_bytes": rb,
                                          "n_rows_table": nrows, "n_rows_stored": int(rows.size), "ts": env.now(),
                                          "wall_s": round(time.time() - t0)})
    print(f"[ista-engram] extract done: {rows.size} rows in {time.time() - t0:.0f}s", flush=True)


def cmd_verify(store, shard6, n):
    store = Path(store)
    M = json.load(open(store / "meta.json"))
    rows = np.load(store / "rows.npy"); pay = np.load(store / "payload.npy", mmap_mode="r")
    off, rb = M["data_offset"], M["row_bytes"]
    pick = np.sort(np.random.default_rng(1207).choice(rows.size, min(n, rows.size), replace=False))
    fd = os.open(shard6, os.O_RDONLY)
    try:
        if os.pread(fd, off, 0) != open(store / "header.bin", "rb").read():
            raise SystemExit("[ista-engram] verify FAIL: header bytes differ")
        for i in pick:
            if os.pread(fd, rb, off + int(rows[i]) * rb) != bytes(pay[i]):
                raise SystemExit(f"[ista-engram] verify FAIL: row {rows[i]} differs")
    finally:
        os.close(fd)
    print(f"[ista-engram] verify OK: header + {pick.size} random stored rows equal the source", flush=True)


def punch_all(fd: int, size: int) -> None:
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
    if libc.fallocate(fd, 0x01 | 0x02, 0, size) != 0:          # FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE
        raise OSError(ctypes.get_errno(), "fallocate punch hole")


def cmd_fill(dst, store, plan):
    store = Path(store)
    M = json.load(open(store / "meta.json")); P = np.load(plan)
    size, off, rb, nrows = M["size"], M["data_offset"], M["row_bytes"], M["n_rows_table"]
    assert int(P["size"]) == size and int(P["row_bytes"]) == rb
    rows = np.load(store / "rows.npy"); pay = np.load(store / "payload.npy", mmap_mode="r")
    want = P["rows"]
    idx = np.searchsorted(rows, want)
    if not (idx < rows.size).all() or not np.array_equal(rows[np.minimum(idx, rows.size - 1)], want):
        raise SystemExit(f"[ista-engram] fill: {plan} has rows missing from the store")
    t0 = time.time()
    fd = os.open(dst, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.ftruncate(fd, size)
        punch_all(fd, size)
        os.pwrite(fd, open(store / "header.bin", "rb").read(), 0)
    finally:
        os.close(fd)
    tab = np.memmap(dst, np.uint8, "r+", offset=off, shape=(nrows, rb))
    for s in range(0, want.size, 1 << 20):
        tab[want[s:s + (1 << 20)]] = pay[idx[s:s + (1 << 20)]]
    tab.flush()
    chk = np.random.default_rng(1207).choice(want.size, min(1000, want.size), replace=False)
    assert np.array_equal(np.asarray(tab[want[chk]]), np.asarray(pay[idx[chk]]))
    del tab
    print(f"[ista-engram] fill {Path(plan).name}: {want.size} rows in {time.time() - t0:.0f}s", flush=True)


def selftest():
    m = {"layers": [1], "n_gram": 3, "n_head": 2, "mult": np.array([3, 5, 7], np.uint64),
         "offs": np.array([0, 100, 200, 300], np.uint64), "primes": np.array([11, 13, 17, 19], np.uint64),
         "pad_id": 0, "token_map": np.array([9, 1, 2, 3], np.int64), "n_cols": 4}
    got = engram_rows(m, np.array([1, 2, 7]))

    def ref(t0, t1, t2):
        r1 = (t0 * 3) ^ (t1 * 5); r2 = r1 ^ (t2 * 7)
        return [r1 % 11, r1 % 13 + 100, r2 % 17 + 200, r2 % 19 + 300]
    # pos 0: shifts reach before the row -> pad 9; token 7 is outside the map -> DEAD -> pad, and blocks longer shifts
    exp = [ref(1, 9, 9), ref(2, 1, 9), ref(9, 9, 9)]
    assert got.tolist() == exp, (got.tolist(), exp)
    import tempfile
    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        p = Path(td) / "x"
        with open(p, "wb") as f:
            f.truncate(1 << 20); f.seek(8192); f.write(b"\1" * 4096)
        fd = os.open(p, os.O_RDWR); punch_all(fd, 1 << 20); os.close(fd)
        assert open(p, "rb").read() == bytes(1 << 20) and os.stat(p).st_blocks == 0
    print("[ista-engram] selftest PASS (hash semantics + tmpfs hole punch)")


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "plan":
        cmd_plan(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    elif c == "extract":
        cmd_extract(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif c == "verify":
        cmd_verify(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif c == "fill":
        cmd_fill(sys.argv[2], sys.argv[3], sys.argv[4])
    elif c == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)
