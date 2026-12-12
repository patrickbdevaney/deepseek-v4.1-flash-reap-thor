#!/usr/bin/env python3
"""Wave B1 Gate 0 data prep (CPU). The replay (ops/lib/replay) reads Engram rows and the teacher top-32 at GLOBAL
offsets of ONE S1 stream per process (V41_S1), from $W/s1/s03_<tag>/{engram,teacher}. State on 2026-12-07:

  dsml50k full_a full_b full_d full_e cov_d   engram L1/L14 vals+scales present           -> nothing to do
  cov_a cov_b cov_c                           only engram/hash.npy (gathers dropped)      -> `engram TAG`
  old_confirm ($W/corpus + $W/s03)            $W/s03/engram is a dangling symlink (parked dir gone); a full
                                              re-gather = 4.98M tokens x 12.7 KB = 63 GB  -> `oldstream`

  oldstream   builds the mini S1 stream g0old = rows 498 and 499 of $W/corpus (the 2 old_confirm rows of the fixed
              gguf_validate set): $W/s1/corpus_g0old (tokens/types/valid sliced, rows renumbered 0/1 with src_row,
              manifest with buckets = corpus_spec.BUCKETS so bucket_id stays valid) and $W/s1/s03_g0old/teacher (every
              per-token teacher array sliced to the same tokens). Then hash + engram (L1, L14) through the UNCHANGED
              s03 units (V41_S1=g0old; Engram rows from the NVMe row store $W/engram_rows). Gate 0 maps g0old row i to
              old_confirm row 498 + i for the engine control.
  engram TAG  re-gathers the Engram rows of a coverage chunk exactly as tick 150 did for cov_d: ledger backed up to
              $W/gate0/s03_<TAG>_ledger.pre_regather.json, the engram/L*/{rows,vals,scales} keys cleared, then the s03
              unit (row-store path). Writes ~1.1 GB per chunk into $W/s1/s03_<TAG>/engram (cov_* live on the Seagate).
  status      what is missing per stream
  all         oldstream + engram cov_a cov_b cov_c (each step skips when done)

CPU only: systemd-run --user --unit=v41-g0-prep -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/levers/g0_prep.py all
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
W = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
OLD_ROWS = (498, 499)
OLD_TAG = "g0old"
STREAMS = ["dsml50k", "full_a", "full_b", "full_d", "full_e", OLD_TAG, "cov_a", "cov_b", "cov_c", "cov_d"]
ENGRAM_LAYERS = (1, 14)
ENGRAM_KEYS = [f"engram/L{L}/{n}" for L in ENGRAM_LAYERS for n in ("rows", "vals", "scales")]


def log(m):
    print(f"[g0-prep] {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {m}", flush=True)


def s03_dir(tag: str) -> Path:
    return W / "s1" / f"s03_{tag}"


def engram_ok(tag: str) -> bool:
    led = s03_dir(tag) / "s03_ledger.json"
    if not led.exists():
        return False
    d = json.load(open(led))
    return all(d.get(f"engram/L{L}/{n}", {}).get("done") for L in ENGRAM_LAYERS for n in ("vals", "scales")) and \
        all((s03_dir(tag) / "engram" / f"L{L}_{n}.npy").exists() for L in ENGRAM_LAYERS for n in ("vals", "scales"))


def s03(tag: str, *unit) -> None:
    e = dict(os.environ, V41_S1=tag)
    cmd = [sys.executable, "-I", str(REPO / "ops" / "s03_saliency.py"), "unit", *unit, "--kernels", "torch"]
    t0 = time.time()
    rc = subprocess.run(cmd, env=e, cwd=str(REPO)).returncode
    if rc:
        raise SystemExit(f"s03 {tag} {' '.join(unit)} rc={rc}")
    log(f"s03 {tag} {' '.join(unit)} done {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------- old_confirm rows -> g0old
def build_oldstream() -> None:
    from ops import corpus_spec as spec
    cdir, tdir = W / "s1" / f"corpus_{OLD_TAG}", s03_dir(OLD_TAG) / "teacher"
    src_c, src_t = W / "corpus", W / "s03" / "teacher"
    rows_all = [json.loads(l) for l in open(src_c / "rows.jsonl")]
    sel = [rows_all[r] for r in OLD_ROWS]
    idx = np.concatenate([np.arange(R["offset"], R["offset"] + R["length"]) for R in sel])
    T = int(idx.size)
    if not (cdir / "manifest.json").exists():
        tmp = cdir.with_name(cdir.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        tok = np.asarray(np.load(src_c / "tokens.npy", mmap_mode="r")[idx])
        for f in ("tokens", "types", "valid"):
            np.save(tmp / f"{f}.npy", np.asarray(np.load(src_c / f"{f}.npy", mmap_mode="r")[idx]))
        off, out = 0, []
        for i, R in enumerate(sel):
            if R.get("images") or not R.get("heldout"):
                raise SystemExit(f"old row {R['row']}: not a held-out text row")
            out.append({**{k: v for k, v in R.items() if k not in ("row", "offset")}, "row": i, "offset": off,
                        "src_row": R["row"], "src_offset": R["offset"], "src_corpus": str(src_c)})
            off += R["length"]
        with open(tmp / "rows.jsonl", "w") as f:
            for R in out:
                f.write(json.dumps(R) + "\n")
        old_man = json.load(open(src_c / "manifest.json"))
        sha = hashlib.sha256(tok.astype(np.uint32).tobytes()).hexdigest()
        man = {"buckets": list(spec.BUCKETS), "rows": len(out), "tokens_total": T,
               "tokens_valid": int(np.asarray(np.load(tmp / "valid.npy")).sum()), "max_row_len": max(R["length"] for R in out),
               "tokens_sha256": sha, "spec_hash": f"g0old-{old_man['spec_hash']}-{'-'.join(map(str, OLD_ROWS))}",
               "src_corpus": str(src_c), "src_rows": list(OLD_ROWS), "builder": "ops/levers/g0_prep.py oldstream",
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (tmp / "manifest.json").write_text(json.dumps(man, indent=1))
        os.replace(tmp, cdir)
        log(f"corpus_{OLD_TAG}: {len(out)} rows, {T} tokens")
    if not (tdir / "DONE").exists():
        tdir.mkdir(parents=True, exist_ok=True)
        n_all = np.load(src_c / "tokens.npy", mmap_mode="r").shape[0]
        for f in sorted(src_t.glob("*.npy")):
            a = np.load(f, mmap_mode="r")
            if a.shape[0] != n_all:
                raise SystemExit(f"{f}: first dim {a.shape[0]} != corpus tokens {n_all}")
            np.save(tdir / f.name, np.asarray(a[idx]))
        for f in sorted(src_t.glob("*.json")):
            shutil.copy2(f, tdir / f.name)
        (tdir / "DONE").write_text(json.dumps({"src": str(src_t), "rows": list(OLD_ROWS), "tokens": T}))
        log(f"s03_{OLD_TAG}/teacher: {len(list(tdir.glob('*.npy')))} arrays sliced")
    led = s03_dir(OLD_TAG) / "s03_ledger.json"
    if not (led.exists() and json.load(open(led)).get("hash", {}).get("done")):
        s03(OLD_TAG, "hash")
    if not engram_ok(OLD_TAG):
        for L in ENGRAM_LAYERS:
            s03(OLD_TAG, "engram", "--layer", str(L))
    check_oldstream()


def check_oldstream() -> None:
    """the sliced stream reproduces the source rows token for token, and the teacher slices match"""
    src_c, cdir = W / "corpus", W / "s1" / f"corpus_{OLD_TAG}"
    rows_all = [json.loads(l) for l in open(src_c / "rows.jsonl")]
    rows = [json.loads(l) for l in open(cdir / "rows.jsonl")]
    tok_s, tok_d = np.load(src_c / "tokens.npy", mmap_mode="r"), np.load(cdir / "tokens.npy", mmap_mode="r")
    ts, td = np.load(W / "s03" / "teacher" / "top32_logprob.npy", mmap_mode="r"), \
        np.load(s03_dir(OLD_TAG) / "teacher" / "top32_logprob.npy", mmap_mode="r")
    for R in rows:
        S = rows_all[R["src_row"]]
        a, b = slice(S["offset"], S["offset"] + S["length"]), slice(R["offset"], R["offset"] + R["length"])
        assert np.array_equal(tok_s[a], tok_d[b]) and np.array_equal(ts[a], td[b]), R["row"]
    assert engram_ok(OLD_TAG), "engram gathers missing"
    log(f"oldstream check PASS ({len(rows)} rows)")


# ----------------------------------------------------------------------------- coverage chunk engram
def regather(tag: str) -> None:
    if engram_ok(tag):
        log(f"{tag}: engram present, skip")
        return
    lp = s03_dir(tag) / "s03_ledger.json"
    d = json.load(open(lp))
    bak = W / "gate0" / f"s03_{tag}_ledger.pre_regather.json"
    if not bak.exists():
        bak.parent.mkdir(parents=True, exist_ok=True)
        bak.write_text(json.dumps(d, indent=1))
    if not d.get("hash", {}).get("done") or not (s03_dir(tag) / "engram" / "hash.npy").exists():
        raise SystemExit(f"{tag}: no finished hash unit, cannot re-gather")
    clear = [k for k in ENGRAM_KEYS if k in d]          # as tick 150 for cov_d: all engram/* keys
    for k in clear:
        d.pop(k, None)
    tmp = lp.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, lp)
    log(f"{tag}: cleared {clear} (backup {bak})")
    for L in ENGRAM_LAYERS:
        s03(tag, "engram", "--layer", str(L))
    assert engram_ok(tag), tag


def status() -> dict:
    out = {}
    for t in STREAMS:
        out[t] = {"engram": engram_ok(t), "teacher": (s03_dir(t) / "teacher" / "top32_logprob.npy").exists(),
                  "corpus": (W / "s1" / f"corpus_{t}" / "manifest.json").exists()}
    print(json.dumps(out, indent=1))
    return out


def main():
    c = sys.argv[1] if len(sys.argv) > 1 else "status"
    if c == "oldstream":
        build_oldstream()
    elif c == "engram":
        regather(sys.argv[2])
    elif c == "all":
        build_oldstream()
        for t in ("cov_a", "cov_b", "cov_c"):
            regather(t)
        st = status()
        sys.exit(0 if all(all(v.values()) for v in st.values()) else 1)
    elif c == "status":
        st = status()
        sys.exit(0 if all(all(v.values()) for v in st.values()) else 1)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
