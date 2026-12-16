#!/usr/bin/env python3
"""gguf_validate, kl part (FP-9). Gate text REGISTERED in docs/SPRINT_LOG.md 2026-12-07 tick 177, before any data.

  rows                 print the fixed row set: per panel (dsml50k full_a full_b full_d full_e old_confirm) the two
                       lowest-numbered rows that have the engine control metrics $W/lever2/ab/<panel>/U312g/metrics
                       (S10 L1 held-out text rows, image rows already excluded there) = 12 rows
  kl GGUF CTRL         (GPU lane job, inside gpuq) score the 12 rows teacher-forced with the patched fork
                       (ops/gguf/gguf_score, CUDA ngl 99, n_ctx 16384) -> $W/gguf/validate/<panel>/GGUF/metrics/rNNNNN.npz
                       kl32 / top1 / nll per position exactly as ops/s5/s5_g3.py score_row (same teacher top-32 cache)
  report CTRL OUT      the gate vs the engine arm CTRL (default U312g) on the identical scored positions
                       (metrics.load_arm: scored = valid & next token is text)
Gate: G1 mean kl32(GGUF) - mean kl32(CTRL) <= 0.03 (pooled over the 12 rows' scored positions);
      G2 teacher top-1 agreement(GGUF) >= agreement(CTRL) - 0.01;
      G3 every scored value finite, every row present, written positions == n-1.
Reported only: paired row-cluster bootstrap CI of the kl32 difference, per-panel differences, GGUF-vs-CTRL argmax
agreement, wall time / prefill tok/s.
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.lib import env, metrics, stats  # noqa: E402

W = env.WORK
VOCAB = 129280
# 1214 SHIP: V41_GGUF_VAL_PANELS (comma list), V41_GGUF_VAL_AB (engine control metrics root: <AB>/<panel>/<CTRL>/metrics,
# e.g. the G-KL s5_g3 V41_G3_OUT root), V41_ENGRAM_DIR (row files); defaults = the 1017 gate.
PANELS = os.environ.get("V41_GGUF_VAL_PANELS", "dsml50k,full_a,full_b,full_d,full_e,old_confirm").split(",")
AB = Path(os.environ.get("V41_GGUF_VAL_AB", str(W / "lever2" / "ab")))
OUTR = W / "gguf" / "validate"
ENGRAM = os.environ.get("V41_ENGRAM_DIR", str(W / "engram_rows"))
# 1214 SHIP: V41_GGUF_VAL_ROWS = explicit comma list of row ids, used for every panel instead of "the two lowest rows
# with control metrics" (1214: one panel x1214, the G-KL rows the engine control scored; default = the 1017 rule).
ROWS = [int(x) for x in os.environ.get("V41_GGUF_VAL_ROWS", "").split(",") if x.strip()]
BIN = REPO / "llamacpp" / "fork-pub" / "build-validate" / "bin" / "gguf_score"
KL_MAX, TOP1_MAX = 0.03, 0.01


def paths(panel):
    corp = W / "corpus" if panel == "old_confirm" else W / "s1" / f"corpus_{panel}"
    s03 = W / "s03" if panel == "old_confirm" else W / "s1" / f"s03_{panel}"
    return corp, s03


def row_set(ctrl="U312g"):
    out = []
    for p in PANELS:
        if ROWS:
            out += [(p, r) for r in ROWS]
            continue
        rs = sorted(int(f.stem[1:]) for f in (AB / p / ctrl / "metrics").glob("r*.npz"))
        out += [(p, r) for r in rs[:2]]
    return out


def score_row(gguf, panel, r, C, out):
    corp, s03 = paths(panel)
    row = C["rows"][r]
    g = slice(row["offset"], row["offset"] + row["length"])
    tok = np.asarray(C["tokens"][g]).astype(np.int64)
    n = tok.size
    tmp = out.parent.parent / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    tf = tmp / f"r{r:05d}.tokens.txt"
    tf.write_text(" ".join(str(int(t)) for t in tok))
    fifo = tmp / f"r{r:05d}.fifo"
    fifo.unlink(missing_ok=True)
    os.mkfifo(fifo)
    t_lp = np.load(s03 / "teacher" / "top32_logprob.npy", mmap_mode="r")
    t_id = np.load(s03 / "teacher" / "top32_ids.npy", mmap_mode="r")
    kl = np.full(n, np.nan, np.float32); top1 = np.full(n, -1, np.int32); nll = np.full(n, np.nan, np.float32)
    err, got = [], [0]

    def reader():
        try:
            with open(fifo, "rb") as f:
                i = 0
                while i < n - 1:
                    m = min(128, n - 1 - i)
                    buf = f.read(m * VOCAB * 4)
                    if len(buf) != m * VOCAB * 4:
                        raise IOError(f"short read at position {i}: {len(buf)} B")
                    lg = np.frombuffer(buf, np.float32).reshape(m, VOCAB).astype(np.float64)
                    mx = lg.max(1, keepdims=True)
                    lse = (mx[:, 0] + np.log(np.exp(lg - mx).sum(1)))
                    sl = np.take_along_axis(lg, np.asarray(t_id[g.start + i:g.start + i + m]).astype(np.int64), 1) - lse[:, None]
                    tl = np.asarray(t_lp[g.start + i:g.start + i + m], np.float64)
                    kl[i:i + m] = (np.exp(tl) * (tl - sl)).sum(1)
                    top1[i:i + m] = lg.argmax(1)
                    nll[i:i + m] = lse - lg[np.arange(m), tok[i + 1:i + 1 + m]]
                    i += m
                got[0] = i
        except Exception as e:  # noqa: BLE001
            err.append(repr(e))

    th = threading.Thread(target=reader); th.start()
    t0 = time.time()
    with open(tmp / f"r{r:05d}.log", "w") as lf:
        p = subprocess.Popen([str(BIN), gguf, str(tf), str(fifo), "99", "16384"], stdout=lf, stderr=subprocess.STDOUT,
                             env=dict(os.environ, LLAMA_ENGRAM_ROWFILE_DIR=ENGRAM))
        p.wait()
    if p.returncode != 0 and th.is_alive():
        with open(fifo, "wb"):
            pass
    th.join()
    fifo.unlink(missing_ok=True); tf.unlink(missing_ok=True)
    if p.returncode != 0 or err or got[0] != n - 1:
        raise SystemExit(f"GGUF {panel} r{r}: rc {p.returncode}, {err}, positions {got[0]}/{n - 1} (log {tmp})")
    dt = time.time() - t0
    np.savez(out, kl32=kl, top1=top1, nll=nll, wall_s=np.float64(dt))
    print(f"[gguf-validate] {panel} r{r}: {n} tokens in {dt:.0f}s ({n / dt:.0f} tok/s incl. load), "
          f"mean kl32 {np.nanmean(kl[:-1]):.4f}", flush=True)


def cmd_kl(gguf):
    for panel, r in row_set():
        corp, _ = paths(panel)
        md = OUTR / panel / "GGUF" / "metrics"
        md.mkdir(parents=True, exist_ok=True)
        out = md / f"r{r:05d}.npz"
        if out.exists():
            continue
        score_row(gguf, panel, r, metrics.corpus(corp), out)
    (OUTR / "provenance.json").write_text(json.dumps({"gguf": gguf, "bin": str(BIN), "ts": env.now()}, indent=1))


def cmd_report(ctrl, outp):
    G, Cc, rowid, panel_of = [], [], [], []
    for panel in PANELS:
        rs = [r for p, r in row_set(ctrl) if p == panel]
        corp, s03 = paths(panel)
        C, T = metrics.corpus(corp), metrics.teacher(s03)
        a = metrics.load_arm(OUTR / panel, "GGUF", rs, C, T)      # raises on missing rows / non-finite scored values
        b = metrics.load_arm(AB / panel, ctrl, rs, C, T)
        assert np.array_equal(a["row"], b["row"]) and np.array_equal(a["pos"], b["pos"])
        G.append(a); Cc.append(b); panel_of += [panel] * len(rs)
    cat = lambda L, k: np.concatenate([x[k] for x in L])  # noqa: E731
    kg, kc = cat(G, "kl32"), cat(Cc, "kl32")
    ag, ac = cat(G, "agree").astype(np.float64), cat(Cc, "agree").astype(np.float64)
    rows = np.concatenate([np.char.add(np.full(len(x["row"]), str(i)), x["row"].astype(str)) for i, x in enumerate(G)])
    d = kg - kc
    res = {"ts": env.now(), "ctrl": ctrl, "n_rows": len(panel_of), "n_tokens": int(kg.size),
           "G1": {"kl32_gguf": float(kg.mean()), "kl32_ctrl": float(kc.mean()), "diff": float(d.mean()), "max": KL_MAX,
                  "pass": bool(d.mean() <= KL_MAX)},
           "G2": {"top1_gguf": float(ag.mean()), "top1_ctrl": float(ac.mean()), "max_drop": TOP1_MAX,
                  "pass": bool(ag.mean() >= ac.mean() - TOP1_MAX)},
           "G3": {"pass": True},
           "reported": {"diff_ci": stats.cluster_bootstrap_mean(d, rows, n_draws=10000, seed=0),
                        "per_panel": {p: float((x["kl32"] - y["kl32"]).mean()) for p, x, y in zip(PANELS, G, Cc)}}}
    res["verdict"] = "PASS" if all(res[k]["pass"] for k in ("G1", "G2", "G3")) else "FAIL"
    Path(outp).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, default=float))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "rows":
        print(" ".join(f"{p}:{r}" for p, r in row_set()))
    elif c == "kl":
        cmd_kl(sys.argv[2])
    elif c == "report":
        cmd_report(sys.argv[2] if len(sys.argv) > 2 else "U312g", sys.argv[3] if len(sys.argv) > 3 else str(OUTR / "verdict.json"))
    else:
        raise SystemExit(__doc__)
