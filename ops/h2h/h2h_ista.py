#!/usr/bin/env python3
"""H2H-ISTA + H2H-COV (REGISTERED docs/SPRINT_LOG.md 2026-12-07 13:53 + AMENDMENT 13:58, before any H2H data; the
implementation note of the same day lists the operational choices below). Reported comparisons, not gates.

Arms: (a) U312g CUDA engine = cached control rows ($W/lever2/ab/<panel>/U312g, coverage $W/coverage/score/<tag>/U312g);
      (b) U312 GGUF via the fork = the gguf_validate kl rows ($W/gguf/validate/<panel>/GGUF), reused, not re-scored;
      (c) ISTA Coder IQ2_XXS via upstream llama.cpp b11870 (first release tag >= b11870), -ngl 99, n_ctx 16384,
          n_batch = n_ubatch = 512 (= (b)), Engram from ISTA's own shard 6.
Scoring per row = ops/gguf/gguf_score.cpp + ops/gguf/validate.py score_row (kl32 / top1 / nll vs the cached teacher
top-32), through ops/h2h/gguf_score_multi.cpp: one model load, a fresh llama_context per row.

  prep            CPU (after the download): shard check (+ sha256 vs the HF etag), Engram plans, row store extract +
                  verify (ops/h2h/ista_engram.py)                                   -> $H/prep.json
  score           GPU lane (inside gpuq): per batch (12 rows, cov_a..cov_d) fill the /dev/shm sparse shard 6, score
                  the batch, guards: MemAvailable, unplanned Engram page faults; then row 1 is re-scored (repeatability)
  bench           GPU lane: llama-bench pp512 / tg128, 3 reps, (b) fork on the U312 GGUF and (c) upstream on ISTA
  report          CPU: paired (b-c), (a-c) kl32 + top-1, row-cluster bootstrap (10,000, seed 1207), per panel; COV k
                  per subdomain + d = k_ISTA - k_U312g, doc bootstrap (10,000, seed 1207), families, overall
  selftest        report statistics on synthetic data
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "ops" / "coverage"))
from ops.lib import env, metrics, stats  # noqa: E402

W = env.WORK
H = W / "h2h" / "ista"
SG = Path("/media/patrickd/Seagate Portable Drive/v41_h2h/ista_coder")
STEM = "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS"
SHARDS = [SG / "IQ2_XXS" / f"{STEM}-{i:05d}-of-00006.gguf" for i in range(1, 6)]
ENGRAM = SG / "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
SHM = Path("/dev/shm/v41_h2h_ista")
UP = REPO / "llamacpp" / "upstream-h2h"
UPB = UP / "build-h2h" / "bin"
FORKB = REPO / "llamacpp" / "fork-pub" / "build-validate" / "bin"
U312_GGUF = W / "gguf" / "full" / "DeepSeek-V4.1-Flash-1017-U312-GPTQ.gguf"
VOCAB = 129280
N_CTX = 16384
SEED, DRAWS = 1207, 10_000
PRIMARY = ["code:Rust", "hdl:Verilog", "hdl:VHDL"]
MEM_GUARD_GIB = 6.0


def batches() -> dict:
    """batch name -> [(out_root, panel_or_tag, row)] in scoring order; the 12 registered rows first."""
    from ops.gguf import validate
    import report as CR
    out = {"rows12": [(H / "rows" / p, p, r) for p, r in validate.row_set()]}
    P = json.load(open(W / "coverage" / "panel_report.json"))
    for ch in P["chunks"]:
        out[ch["tag"]] = [(H / "cov" / ch["tag"], ch["tag"], r) for r in CR.rows_for(ch["tag"])]
    return out


def corpus_teacher(panel: str):
    if panel.startswith("cov_"):
        return W / "coverage" / f"corpus_{panel}", W / "s1" / f"s03_{panel}"
    from ops.gguf import validate
    return validate.paths(panel)


def log(msg):
    print(f"[h2h-ista] {env.now()} {msg}", flush=True)


# ----------------------------------------------------------------------------------------------------------- prep
def cmd_prep():
    E = [sys.executable, "-I", str(REPO / "ops" / "h2h" / "ista_engram.py")]
    missing = [str(p) for p in SHARDS + [ENGRAM] if not p.exists()]
    if missing:
        raise SystemExit(f"STOP: shards missing {missing}")
    inc = list((SG / ".cache").rglob("*.incomplete"))
    if inc:
        raise SystemExit(f"STOP: incomplete downloads {inc}")
    sizes = {p.name: p.stat().st_size for p in SHARDS + [ENGRAM]}
    shas = {}
    for p in SHARDS:                               # HF LFS etag = sha256 of the file; 72 GB sequential read, ~16 min
        md = SG / ".cache" / "huggingface" / "download" / "IQ2_XXS" / (p.name + ".metadata")
        et = md.read_text().split()[1] if md.exists() else ""
        if len(et) != 64:
            shas[p.name] = {"etag": et, "checked": False}; continue
        import hashlib
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(64 << 20), b""):
                h.update(b)
        shas[p.name] = {"etag": et, "sha256": h.hexdigest(), "checked": True, "ok": h.hexdigest() == et}
        log(f"sha256 {p.name}: {'OK' if h.hexdigest() == et else 'MISMATCH'}")
        if h.hexdigest() != et:
            raise SystemExit(f"STOP: sha256 mismatch {p.name}")
    eng = H / "engram"; eng.mkdir(parents=True, exist_ok=True)
    plans = []
    for name, rows in batches().items():
        pl = eng / f"plan_{name}.npz"
        if not pl.exists():
            subprocess.run(E + ["plan", str(pl), str(SHARDS[0]), str(ENGRAM)] + [f"{p}:{r}" for _, p, r in rows], check=True)
        plans.append(str(pl))
    subprocess.run(E + ["extract", str(eng / "store"), str(ENGRAM)] + plans, check=True)
    subprocess.run(E + ["verify", str(eng / "store"), str(ENGRAM), "200"], check=True)
    env.atomic_json(H / "prep.json", {"ts": env.now(), "sizes": sizes, "sha256": shas, "plans": plans,
                                      "kept_experts": str(SG / "expert-selection" / f"{STEM}.kept-experts.json")})
    log("prep done")


# ---------------------------------------------------------------------------------------------------------- score
class Scorer:
    """one gguf_score_multi process (model loaded once); rows go in over stdin, logits come back over a FIFO."""

    def __init__(self, model: Path, logf: Path):
        self.lf = open(logf, "a")
        self.p = subprocess.Popen([str(UPB / "gguf_score_multi"), str(model), "99", str(N_CTX)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.lf, text=True, bufsize=1)
        line = self.p.stdout.readline().split()
        if not line or line[0] != "READY" or int(line[1]) != VOCAB:
            raise SystemExit(f"STOP: scorer did not load (got {line}); see {logf}")

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            try:
                self.p.wait(120)
            except subprocess.TimeoutExpired:
                self.p.kill()
        self.lf.close()


def score_row(sc: Scorer, panel: str, r: int, out: Path, guard) -> None:
    """validate.score_row's arithmetic on the persistent scorer"""
    corp, s03 = corpus_teacher(panel)
    C = metrics.corpus(corp)
    row = C["rows"][r]
    g = slice(row["offset"], row["offset"] + row["length"])
    tok = np.asarray(C["tokens"][g]).astype(np.int64)
    n = tok.size
    tmp = H / "tmp"; tmp.mkdir(parents=True, exist_ok=True)
    tf = tmp / f"{panel}_r{r:05d}.tokens.txt"
    tf.write_text(" ".join(str(int(t)) for t in tok))
    fifo = tmp / f"{panel}_r{r:05d}.fifo"
    fifo.unlink(missing_ok=True); os.mkfifo(fifo)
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
    sc.p.stdin.write(f"{tf} {fifo}\n"); sc.p.stdin.flush()
    resp = [None]
    rt = threading.Thread(target=lambda: resp.__setitem__(0, sc.p.stdout.readline().strip())); rt.start()
    while rt.is_alive():
        why = guard()
        if why:
            sc.p.kill(); err.append(f"GUARD: {why}")
            break
        time.sleep(1)
    rt.join(30)
    if th.is_alive():                                  # the scorer died before opening/finishing the FIFO
        try:
            with open(fifo, "wb"):
                pass
        except OSError:
            pass
    th.join(60)
    fifo.unlink(missing_ok=True); tf.unlink(missing_ok=True)
    if err or not resp[0] or not resp[0].startswith("OK") or got[0] != n - 1:
        raise SystemExit(f"STOP: ISTA {panel} r{r}: {resp[0]}, {err}, positions {got[0]}/{n - 1}")
    dt = time.time() - t0
    np.savez(out, kl32=kl, top1=top1, nll=nll, wall_s=np.float64(dt))
    log(f"{panel} r{r}: {n} tokens in {dt:.0f}s ({n / dt:.0f} tok/s), mean kl32 {np.nanmean(kl[:-1]):.4f}")


def shm_blocks(p: Path) -> int:
    return os.stat(p).st_blocks * 512 // 4096 if p.exists() else 0


def setup_links() -> Path:
    d = SHM / "IQ2_XXS"
    d.mkdir(parents=True, exist_ok=True)
    for s in SHARDS:
        ln = d / s.name
        if not ln.is_symlink():
            ln.unlink(missing_ok=True); ln.symlink_to(s)
    return d / f"{STEM}-00006-of-00006.gguf"


def cmd_score():
    if not (H / "prep.json").exists():
        raise SystemExit("STOP: prep not done")
    E = [sys.executable, "-I", str(REPO / "ops" / "h2h" / "ista_engram.py")]
    sparse = setup_links()
    model = SHM / "IQ2_XXS" / SHARDS[0].name
    B = batches()
    todo = {k: [x for x in v if not (x[0] / "ISTA" / "metrics" / f"r{x[2]:05d}.npz").exists()] for k, v in B.items()}
    sc = None
    unplanned = {}
    try:
        for name, rows in todo.items():
            if not rows:
                continue
            subprocess.run(E + ["fill", str(sparse), str(H / "engram" / "store"), str(H / "engram" / f"plan_{name}.npz")], check=True)
            base = shm_blocks(sparse)
            limit = base + max(1000, base // 100)

            def guard():
                a = env.mem_available_gib()
                if a < MEM_GUARD_GIB:
                    return f"MemAvailable {a:.1f} GiB < {MEM_GUARD_GIB}"
                if shm_blocks(sparse) > limit:
                    return f"unplanned Engram pages: {shm_blocks(sparse) - base} > 1% of {base} (row plan wrong?)"
                return None
            if sc is None:
                t0 = time.time()
                sc = Scorer(model, H / "scorer.log")
                log(f"model loaded in {time.time() - t0:.0f}s (MemAvailable {env.mem_available_gib():.1f} GiB)")
            log(f"batch {name}: {len(rows)} rows, shm pages {base}")
            for root, panel, r in rows:
                md = root / "ISTA" / "metrics"; md.mkdir(parents=True, exist_ok=True)
                score_row(sc, panel, r, md / f"r{r:05d}.npz", guard)
            unplanned[name] = shm_blocks(sparse) - base
            log(f"batch {name} done; unplanned Engram pages faulted in: {unplanned[name]}")
        # repeatability (reported): the first registered row again, after every other row, on the same process
        root, panel, r = B["rows12"][0]
        rep = H / "repeat" / f"r{r:05d}.npz"
        if not rep.exists():
            subprocess.run(E + ["fill", str(sparse), str(H / "engram" / "store"), str(H / "engram" / "plan_rows12.npz")], check=True)
            if sc is None:
                sc = Scorer(model, H / "scorer.log")
            rep.parent.mkdir(parents=True, exist_ok=True)
            score_row(sc, panel, r, rep, lambda: None)
    finally:
        if sc is not None:
            sc.close()
    a, b = np.load(root / "ISTA" / "metrics" / f"r{r:05d}.npz"), np.load(rep)
    rp = {"row": f"{panel}:{r}", "kl32_max_abs_diff": float(np.nanmax(np.abs(a["kl32"] - b["kl32"]))),
          "top1_equal": bool(np.array_equal(a["top1"], b["top1"]))}
    old = json.load(open(H / "score.json")) if (H / "score.json").exists() else {}
    env.atomic_json(H / "score.json", {"ts": env.now(), "repeat": rp, "unplanned_pages": {**old.get("unplanned_pages", {}), **unplanned},
                                       "upstream": subprocess.run(["git", "-C", str(UP), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()})
    log(f"score done; repeat {rp}")


def cmd_bench():
    """llama-bench pp512 / tg128, 3 reps. (b) fork on the U312 GGUF FIRST, with /dev/shm empty (97.6 GiB on the GPU);
    then (c) upstream on ISTA through the shm link dir (sparse shard 6 holds the 12-row plan; bench tokens are random,
    so their Engram rows read as zero pages: ISTA's timing excludes Engram I/O)."""
    out = H / "bench"; out.mkdir(parents=True, exist_ok=True)
    E = [sys.executable, "-I", str(REPO / "ops" / "h2h" / "ista_engram.py")]

    def run(name, cmd, e):
        f = out / f"{name}.json"
        if f.exists():
            return
        t0 = time.time()
        r = subprocess.run(cmd + ["-ngl", "99", "-p", "512", "-n", "128", "-r", "3", "-o", "json"], env=e,
                           capture_output=True, text=True)
        (out / f"{name}.stderr.log").write_text(r.stderr)
        if r.returncode != 0:
            raise SystemExit(f"STOP: llama-bench {name} rc {r.returncode} (see {out}/{name}.stderr.log)")
        env.atomic_json(f, {"cmd": cmd, "wall_s": round(time.time() - t0), "results": json.loads(r.stdout)})
        log(f"bench {name} done in {time.time() - t0:.0f}s")
    cleanup_shm()
    if U312_GGUF.exists() and (FORKB / "llama-bench").exists():
        run("U312_gguf", [str(FORKB / "llama-bench"), "-m", str(U312_GGUF)],
            dict(os.environ, LLAMA_ENGRAM_ROWFILE_DIR=str(W / "engram_rows")))
    else:
        log("bench (b) skipped: no U312 GGUF or no fork llama-bench")
    if not (out / "ISTA.json").exists():
        sparse = setup_links()
        subprocess.run(E + ["fill", str(sparse), str(H / "engram" / "store"), str(H / "engram" / "plan_rows12.npz")], check=True)
        try:
            run("ISTA", [str(UPB / "llama-bench"), "-m", str(SHM / "IQ2_XXS" / SHARDS[0].name), "-lm", "none", "-lzm", "on"], dict(os.environ))
        finally:
            cleanup_shm()


def cleanup_shm():
    shutil.rmtree(SHM, ignore_errors=True)


# --------------------------------------------------------------------------------------------------------- report
def paired(x: np.ndarray, y: np.ndarray, cl: np.ndarray) -> dict:
    d = stats.cluster_bootstrap_mean(x - y, cl, n_draws=DRAWS, seed=SEED)
    return {"diff": d["mean"], "lo": d["lo"], "hi": d["hi"], "excludes_zero": bool(d["hi"] < 0 or d["lo"] > 0)}


def rows_part() -> dict:
    from ops.gguf import validate
    arms = {"a_U312g_engine": (W / "lever2" / "ab", "U312g"), "b_U312_gguf": (W / "gguf" / "validate", "GGUF"),
            "c_ISTA": (H / "rows", "ISTA")}
    per = {k: [] for k in arms}; cl = []; panel_of = []
    avail = {k: True for k in arms}
    for p in validate.PANELS:
        rs = [r for q, r in validate.row_set() if q == p]
        corp, s03 = validate.paths(p)
        C, T = metrics.corpus(corp), metrics.teacher(s03)
        for k, (root, arm) in arms.items():
            try:
                per[k].append(metrics.load_arm(root / p, arm, rs, C, T))
            except (FileNotFoundError, ValueError) as e:
                avail[k] = False; per[k].append(None); log(f"rows: arm {k} panel {p} unavailable: {e}")
        ref = per["c_ISTA"][-1] or per["a_U312g_engine"][-1]
        cl.append(np.char.add(f"{p}:", ref["row"].astype(str))); panel_of.append(np.full(ref["row"].size, p))
    cl = np.concatenate(cl); panel_of = np.concatenate(panel_of)
    cat = {k: ({m: np.concatenate([x[m] for x in v]) for m in ("kl32", "agree", "row", "pos")} if avail[k] else None) for k, v in per.items()}
    for k in cat:
        if cat[k] is not None and cat["c_ISTA"] is not None:
            assert np.array_equal(cat[k]["pos"], cat["c_ISTA"]["pos"]) and np.array_equal(cat[k]["row"], cat["c_ISTA"]["row"])
    res = {"n_tokens": int(cl.size), "n_rows": int(np.unique(cl).size), "available": avail, "means": {}, "paired": {}}
    for k, v in cat.items():
        if v is not None:
            res["means"][k] = {"kl32": float(v["kl32"].mean()), "top1": float(v["agree"].mean()),
                               "per_panel": {p: {"kl32": float(v["kl32"][panel_of == p].mean()), "top1": float(v["agree"][panel_of == p].mean())}
                                             for p in validate.PANELS}}
    c = cat["c_ISTA"]
    for k in ("b_U312_gguf", "a_U312g_engine"):
        v = cat[k]
        if v is None or c is None:
            res["paired"][f"{k}-c"] = "VOID (arm missing)"; continue
        o = {"overall": {"kl32": paired(v["kl32"], c["kl32"], cl),
                         "top1": paired(v["agree"].astype(np.float64), c["agree"].astype(np.float64), cl),
                         "top1_mcnemar": stats.mcnemar(v["agree"], c["agree"])}, "per_panel": {}}
        for p in validate.PANELS:
            s = panel_of == p
            o["per_panel"][p] = {"kl32": paired(v["kl32"][s], c["kl32"][s], cl[s]),
                                 "top1": paired(v["agree"][s].astype(np.float64), c["agree"][s].astype(np.float64), cl[s])}
        res["paired"][f"{k}-c"] = o
    return res


def family(sub: str) -> str:
    return sub.split(":")[0] if sub.split(":")[0] in ("code", "hdl", "lang") else "others"


def doc_sums(arm_root_fn, arm: str) -> dict:
    """subdomain -> [(ks, kn) per doc] using ops/coverage/report.py's exact accounting"""
    import report as CR
    P = json.load(open(W / "coverage" / "panel_report.json"))
    out = {}
    orig = CR.score_root
    CR.score_root = arm_root_fn
    try:
        for ch in P["chunks"]:
            tag = ch["tag"]
            C = metrics.corpus(CR.corp(tag)); tok_doc, docs = CR.doc_table(C)
            if not CR.teacher_ok(tag):
                continue
            ks, kn = CR.doc_kl(tag, arm, C, docs, tok_doc, CR.rows_for(tag))
            for i, d in enumerate(docs):
                out.setdefault(d["sub"], []).append((f"{tag}:{i}", ks[i], kn[i]))
    finally:
        CR.score_root = orig
    return out


def cov_part() -> dict:
    import report as CR
    U = doc_sums(CR.score_root, "U312g")
    I = doc_sums(lambda tag: H / "cov" / tag, "ISTA")
    mI = json.load(open(W / "coverage" / "m_ista.json")) if (W / "coverage" / "m_ista.json").exists() else {}
    rng = np.random.default_rng(SEED)
    subs = {}
    for s in sorted(set(U) & set(I)):
        u = {d: (a, n) for d, a, n in U[s]}; i = {d: (a, n) for d, a, n in I[s]}
        ids = [d for d in u if d in i and u[d][1] > 0]
        assert all(u[d][1] == i[d][1] for d in ids), f"{s}: scored positions differ between arms"
        if not ids:
            continue
        ku = np.array([u[d][0] for d in ids]); ki = np.array([i[d][0] for d in ids]); kn = np.array([u[d][1] for d in ids])
        j = rng.integers(0, len(ids), (DRAWS, len(ids)))
        bd = (ki[j].sum(1) - ku[j].sum(1)) / kn[j].sum(1)
        subs[s] = {"family": family(s), "docs": len(ids), "n": int(kn.sum()), "k_U312g": float(ku.sum() / kn.sum()),
                   "k_ISTA": float(ki.sum() / kn.sum()), "d": float((ki.sum() - ku.sum()) / kn.sum()),
                   "lo": float(np.percentile(bd, 2.5)), "hi": float(np.percentile(bd, 97.5)),
                   "m_U312": mI.get(s, {}).get("m_U312"), "m_ISTA": mI.get(s, {}).get("m_ISTA"),
                   "_ku": ku, "_ki": ki, "_kn": kn}

    def agg(names):
        if not names:
            return None
        d = np.array([subs[s]["d"] for s in names])
        # stratified doc bootstrap: resample docs within each subdomain, then average the subdomain d's
        bs = np.zeros(DRAWS)
        for s in names:
            S = subs[s]; j = rng.integers(0, S["docs"], (DRAWS, S["docs"]))
            bs += (S["_ki"][j].sum(1) - S["_ku"][j].sum(1)) / S["_kn"][j].sum(1)
        bs /= len(names)
        return {"n_sub": len(names), "mean_d": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                "ISTA_lower": int((d < 0).sum()), "U312g_lower": int((d > 0).sum())}
    fams = {f: agg([s for s in subs if subs[s]["family"] == f]) for f in ("code", "hdl", "lang", "others")}
    res = {"n_subdomains": len(subs), "primary": {s: ({k: v for k, v in subs[s].items() if not k.startswith("_")}
                                                      if s in subs else "missing") for s in PRIMARY},
           "families": fams, "overall": agg(list(subs)),
           "subdomains": {s: {k: v for k, v in S.items() if not k.startswith("_")} for s, S in subs.items()}}
    for s in PRIMARY:
        if s in subs:
            res["primary"][s]["hypothesis_k_ISTA_gt_U312g"] = ("supported (CI excludes 0)" if subs[s]["lo"] > 0 else
                                                              "contradicted (CI excludes 0)" if subs[s]["hi"] < 0 else "not resolved (CI spans 0)")
    return res


def bench_part() -> dict:
    out = {}
    for name in ("U312_gguf", "ISTA"):
        f = H / "bench" / f"{name}.json"
        if not f.exists():
            out[name] = "missing"; continue
        R = json.load(open(f))["results"]
        out[name] = [{"test": f"pp{x['n_prompt']}" if x["n_prompt"] else f"tg{x['n_gen']}", "avg_ts": x["avg_ts"],
                      "stddev_ts": x["stddev_ts"]} for x in R]
    return out


def cmd_report():
    res = {"ts": env.now(), "registration": "SPRINT_LOG 2026-12-07 13:53 H2H-ISTA + 13:58 AMENDMENT (H2H-COV)",
           "score": json.load(open(H / "score.json")) if (H / "score.json").exists() else None,
           "rows12": rows_part(), "speed": bench_part()}
    try:
        res["coverage"] = cov_part()
    except (FileNotFoundError, ValueError, SystemExit) as e:
        res["coverage"] = f"VOID: {e}"
    env.atomic_json(H / "report.json", res)
    write_md(res)
    log(f"report -> {H / 'report.json'}, docs/h2h/H2H_ISTA.md")


def f4(x):
    return "-" if x is None else f"{x:.4f}"


def write_md(res):
    L = ["# H2H-ISTA: U312 vs ISTA-DASLab Coder (IQ2_XXS) on Thor", "",
         f"Generated {res['ts']} by `ops/h2h/h2h_ista.py report`. Registered: {res['registration']} (reported comparison, "
         "not a gate). Bias statement (registered): the panels come from our S1/S10 corpus families; ISTA was calibrated "
         "on code/agentic data. A U312 advantage here is about general-text fidelity, not a general verdict. No SWE-bench "
         "claim either way. ISTA unpruned IQ1_M (120.7 GB backbone) is not run: it does not fit Thor at -ngl 99.", "",
         "## 12 fixed rows (teacher-forced, kl32 vs the teacher top-32)", ""]
    R = res["rows12"]
    L += [f"{R['n_rows']} rows, {R['n_tokens']} scored tokens. Arms: (a) U312g CUDA engine (cached), (b) U312 GGUF via the "
          "fork (gguf_validate rows), (c) ISTA Coder via upstream llama.cpp b11870.", "",
          "| arm | mean kl32 | teacher top-1 |", "|---|---:|---:|"]
    for k, v in R["means"].items():
        L.append(f"| {k} | {v['kl32']:.4f} | {v['top1']:.4f} |")
    L += ["", "Paired differences (arm minus ISTA; negative kl32 = closer to the teacher than ISTA), 95% row-cluster "
          "bootstrap, 10,000 resamples, seed 1207:", "", "| pair | scope | d kl32 [95% CI] | d top-1 [95% CI] |", "|---|---|---|---|"]
    for pk, o in R["paired"].items():
        if isinstance(o, str):
            L.append(f"| {pk} | - | {o} | |"); continue
        L.append(f"| {pk} | overall | {o['overall']['kl32']['diff']:+.4f} [{o['overall']['kl32']['lo']:+.4f}, {o['overall']['kl32']['hi']:+.4f}] | "
                 f"{o['overall']['top1']['diff']:+.4f} [{o['overall']['top1']['lo']:+.4f}, {o['overall']['top1']['hi']:+.4f}] |")
        for p, q in o["per_panel"].items():
            L.append(f"| {pk} | {p} | {q['kl32']['diff']:+.4f} [{q['kl32']['lo']:+.4f}, {q['kl32']['hi']:+.4f}] | "
                     f"{q['top1']['diff']:+.4f} [{q['top1']['lo']:+.4f}, {q['top1']['hi']:+.4f}] |")
    L += ["", "Per-panel intervals rest on 2 rows each: read them as descriptive.", "", "## Speed (llama-bench, Thor, 3 reps)", ""]
    for name, v in res["speed"].items():
        if isinstance(v, str):
            L.append(f"- {name}: {v}")
        else:
            L.append(f"- {name}: " + ", ".join(f"{x['test']} {x['avg_ts']:.1f} +- {x['stddev_ts']:.1f} tok/s" for x in v))
    L += ["- ISTA's Engram table was served from a /dev/shm sparse copy (see implementation note); llama-bench uses random "
          "tokens, whose Engram rows read as zero pages, so ISTA's timing excludes Engram disk I/O (optimistic for ISTA). "
          "U312's GGUF reads its Engram rows from the NVMe row store (LLAMA_ENGRAM_ROWFILE_DIR).", ""]
    Cv = res["coverage"]
    L += ["## H2H-COV (coverage panel, registered amendment)", ""]
    if isinstance(Cv, str):
        L.append(Cv)
    else:
        L += [f"{Cv['n_subdomains']} subdomains with both arms scored. k = token-mean kl32; d = k_ISTA - k_U312g "
              "(positive = U312g closer to the teacher); doc-bootstrap 95% CI, 10,000 resamples, seed 1207. m = share of "
              "teacher top-6 routing weight on dropped experts (structural, from 14:00).", "",
              "**Pre-named hypothesis: k_ISTA > k_U312g on code:Rust, hdl:Verilog, hdl:VHDL.**", "",
              "| subdomain | docs | k U312g | k ISTA | d [95% CI] | m U312 | m ISTA | reading |", "|---|---:|---:|---:|---|---:|---:|---|"]
        for s, v in Cv["primary"].items():
            if isinstance(v, str):
                L.append(f"| {s} | missing | | | | | | |"); continue
            L.append(f"| {s} | {v['docs']} | {v['k_U312g']:.4f} | {v['k_ISTA']:.4f} | {v['d']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] | "
                     f"{f4(v['m_U312'])} | {f4(v['m_ISTA'])} | {v['hypothesis_k_ISTA_gt_U312g']} |")
        L += ["", "| family | subdomains | mean d [95% CI] | ISTA lower | U312g lower |", "|---|---:|---|---:|---:|"]
        for f, v in list(Cv["families"].items()) + [("overall", Cv["overall"])]:
            if v:
                L.append(f"| {f} | {v['n_sub']} | {v['mean_d']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] | {v['ISTA_lower']} | {v['U312g_lower']} |")
        L += ["", "No multiplicity claims beyond the three pre-named subdomains (registered). Each subdomain has only 4-6 "
              "docs, so per-subdomain CIs are wide; the family and overall aggregates carry the weight.", "",
              "<details><summary>All subdomains</summary>", "", "| subdomain | docs | k U312g | k ISTA | d [95% CI] |", "|---|---:|---:|---:|---|"]
        for s, v in sorted(Cv["subdomains"].items(), key=lambda kv: -kv[1]["d"]):
            L.append(f"| {s} | {v['docs']} | {v['k_U312g']:.4f} | {v['k_ISTA']:.4f} | {v['d']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] |")
        L += ["", "</details>"]
    sc = res.get("score") or {}
    L += ["", "## Checks", "", f"- ISTA scorer repeatability (first row re-scored last, same process): {sc.get('repeat')}",
          f"- Engram pages faulted outside the row plan (must be ~0): {sc.get('unplanned_pages')}",
          f"- upstream llama.cpp commit: {sc.get('upstream')}", ""]
    (REPO / "docs" / "h2h").mkdir(parents=True, exist_ok=True)
    (REPO / "docs" / "h2h" / "H2H_ISTA.md").write_text("\n".join(L))


def selftest():
    rng = np.random.default_rng(0)
    cl = np.repeat(np.arange(12), 100).astype(str)
    a = rng.random(1200); b = a + 0.1
    p = paired(a, b, cl)
    assert abs(p["diff"] + 0.1) < 1e-9 and p["hi"] < 0 and p["excludes_zero"], p
    assert family("code:Rust") == "code" and family("lang:cmn_Hani") == "lang" and family("fdc:53") == "others"
    print("[h2h-ista] selftest PASS")


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    {"prep": cmd_prep, "score": cmd_score, "bench": cmd_bench, "report": cmd_report, "selftest": selftest,
     "cleanup": cleanup_shm, "batches": lambda: print(json.dumps({k: [f"{p}:{r}" for _, p, r in v] for k, v in batches().items()}))}.get(
        c, lambda: (_ for _ in ()).throw(SystemExit(__doc__)))()
