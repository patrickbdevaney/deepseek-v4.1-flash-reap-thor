#!/usr/bin/env python3
"""S5 G3 (registered in docs/SPRINT_LOG.md 2026-11-26 09:5x/12:0x, before any S5 build existed).

  kl NAME CKPT KEEPSET   (GPU lane job) the CUDA engine scores the S2-lite dsml50k rows teacher-forced
                         (v41_decode --score, one row per engine run, logits streamed through a FIFO so nothing
                         large touches the disk), kl32 / top-1 / NLL per position against the s1 dsml50k teacher
                         cache, exactly as replay.unit_head defines them -> $W/s5/g3/NAME/metrics/rNNNNN.npz
  report PICK BUILD_TAG  the gate:
     speed (ops/logs/fa/bench/<BUILD_TAG>_{c8k,c200k}_{ar,spec}.json, run by ops/fa/fa_arm.sh as in F-A G3):
         AR >= 24 tok/s @ 8k, AR >= 15 tok/s @ 200k, every arm deterministic over its runs, spec ids == AR ids (md5)
     kl: |mean kl32(engine, build) - mean kl32(S2 fake-quant arm PICK)| <= 0.03 over the dsml50k scored tokens
     control (harness validity): |mean kl32(engine, A192) - mean kl32(F-A L1 torch replay, A192)| <= 0.03 on the
         same tokens; if it fails, the kl part is NOT decided (the harness cannot tell engine from fake-quant)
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
from ops.lib import env, metrics  # noqa: E402

MAIN = Path.home() / "deepseek-v4.1-flash-reap-thor"
W = env.WORK
S2 = W / "s2lite"
G3 = W / "s5" / "g3"
VOCAB = 129280
PANEL = os.environ.get("V41_G3_PANEL", "dsml50k")     # H2H (SPRINT_LOG 11-26 19:2x): the other S2 panels too
CORP = W / "corpus" if PANEL == "old_confirm" else W / "s1" / f"corpus_{PANEL}"
TEACH = (W / "s03" if PANEL == "old_confirm" else W / "s1" / f"s03_{PANEL}") / "teacher"
OUT = Path(os.environ["V41_G3_OUT"]) if os.environ.get("V41_G3_OUT") else None   # metrics root: OUT/NAME/metrics
FA_A192 = W / "fa" / "FA206" / "l1" / "dsml50k" / "p0"
KL_MAX, CONTROL_MAX = 0.03, 0.03


def rows():
    """the panel's S2 rows WITHOUT image tokens: --score feeds token ids only, so the engine cannot see the images
    (SPRINT_LOG 11-26 21:0x: old_confirm vision rows 497/505 excluded from H2H for this reason)"""
    from ops.lib import metrics
    C = metrics.corpus(CORP)
    out = []
    for r in json.load(open(S2 / "config.json"))["panels"][PANEL]["rows"]:
        R = C["rows"][r]
        if not (np.asarray(C["types"][R["offset"]:R["offset"] + R["length"]]) >= 0).any():
            out.append(r)
    return out


def mem_avail_kib() -> int:
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"):
            return int(l.split()[1])
    return 0


def score_row(name: str, ckpt: str, keep: str, r: int, C: dict, out: Path) -> None:
    row = C["rows"][r]
    g = slice(row["offset"], row["offset"] + row["length"])
    tok = np.asarray(C["tokens"][g]).astype(np.int64)
    n = tok.size
    tmp = (OUT or G3) / name / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    forced = tmp / f"r{r:05d}.forced.txt"
    forced.write_text(" ".join(str(int(t)) for t in tok[1:]))
    fifo = tmp / f"r{r:05d}.fifo"
    fifo.unlink(missing_ok=True)
    os.mkfifo(fifo)
    t_lp = np.load(TEACH / "top32_logprob.npy", mmap_mode="r")
    t_id = np.load(TEACH / "top32_ids.npy", mmap_mode="r")
    kl = np.full(n, np.nan, np.float32); top1 = np.full(n, -1, np.int32); nll = np.full(n, np.nan, np.float32)
    err = []

    def reader():
        try:
            with open(fifo, "rb") as f:
                i = 0
                while i < n - 1:
                    m = min(128, n - 1 - i)          # 128 x 129280 f64 ~ 130 MB per array: keeps RSS well under 4 GiB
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
        except Exception as e:  # noqa: BLE001
            err.append(repr(e))

    th = threading.Thread(target=reader); th.start()
    cmd = [os.environ.get("V41_BIN", str(REPO / "cuda" / "build" / "v41_decode")), "--ckpt", ckpt, "--keepset", keep, "--engram", os.environ.get("V41_ENGRAM_DIR", str(W / "engram_rows")),
           "--seqmax", "16384", "--ids", str(int(tok[0])), "--score", str(forced), "--score-out", str(fifo)]
    e = dict(os.environ, DSV4_NVFP4_OVERLAY=overlay_dir(), V41_SFX="0")
    if os.environ.get("V41_G3_NO_OVERLAY") == "1":         # diagnostic arm: bf16 dense weights (as the torch replay)
        e.pop("DSV4_NVFP4_OVERLAY")
    t0 = time.time()
    with open(tmp / f"r{r:05d}.log", "w") as lf:
        p = subprocess.Popen(cmd, env=e, stdout=lf, stderr=subprocess.STDOUT, cwd=str(MAIN))
        while p.poll() is None:
            if mem_avail_kib() < 2 * 1048576:
                p.terminate(); err.append("GUARD: MemAvailable < 2 GiB, engine terminated")
            time.sleep(1)
    if p.returncode != 0 and th.is_alive():          # the engine died before opening the FIFO: unblock the reader
        with open(fifo, "wb"):
            pass
    th.join()
    fifo.unlink(missing_ok=True); forced.unlink(missing_ok=True)
    if p.returncode != 0 or err:
        raise SystemExit(f"{name} r{r}: engine rc {p.returncode}, {err} (log {tmp / f'r{r:05d}.log'})")
    np.savez(out, kl32=kl, top1=top1, nll=nll)
    print(f"[g3] {name} r{r}: {n} tokens in {time.time() - t0:.0f}s, mean kl32 {np.nanmean(kl[:-1]):.4f}", flush=True)


def overlay_dir() -> str:
    """The NVFP4 dense overlay the engine loads. Default = the shipped RTN overlay; V41_G3_OVERLAY selects another
    (quality-lever A/B, docs/levers/LEVER1_GPTQ_OVERLAY.md)."""
    return os.environ.get("V41_G3_OVERLAY", str(W / "thor" / "overlay_nvfp4"))


def provenance(arm_dir: Path, ckpt: str, keep: str) -> None:
    """Record (or check) what an arm directory was scored with, so a resumed or re-used arm can never mix overlays
    or engine binaries (eval-orphaned-server lesson: assert identity in every result)."""
    import hashlib
    b = os.environ.get("V41_BIN", str(REPO / "cuda" / "build" / "v41_decode"))
    h = hashlib.sha256(open(b, "rb").read()).hexdigest()
    ov = None if os.environ.get("V41_G3_NO_OVERLAY") == "1" else str(Path(overlay_dir()).resolve())
    rec = {"bin": b, "bin_sha256": h, "overlay": ov, "ckpt": str(Path(ckpt).resolve()), "keepset": str(Path(keep).resolve())}
    p = arm_dir / "provenance.json"
    if p.exists():
        old = json.load(open(p))
        if old != rec:
            raise SystemExit(f"{arm_dir}: provenance differs from the existing arm: {old} vs {rec}")
    else:
        env.atomic_json(p, rec)


def cmd_kl(name: str, ckpt: str, keep: str) -> None:
    C = metrics.corpus(CORP)
    md = (OUT or G3) / name / "metrics"
    md.mkdir(parents=True, exist_ok=True)
    provenance(md.parent, ckpt, keep)
    only = os.environ.get("V41_G3_ROWS")                  # diagnostic: a subset of rows, e.g. "2,7"
    for r in ([int(x) for x in only.split(",")] if only else rows()):
        out = md / f"r{r:05d}.npz"
        if out.exists():
            continue
        score_row(name, ckpt, keep, r, C, out)
    ((OUT or G3) / name / "DONE").write_text(env.now())


def mean_kl(run_root: Path, arm: str, C: dict, T: dict) -> tuple[float, int]:
    a = metrics.load_arm(run_root, arm, rows(), C, T)
    return float(a["kl32"].mean()), int(a["kl32"].size)


def bench(tag: str):
    f = MAIN / "ops" / "logs" / "fa" / "bench" / f"{tag}.json"
    return json.load(open(f)) if f.exists() else None


def cmd_report(pick: str, btag: str) -> None:
    import hashlib
    C, T = metrics.corpus(CORP), metrics.teacher(TEACH.parent)
    build_kl, nb = mean_kl(G3, "build", C, T)
    fq_kl, nf = mean_kl(S2 / "run" / "dsml50k", pick, C, T)
    eng_a192, na = mean_kl(G3, "a192", C, T)
    tor_a192, nt = mean_kl(FA_A192, "a192", C, T)
    assert nb == nf == na == nt, (nb, nf, na, nt)
    control = abs(eng_a192 - tor_a192) <= CONTROL_MAX
    kl_ok = abs(build_kl - fq_kl) <= KL_MAX
    sp = {x: bench(f"{btag}_{x}") for x in ("c8k_ar", "c8k_spec", "c200k_ar", "c200k_spec")}
    md5 = lambda d: hashlib.md5(json.dumps(d.get("ids")).encode()).hexdigest() if d else None
    speed = None
    if all(sp.values()):
        speed = {"ar8k_ge_24": sp["c8k_ar"]["decode_tok_s"] >= 24, "ar200k_ge_15": sp["c200k_ar"]["decode_tok_s"] >= 15,
                 "deterministic": all(bool(v.get("deterministic")) for v in sp.values()),
                 "spec_eq_ar_8k": md5(sp["c8k_spec"]) == md5(sp["c8k_ar"]), "spec_eq_ar_200k": md5(sp["c200k_spec"]) == md5(sp["c200k_ar"])}
    res = {"ts": env.now(), "pick": pick, "tokens": nb,
           "kl": {"engine_build": build_kl, "s2_fake_quant": fq_kl, "abs_diff": abs(build_kl - fq_kl), "max": KL_MAX, "pass": kl_ok},
           "control": {"engine_a192": eng_a192, "torch_a192": tor_a192, "abs_diff": abs(eng_a192 - tor_a192), "max": CONTROL_MAX, "valid": control},
           "speed": {"bench": {k: (v and {"tok_s": v.get("decode_tok_s"), "deterministic": v.get("deterministic"), "ids_md5": md5(v)}) for k, v in sp.items()},
                     "gate": speed}}
    res["pass"] = bool(control and kl_ok and speed and all(speed.values()))
    res["verdict"] = "PASS" if res["pass"] else ("NOT DECIDED (control failed)" if not control else "FAIL")
    env.atomic_json(G3 / "results.json", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "kl":
        cmd_kl(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "report":
        cmd_report(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
