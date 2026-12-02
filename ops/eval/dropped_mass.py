#!/usr/bin/env python3
"""Usage: .venv/bin/python -I ops/eval/dropped_mass.py OUT.json [KEEPSET.json]  (default keep-set: A192)
Share of teacher routing weight (full 384-expert teacher) that falls on experts the A192 generalist dropped,
per token group. Groups = doc sources (A192 calibration corpus) or sub-areas (domain pass corpora)."""
import json, os, sys, numpy as np
W = os.path.expanduser("~/models/v41-work")
keep = json.load(open(sys.argv[2] if len(sys.argv) > 2 else W + "/s04/keepset.json"))["keep"]
L_ = 40
def ranges_by(corpus, keyfn):
    rows = [json.loads(l) for l in open(f"{corpus}/rows.jsonl")]
    out = {}
    for r in rows:
        pos = r["offset"]
        for d in r.get("docs", []):
            n = int(d.get("tokens", 0)); k = keyfn(r, d)
            if k and d["source"] != "pad": out.setdefault(k, []).append((pos, pos + n))
            pos += n
    return out
def mask(T, rr):
    m = np.zeros(T, bool)
    for a, b in rr: m[a:b] = True
    return m
groups = {}
A = W + "/corpus"
sel = {"nvidia/OpenCodeReasoning-2/train:python": "A192 calib: Python (OCR-2)", "nvidia/OpenCodeReasoning-2/train:cpp": "A192 calib: C++ (OCR-2)",
       "GPUMODE/KernelBook:train": "A192 calib: CUDA/PyTorch (KernelBook)"}
for k, v in ranges_by(A, lambda r, d: sel.get(d["source"]) or ("A192 calib: general" if r["bucket"] == "general" else None)).items():
    groups[k] = ("s03", A, v)
P1 = W + "/dom/corpus_p1"
for k, v in ranges_by(P1, lambda r, d: "domain: Rust (rust-language, bevy)" if r["bucket"] == "gamedev" and r["subarea"] in ("rust-language", "bevy-engine", "bevy-ecosystem") else None).items():
    groups[k] = ("dom/s03_p1", P1, v)
T2 = W + "/dom/corpus_t2"
for k, v in ranges_by(T2, lambda r, d: "domain: Verilog/HDL (rtl code sub-areas)" if r["bucket"] == "rtl" and r["subarea"] in ("spec-to-rtl", "rtl-cores", "hdl-generators", "verification", "accelerators") else None).items():
    groups[k] = ("dom/s03_t2", T2, v)
res = {}
for name, (S, C, rr) in groups.items():
    valid = np.load(C + "/valid.npy", mmap_mode="r")
    m = mask(len(valid), rr) & np.asarray(valid).astype(bool)
    per = []
    for L in range(L_):
        idx = np.asarray(np.load(f"{W}/{S}/routing/L{L}_idx.npy", mmap_mode="r")[m]).astype(np.int64)
        w = np.asarray(np.load(f"{W}/{S}/routing/L{L}_w.npy", mmap_mode="r")[m]).astype(np.float64)
        K = np.zeros(384, bool); K[keep[str(L)]] = True
        per.append(float((w * ~K[idx]).sum() / w.sum()))
    res[name] = {"tokens": int(m.sum()), "mean": float(np.mean(per)), "last3": float(np.mean(per[-3:])), "max": float(max(per)), "per_layer": per}
    print(f"{name:45s} tok={m.sum():8d} dropped-mass mean={np.mean(per):.3f} last3={np.mean(per[-3:]):.3f} max={max(per):.3f}", flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
