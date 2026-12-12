#!/usr/bin/env python3
"""gguf_validate FAIL diagnosis D1 (registered SPRINT_LOG 2026-12-08 tick 197; diagnostic, NOT a gate).

  prep N          first N tokens of dsml50k r0 (the worst validate row) -> $W/gguf/kl_diag/tokens.txt
  report N        per-position kl32 vs the cached teacher top-32 for the logits_dump arms cuda / cpu
                  ($W/gguf/kl_diag/{cuda,cpu}.f32), next to the cached validate GGUF row and the U312g engine row at
                  the same positions; per-layer routing (ffn_moe_topk-L) agreement cuda vs cpu; -> diag.json + stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "ops" / "gguf"))
import validate as V  # noqa: E402

D = V.W / "gguf" / "kl_diag"
PANEL, ROW = "dsml50k", 0


def main():
    cmd, N = sys.argv[1], int(sys.argv[2])
    D.mkdir(parents=True, exist_ok=True)
    corp, s03 = V.paths(PANEL)
    C = V.metrics.corpus(corp)
    rw = C["rows"][ROW]
    g0 = rw["offset"]
    tok = np.asarray(C["tokens"][g0:g0 + N]).astype(np.int64)
    if cmd == "prep":
        (D / "tokens.txt").write_text(" ".join(str(int(t)) for t in tok))
        print(f"[kl-diag] prep {N} tokens of {PANEL} r{ROW}")
        return
    t_lp = np.asarray(np.load(s03 / "teacher" / "top32_logprob.npy", mmap_mode="r")[g0:g0 + N], np.float64)
    t_id = np.asarray(np.load(s03 / "teacher" / "top32_ids.npy", mmap_mode="r")[g0:g0 + N]).astype(np.int64)
    res = {"panel": PANEL, "row": ROW, "n": N, "arms": {}}
    kls = {}
    for arm in ("cuda", "cpu"):
        f = D / f"{arm}.f32"
        if not f.exists():
            res["arms"][arm] = "missing"; continue
        mm = np.memmap(f, np.float32, "r").reshape(-1, V.VOCAB)[:N]   # chunked: low RSS (tick 201)
        kl_a, t1_a = [], []
        for c0 in range(0, N, 16):
            lg = np.asarray(mm[c0:c0 + 16], np.float64)
            mx = lg.max(1, keepdims=True); lse = mx[:, 0] + np.log(np.exp(lg - mx).sum(1))
            sl = np.take_along_axis(lg, t_id[c0:c0 + 16], 1) - lse[:, None]
            kl_a.append((np.exp(t_lp[c0:c0 + 16]) * (t_lp[c0:c0 + 16] - sl)).sum(1)); t1_a.append(lg.argmax(1))
        kls[arm] = np.concatenate(kl_a)
        kls[arm + "_top1"] = np.concatenate(t1_a)
    a = np.load(V.OUTR / PANEL / "GGUF" / "metrics" / f"r{ROW:05d}.npz")
    b = np.load(V.AB / PANEL / "U312g" / "metrics" / f"r{ROW:05d}.npz")
    kls["validate"] = a["kl32"][:N].astype(np.float64); kls["engine"] = b["kl32"][:N].astype(np.float64)
    spikes = [int(i) for i in np.where(np.nan_to_num(kls["validate"] - kls["engine"]) > 3)[0]]
    res["spike_positions"] = spikes
    res["per_pos"] = {str(i): {k: round(float(kls[k][i]), 4) for k in ("cuda", "cpu", "validate", "engine") if k in kls}
                      for i in spikes}
    for k in ("cuda", "cpu", "validate", "engine"):
        if k in kls:
            res[f"mean_{k}"] = float(np.nanmean(kls[k][:N - 1]))
            res[f"spike_mean_{k}"] = float(np.nanmean(kls[k][spikes])) if spikes else None
    if "cuda" in kls and "cpu" in kls:
        res["cuda_cpu_top1_agree"] = float((kls["cuda_top1"] == kls["cpu_top1"]).mean())
    # routing: first layer where cuda and cpu top-k sets differ, per spike position
    lay = {}
    for L in range(128):
        fc, fp = D / f"cuda.f32.ffn_moe_topk-{L}.0.bin", D / f"cpu.f32.ffn_moe_topk-{L}.0.bin"
        if not (fc.exists() and fp.exists()):
            continue
        rc, rp = np.fromfile(fc, np.int32), np.fromfile(fp, np.int32)
        # ffn_moe_topk is a strided view of the argsort over all pool experts: logits_dump writes the raw span,
        # size = (N-1)*stride + K (tick 201 fix: was reshape(N, size//N) -> ValueError). K = 6 routed experts.
        K = 6
        def rows(a):
            if a.size == N * K:
                return a.reshape(N, K)
            st, r = divmod(a.size - K, N - 1)
            assert r == 0 and st >= K, (a.size, N)
            return np.stack([a[i * st:i * st + K] for i in range(N)])
        rc, rp = np.sort(rows(rc), 1), np.sort(rows(rp), 1)
        lay[L] = (rc == rp).all(1)
    if lay:
        res["route_layers"] = len(lay)
        res["route_rows_equal_per_layer"] = {L: float(v.mean()) for L, v in lay.items()}
        res["first_route_diff_layer_at_spike"] = {str(i): next((L for L in sorted(lay) if not lay[L][i]), None) for i in spikes}
    (D / "diag.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_pos", "route_rows_equal_per_layer")}, indent=1))
    for i in spikes[:20]:
        print(i, res["per_pos"][str(i)])


if __name__ == "__main__":
    main()
