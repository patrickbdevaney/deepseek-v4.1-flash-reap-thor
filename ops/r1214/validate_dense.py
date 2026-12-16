#!/usr/bin/env python3
"""1214 SHIP: check s07_quant.thor_layer_parts (dense + gate + Engram small tensors straight from source shard L+3) against
what the 1017 recipe shipped, on the 1017 master (default V41_SRC), without writing a build:

  * thor/A192/layer-NN: same tensor names in the same file order (gate rows + routed experts removed), dtypes, shapes,
    bytes; A192's gate rows == our 384 rows at A192's keep-set (s04/keepset.json);
  * --hf REPO (the shipped KU312, e.g. patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor): its layer-NN header lists
    the same dense tensors in the same order, and the bytes of every dense + gate tensor (range requests, ~170 MB a
    layer) equal ours.

  python -I ops/r1214/validate_dense.py --layers 0 1 14 [--hf patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops import s07_quant as S7  # noqa: E402
from ops.lib import env, keepset, st_io  # noqa: E402


def hf_range(url: str, a: int, b: int, tok) -> bytes:
    import requests
    h = {"Range": f"bytes={a}-{b - 1}"}
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    r = requests.get(url, headers=h, timeout=600, allow_redirects=True)
    r.raise_for_status()
    if len(r.content) != b - a:
        raise SystemExit(f"range {a}-{b}: got {len(r.content)} B")
    return r.content


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 1, 14])
    ap.add_argument("--a192", default=str(env.WORK / "thor" / "A192"))
    ap.add_argument("--keepset", default=str(env.WORK / "s04" / "keepset.json"))
    ap.add_argument("--hf", help="shipped build repo to range-compare against")
    ap.add_argument("--hf-rev", default="main")
    ap.add_argument("--out", help="write the JSON verdict here")
    a = ap.parse_args()
    res, fails = {"src": str(env.SRC), "layers": {}}, []
    kA, _ = keepset.load(Path(a.keepset)) if Path(a.keepset).exists() else ({}, None)
    tok = None
    if a.hf:
        from huggingface_hub import get_token, hf_hub_url
        tok = get_token()
    for L in a.layers:
        dense, gate = S7.thor_layer_parts(L)
        r = {"n_dense": len(dense), "dense_bytes": int(sum(np.asarray(x).nbytes for _, _, x in dense))}
        f = f"layer-{L:02d}.safetensors"
        ap_ = Path(a.a192) / f
        if ap_.exists():
            ard = st_io.Reader(ap_)
            ref = [n for n in sorted(ard.names(), key=ard.offset) if ".ffn.experts." not in n and ".ffn.gate." not in n]
            order_ok = ref == [n for n, _, _ in dense]
            bad = [n for n, dt, x in dense if n not in ard.h or ard.dtype(n) != dt or list(ard.h[n]["shape"]) != list(x.shape)
                   or np.asarray(ard.get(n)).tobytes() != np.asarray(x).tobytes()]
            gbad = [t for t, (n, dt, x) in gate.items()
                    if str(L) in kA and np.asarray(ard.get(n)).tobytes() != np.ascontiguousarray(np.asarray(x)[kA[str(L)]]).tobytes()]
            r["a192"] = {"order_equal": order_ok, "dense_mismatch": bad, "gate_rows_mismatch": gbad, "gate_checked": str(L) in kA}
            if not order_ok or bad or gbad:
                fails.append(f"L{L} vs A192: order {order_ok}, dense {bad[:4]}, gate {gbad}")
        if a.hf:
            url = hf_hub_url(a.hf, f, revision=a.hf_rev)
            n = struct.unpack("<Q", hf_range(url, 0, 8, tok))[0]
            h = json.loads(hf_range(url, 8, 8 + n, tok))
            h.pop("__metadata__", None)
            base = 8 + n
            names = [k for k in sorted(h, key=lambda k: h[k]["data_offsets"][0]) if not k.startswith("__pad.")]
            ship_dense = [k for k in names if ".ffn.experts." not in k and ".ffn.gate." not in k]
            order_ok = ship_dense == [k for k, _, _ in dense]
            mine = {k: (dt, x) for k, dt, x in dense}
            mine.update({nm: (dt, x) for nm, dt, x in gate.values()})
            bad = []
            # dense tensors sit at the front of the file: fetch [first, last) once
            want = [k for k in names if k in mine]
            lo = min(h[k]["data_offsets"][0] for k in want)
            hi = max(h[k]["data_offsets"][1] for k in want)
            blob = hf_range(url, base + lo, base + hi, tok)
            for k in want:
                o0, o1 = h[k]["data_offsets"]
                dt, x = mine[k]
                if h[k]["dtype"] != dt or list(h[k]["shape"]) != list(np.shape(x)) or blob[o0 - lo:o1 - lo] != np.ascontiguousarray(x).tobytes():
                    bad.append(k)
            r["hf"] = {"repo": a.hf, "order_equal": order_ok, "compared": len(want), "bytes_compared": hi - lo,
                       "mismatch": bad, "missing": [k for k in mine if k not in h]}
            if not order_ok or bad or r["hf"]["missing"]:
                fails.append(f"L{L} vs {a.hf}: order {order_ok}, mismatch {bad[:4]}, missing {r['hf']['missing'][:4]}")
        res["layers"][str(L)] = r
        print(f"L{L}: {json.dumps(r)}", flush=True)
    res["verdict"] = "PASS" if not fails else "FAIL"
    res["fails"] = fails
    if a.out:
        env.atomic_json(Path(a.out), res)
    print(f"validate_dense: {res['verdict']} {fails}")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
