#!/usr/bin/env python3
"""FP-9 CPU check: router gather + globals, for every layer, without writing a GGUF.

Router (per layer): the GGUF router rows the writer emits (thor2gguf.produce, src "router") must be
  (a) the source rows in the order keep[s] = slot_keep(L) (independent gather via fancy indexing), and
  (b) slot-aligned with the expert pools: concat(pool["teacher"]) over pools in slot order == keep.
  (b) is the property that matters: GGUF expert slot s holds teacher expert pool.teacher[s-lo], so its
  router row must be that expert's row. Also: kept bias rows finite.
Globals: produced bytes == source bytes, GGUF ne == reversed source shape, vocab rows of token_embd and
  output agree with each other and with the kv_donor tokenizer length (when kv_donor.gguf exists).
Prints CHECK PASS / FAIL (n). Run in a CPU scope (MemoryMax 6G); reads ~4 MB per layer + 2.5 GiB globals
streamed one tensor at a time.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thor2gguf as T2  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(T2.DEF_W) if hasattr(T2, "DEF_W") else None)
    ap.add_argument("--overlay", default=str(T2.DEF_O))
    ap.add_argument("--skip-globals", action="store_true")
    a = ap.parse_args()
    W, O = Path(a.work), Path(a.overlay)
    plan, meta, issues = T2.build_plan(W, O)
    tens = meta["tensors"]
    fails = []
    for L in range(T2.N_LAYER):
        keep = np.asarray(T2.slot_keep(W, meta, L))
        teach = []
        for p in sorted(meta["pools"][str(L)]["pools"], key=lambda p: p["lo"]):
            assert len(p["teacher"]) == p["hi"] - p["lo"], (L, p["lo"])
            teach += list(p["teacher"])
        if not np.array_equal(np.asarray(teach), keep):
            n = int((np.asarray(teach) != keep).sum())
            fails.append(f"L{L}: pool teacher order != router keep order ({n} slots differ)")
        for t in [t for t in plan if t.src == "router" and t.name.startswith(f"blk.{L}.")]:
            got = np.concatenate([np.asarray(c).view(np.uint8).reshape(-1) for c in T2.produce(t, W, O, meta)])
            assert got.nbytes == t.nbytes, (t.name, got.nbytes, t.nbytes)
            src = T2.read_st(W / tens[t.args["t"]]["file"], t.args["t"]).reshape(384, -1)
            ref = src[keep].reshape(-1)
            if not np.array_equal(got, ref):
                fails.append(f"{t.name}: produced rows != source[keep]")
            if t.gtype == "F32":
                v = got.view(np.float32)
                if not np.isfinite(v).all():
                    fails.append(f"{t.name}: non-finite kept bias ({int((~np.isfinite(v)).sum())})")
        print(f"L{L}: router ok so far (fails {len(fails)})", flush=True)
    if not a.skip_globals:
        rows = {}
        for t in [t for t in plan if t.src == "pass" and not t.name.startswith("blk.")]:
            info = tens[t.args["t"]]
            if list(t.ne) != list(info["shape"])[::-1]:
                fails.append(f"{t.name}: ne {t.ne} != reversed {info['shape']}")
            got = next(iter(T2.produce(t, W, O, meta)))
            src = T2.read_st(W / t.args["file"], t.args["t"])
            if not np.array_equal(np.asarray(got).view(np.uint8).reshape(-1), np.asarray(src).view(np.uint8).reshape(-1)):
                fails.append(f"{t.name}: bytes != source")
            if len(info["shape"]) == 2:
                rows[t.name] = info["shape"][0]
            del got, src
            print(f"{t.name}: {info['dtype']} {info['shape']} ok", flush=True)
        if len(set(rows.values())) != 1:
            fails.append(f"vocab rows disagree: {rows}")
        kvd = W.parent.parent / "gguf" / "kv_donor.gguf"
        if kvd.exists():
            sys.path.insert(0, str(T2.FORK / "gguf-py"))
            import gguf  # type: ignore
            r = gguf.GGUFReader(str(kvd))
            ntok = len(r.fields["tokenizer.ggml.tokens"].data)
            print(f"kv_donor tokens {ntok}, embed rows {sorted(set(rows.values()))}")
            if any(v < ntok for v in rows.values()):
                fails.append(f"embed rows {rows} < tokenizer {ntok}")
        else:
            print("kv_donor.gguf absent: tokenizer length not checked")
    for f in issues:
        print("PLAN ISSUE", f)
    for f in fails:
        print("FAIL", f)
    print("CHECK", "PASS" if not fails else f"FAIL ({len(fails)})")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
