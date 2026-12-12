"""Lever 3 candidate build without copying KU312 (tick 172, 2026-12-07; CPU only).

The 169 trained RMSNorm gains live inside the ~2.6 GB layer-NN.safetensors files (KU312 = 109 GB), so a patched copy
does not fit the NVMe floor. Instead the candidate dir holds:
  * a-l3-gains.safetensors: the 169 gains as BF16 (the engine's norm dtype), under the build tensor names;
  * a symlink to every other KU312 file;
  * thor.json = KU312's, plus files["a-l3-gains.safetensors"] {bytes, sha256}, tensors[<gain>]["file"] pointed at it,
    and a "lever3" provenance block.
Why the engine then serves the new gains (code read, ~/v41-s5 cuda/src/v41_model.cu Store::Store): the file list is
the keys of thor.json "files" iterated from nlohmann::json (std::map, sorted), and each tensor goes into the arena with
unordered_map::emplace, so the FIRST file that holds a name wins; "a-l3-gains..." sorts before "d2-tables", "globals",
"layer-NN". The engine binary is unchanged. The gate job proves this on the GPU before data (noop + override checks).

  build  --gains <best.safetensors> --out <dir>     trained gains (fp32 from l3_train.save_gains) -> BF16 (RNE)
  build  --noop --out <dir>                         the unmodified KU312 gains (plumbing check: must equal KU312)
  selftest                                          fake build in a temp dir
"""
import argparse, hashlib, json, os, struct, sys, tempfile
from pathlib import Path

W = Path.home() / "models" / "v41-work"
SRC = W / "thor" / "KU312"
GAINS_FILE = "a-l3-gains.safetensors"
KV_SRC = (2, 8, 14, 20)


def gain_names(n_layers: int = 40) -> list[str]:
    """the 169 trainable gains; must equal ops/levers/l3_train_run.gain_names (asserted in selftest)"""
    out = []
    for L in range(n_layers):
        out += [f"layers.{L}.attn_norm.weight", f"layers.{L}.ffn_norm.weight", f"layers.{L}.attn.q_norm.weight",
                f"layers.{L}.attn.kv_norm.weight"]
        if L in KV_SRC:
            out += [f"layers.{L}.attn.compressor.norm.weight", f"layers.{L}.attn.indexer.k_norm.weight"]
    return out + ["norm.weight"]


def hdr(p: Path) -> dict:
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_tensor(src: Path, meta: dict, name: str):
    import torch
    from safetensors import safe_open
    with safe_open(str(src / meta["tensors"][name]["file"]), "pt") as f:
        return f.get_tensor(name)


def build(src: Path, out: Path, gains: dict | None, gains_path: str | None) -> dict:
    """gains: {name: tensor} (any float dtype) or None for the noop arm (KU312's own gains)."""
    import torch
    from safetensors.torch import save_file
    meta = json.loads((src / "thor.json").read_text())
    assert meta.get("format") == "thor-v1" and meta.get("complete") is True, "source is not a complete thor-v1 build"
    T = meta["tensors"]
    if gains is None:
        gains = {n: read_tensor(src, meta, n) for n in gain_names()}
    out.mkdir(parents=True, exist_ok=False)
    bf, rnd = {}, {}
    for n, v in sorted(gains.items()):
        assert n in T, f"gain {n} not in the source build"
        assert T[n]["dtype"] == "BF16" and list(T[n]["shape"]) == list(v.shape), f"{n}: dtype/shape mismatch {T[n]} vs {tuple(v.shape)}"
        b = v.detach().to(torch.float32).to(torch.bfloat16).contiguous()
        bf[n] = b
        rnd[n] = float((b.float() - v.detach().float()).abs().max())
    assert sorted(bf) == sorted(gain_names()), f"gain set != the 169 trainer gains ({len(bf)} given)"
    save_file(bf, str(out / GAINS_FILE))
    files = meta["files"]
    assert GAINS_FILE not in files and GAINS_FILE < min(files), "gains file must sort first (engine load order)"
    for e in sorted(os.listdir(src)):
        if e == "thor.json":
            continue
        os.symlink(os.path.realpath(src / e), out / e)
    files[GAINS_FILE] = {"bytes": (out / GAINS_FILE).stat().st_size, "sha256": sha256_file(out / GAINS_FILE)}
    for n in bf:
        T[n] = dict(T[n], file=GAINS_FILE)
    meta["lever3"] = {"source_build": str(src.resolve()), "gains": gains_path or "noop (KU312 gains)",
                      "gains_sha256": sha256_file(Path(gains_path)) if gains_path else None, "n_gains": len(bf),
                      "bf16_round_max_abs": max(rnd.values()),
                      "bf16_round_max_abs_final_norm": rnd.get("norm.weight"),
                      "note": "engine load order: sorted thor.json files keys + Store emplace first-wins (v41_model.cu)"}
    (out / "thor.json").write_text(json.dumps(meta, indent=1))
    return meta["lever3"]


def check(src: Path, out: Path) -> dict:
    """Header/byte check of a built candidate vs its source: every gain present once in the gains file, every other
    file a symlink to the source's file, thor.json files complete."""
    from safetensors import safe_open
    meta = json.loads((out / "thor.json").read_text()); s_meta = json.loads((src / "thor.json").read_text())
    h = hdr(out / GAINS_FILE); h.pop("__metadata__", None)
    assert sorted(h) == sorted(gain_names()) and all(v["dtype"] == "BF16" for v in h.values())
    assert set(meta["files"]) == set(s_meta["files"]) | {GAINS_FILE}
    for f in s_meta["files"]:
        assert (out / f).is_symlink() and os.path.realpath(out / f) == os.path.realpath(src / f), f
    same = 0
    with safe_open(str(out / GAINS_FILE), "pt") as g:
        for n in h:
            same += bool((g.get_tensor(n) == read_tensor(src, s_meta, n)).all())
    return {"n_gains": len(h), "identical_to_source": same}


def selftest() -> None:
    import torch
    from safetensors.torch import save_file
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); src = td / "src"; src.mkdir()
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import l3_train_run
        names = gain_names()
        assert names == l3_train_run.gain_names() and len(set(names)) == 169
        g = torch.Generator().manual_seed(0)
        tens = {n: (1 + 0.1 * torch.randn(8, generator=g)).to(torch.bfloat16) for n in names}
        lay = {n: v for n, v in tens.items() if n.startswith("layers.")}
        save_file(lay, str(src / "layer-00.safetensors"))
        save_file({"norm.weight": tens["norm.weight"], "embed.weight": torch.zeros(2, 2, dtype=torch.bfloat16)}, str(src / "globals.safetensors"))
        save_file({"mtp.0.norm.weight": torch.ones(8, dtype=torch.bfloat16)}, str(src / "mtp-0.safetensors"))
        (src / "keepset.json").write_text("{}")
        T = {n: {"file": "layer-00.safetensors", "dtype": "BF16", "shape": [8]} for n in lay}
        T["norm.weight"] = {"file": "globals.safetensors", "dtype": "BF16", "shape": [8]}
        T["mtp.0.norm.weight"] = {"file": "mtp-0.safetensors", "dtype": "BF16", "shape": [8]}
        files = {f: {"bytes": 0, "sha256": ""} for f in ("layer-00.safetensors", "globals.safetensors", "mtp-0.safetensors")}
        (src / "thor.json").write_text(json.dumps({"format": "thor-v1", "complete": True, "files": files, "tensors": T}))
        r = build(src, td / "noop", None, None)
        assert r["bf16_round_max_abs"] == 0.0
        c = check(src, td / "noop"); assert c["identical_to_source"] == 169, c
        trained = {n: v.float() * 1.01 for n, v in tens.items()}
        p = td / "best.safetensors"; save_file({n: v.contiguous() for n, v in trained.items()}, str(p))
        from safetensors.torch import load_file
        r = build(src, td / "cand", load_file(str(p)), str(p))
        c = check(src, td / "cand"); assert c["identical_to_source"] < 169, c
        m = json.loads((td / "cand" / "thor.json").read_text())
        assert sorted(m["files"])[0] == GAINS_FILE and m["tensors"]["norm.weight"]["file"] == GAINS_FILE
        assert m["tensors"]["mtp.0.norm.weight"]["file"] == "mtp-0.safetensors"
        try:
            build(src, td / "bad", {"layers.0.attn_norm.weight": torch.ones(8)}, None); raise SystemExit("count assert missed")
        except AssertionError:
            pass
    print("selftest PASS")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build"); b.add_argument("--out", required=True); b.add_argument("--gains"); b.add_argument("--noop", action="store_true")
    b.add_argument("--src", default=str(SRC))
    c = sp.add_parser("check"); c.add_argument("--out", required=True); c.add_argument("--src", default=str(SRC))
    sp.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "check":
        return print(json.dumps(check(Path(a.src), Path(a.out))))
    assert a.noop != bool(a.gains), "exactly one of --gains / --noop"
    gains = None
    if a.gains:
        from safetensors.torch import load_file
        gains = load_file(a.gains)
    print(json.dumps(build(Path(a.src), Path(a.out), gains, a.gains)))
    print(json.dumps(check(Path(a.src), Path(a.out))))


if __name__ == "__main__":
    sys.exit(main())
