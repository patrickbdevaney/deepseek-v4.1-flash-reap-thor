#!/usr/bin/env python3
"""kv_donor: the deepseek41 GGUF KV set for thor2gguf `write`, produced by the fork's own converter.

Runs llamacpp/fork-pub convert_hf_to_gguf (DeepseekV41Model) with --vocab-only on the base checkpoint dir
(config.json + tokenizer; index_tensors is patched to return no tensors, so no shard is opened), with the release chat
template forced exactly as llamacpp/convert_v41_reap.py does. The output is a tensor-less GGUF whose KV set
(hparams from set_gguf_parameters + tokenizer from set_vocab + general.*) thor2gguf copies, then overrides the
REAP-specific keys (expert_count 312, reap.*, pool bounds, nextn) itself.

  python -I ops/gguf/kv_donor.py --out $W/gguf/kv_donor.gguf [--base ~/models/DeepSeek-V4.1-Flash-1017] [--template J]
  1214: --base ~/models/DeepSeek-V4.1-Flash-1214 --out $W/1214/gguf/kv_donor.gguf (general.name/version come from the
  base dir name, so the 1017 donor cannot be reused verbatim); --template <base>/chat_template.jinja embeds 1214's own
  template (G-ENC: the release template matches 1214 renders 12/40, 1214's jinja 40/40).
  python -I ops/gguf/kv_donor.py --dump $W/gguf/kv_donor.gguf      # list KVs (arrays summarised)

CPU only. Run in a MemoryMax scope (tokenizer + index fit well under 2 GiB).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FORK = REPO / "llamacpp" / "fork-pub"
HOME = Path.home()
TEMPLATE = REPO / "llamacpp" / "llama.cpp" / "models" / "templates" / "deepseek-ai-DeepSeek-V4.1-Flash.jinja"


def template(path: Path = TEMPLATE) -> str:
    t = Path(path).read_text(encoding="utf-8")
    if "' calls>" not in t and not ("DSML" in t and " calls>" in t):   # V4.1 DSML tag (release template / 1214 jinja)
        raise SystemExit(f"{path}: not a V4.1 template")
    return t


def make(base: Path, out: Path, tpl_path: Path = TEMPLATE) -> int:
    sys.path.insert(0, str(FORK / "gguf-py"))
    sys.path.insert(0, str(FORK))
    from conversion import deepseek as ds  # type: ignore

    cls = ds.DeepseekV41Model
    tpl = template(tpl_path)
    orig_vocab = cls.set_vocab

    def set_vocab(self):
        orig_vocab(self)
        self.gguf_writer.add_chat_template(tpl)

    cls.set_vocab = set_vocab

    def index_tensors(self, remote_hf_model_id=None):
        # vocab-only: no tensor is read or written, and the base dir lacks shards 47/48 (Engram tables, deleted
        # 2026-11-24), so skip the shard-header scan; hparams flattening is the only side effect the KVs need.
        self._v41_flatten_hparams()
        return {}

    cls.index_tensors = index_tensors
    import convert_hf_to_gguf  # type: ignore
    out.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = [str(FORK / "convert_hf_to_gguf.py"), str(base), "--vocab-only", "--outtype", "bf16",
                "--outfile", str(out)]
    convert_hf_to_gguf.main()
    print(f"[kv-donor] wrote {out} ({out.stat().st_size} B) sha256 "
          f"{hashlib.sha256(out.read_bytes()).hexdigest()[:16]} template sha256 "
          f"{hashlib.sha256(tpl.encode()).hexdigest()[:16]}", flush=True)
    return 0


def dump(path: Path) -> int:
    sys.path.insert(0, str(FORK / "gguf-py"))
    import gguf  # type: ignore
    r = gguf.GGUFReader(str(path))
    for k, f in r.fields.items():
        if f.types and f.types[0] == gguf.GGUFValueType.ARRAY:
            print(f"{k}: ARRAY[{len(f.data)}] of {f.types[-1].name}")
        else:
            v = f.contents()
            print(f"{k}: {str(v)[:120]}")
    print(f"[kv-donor] {len(r.fields)} fields, {len(r.tensors)} tensors")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=HOME / "models" / "DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--template", type=Path, default=TEMPLATE, help="chat template to embed (default: the release template)")
    ap.add_argument("--dump", type=Path)
    a = ap.parse_args()
    if a.dump:
        return dump(a.dump)
    if not a.out:
        ap.error("--out or --dump")
    return make(a.base, a.out, a.template)


if __name__ == "__main__":
    sys.exit(main())
