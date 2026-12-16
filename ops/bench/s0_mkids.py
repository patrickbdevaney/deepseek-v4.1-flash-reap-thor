#!/usr/bin/env python3
"""S0/E1 long-context prompt builder.

Builds chat prompts of ~8k / 200k / 460k tokens from this repo's OWN MIT-licensed source and docs
(cuda/src, cuda/include, cuda/kernels, cuda/docs, docs/, ops/ -- no third_party, no llamacpp, no ref/),
concatenated in sorted path order, no repetition. For SPEED measurement only: the content is code, so
spec/suffix-drafter acceptance is code-like, not chat-like.

  python3 ops/bench/s0_mkids.py OUTDIR 8192 200000 460000
writes OUTDIR/ids_<N>.txt (space-separated ids, V4.1 chat template, BOS included) + OUTDIR/ids_meta.json
The benchmark scripts read OUTDIR = ops/logs/s0/ids. Env: V41_SRC (checkpoint whose encoding/ renders the prompt,
default ~/models/DeepSeek-V4.1-Flash-1017), V41_TOKENIZER (default $V41_SRC/tokenizer.json; the run used the A192
build's copy, which is byte-identical). The prompt text is this repository's files at the time of the run, so ids
built from a later checkout differ; ids_meta.json records the sizes and first/last ids of the run's prompts.
"""
import json, os, subprocess, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.environ.get("V41_SRC", os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1017"))
sys.path.insert(0, os.path.join(SRC, "encoding"))
from encoding import encode_messages  # noqa: E402
from tokenizers import Tokenizer      # noqa: E402

out = sys.argv[1]; targets = [int(x) for x in sys.argv[2:]]
os.makedirs(out, exist_ok=True)
files = subprocess.run(["git", "-C", REPO, "ls-files", "cuda/src", "cuda/include", "cuda/kernels", "cuda/docs", "docs", "ops"],
                       capture_output=True, text=True, check=True).stdout.split()
files = sorted(f for f in files if f.endswith((".cu", ".cuh", ".cpp", ".h", ".hpp", ".py", ".md", ".sh"))
               and "third_party" not in f and "/logs/" not in f)
parts = []
for f in files:
    try: parts.append(f"=== FILE {f} ===\n" + open(os.path.join(REPO, f), encoding="utf-8").read())
    except (UnicodeDecodeError, FileNotFoundError): pass
corpus = "\n\n".join(parts).replace("\uff5c", "|")   # no special-token strings inside the text
tok = Tokenizer.from_file(os.environ.get("V41_TOKENIZER", os.path.join(SRC, "tokenizer.json")))
enc = tok.encode(corpus, add_special_tokens=False)
Q = ("\n\n=== END OF FILES ===\n\nThe text above is part of the source code and documentation of a CUDA inference server. "
     "Explain in detail how its single-token decode path works, step by step, naming the files and functions involved.")
def build(ntext):
    end = enc.offsets[ntext - 1][1] if ntext > 0 else 0
    p = encode_messages([{"role": "user", "content": corpus[:end] + Q}], "chat")
    return tok.encode(p, add_special_tokens=False).ids
meta = {"corpus_files": len(files), "corpus_chars": len(corpus), "corpus_tokens": len(enc.ids), "prompts": {}}
for T in targets:
    lo, hi = 0, len(enc.ids)
    if len(build(hi)) < T: raise SystemExit(f"corpus too small for {T}: {len(build(hi))}")
    while lo < hi:                       # largest text cut whose prompt <= T
        mid = (lo + hi + 1) // 2
        if len(build(mid)) <= T: lo = mid
        else: hi = mid - 1
    ids = build(lo)
    open(f"{out}/ids_{T}.txt", "w").write(" ".join(map(str, ids)))
    meta["prompts"][T] = {"prompt_tokens": len(ids), "text_tokens": lo, "first_ids": ids[:4], "last_ids": ids[-6:]}
    print(T, len(ids), ids[:3], ids[-4:])
json.dump(meta, open(f"{out}/ids_meta.json", "w"), indent=1)
