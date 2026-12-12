"""Add the U312 recommendation note to the top of the four public A192 cards (STATE step 4b; owner 2026-11-28:
"add a top note recommending U312 ... change nothing else").

The note goes right below the card's first H1 line. The script asserts the edit is a pure insertion (old card ==
new card with the note block removed) and is idempotent (a card that already has the marker is skipped).
  .venv/bin/python -I ops/release/a192_card_notes.py --dry-run     # prints the new top of each card
  .venv/bin/python -I ops/release/a192_card_notes.py               # uploads
"""
import argparse
import sys
import tempfile
from pathlib import Path

REPOS = ["patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-MXFP4", "patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-Thor",
         "patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF", "patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-domain-masks"]
MARK = "<!-- u312-recommendation 2026-12-02 -->"
NOTE = f"""{MARK}
> **Recommended Thor build (2026-12-02): [DeepSeek-V4.1-Flash-1017-U312-Thor](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor).**
> In the pre-registered S10 evaluation (measured on Jetson AGX Thor), U312 beat this REAP192 family's Thor build (A192) on every measure of closeness to the
> unpruned model: L1 kl32 0.490 vs 0.764 (69 held-out rows), tool-call decision-token kl32 0.0649 vs 0.1469 (2,122 held-out calls). It also passed more
> free-running tasks (pooled domain pass rate 0.460 vs 0.407 over 1,922 items, McNemar p 8.4e-08; guard 0.816 vs 0.744).
> Its regression: it loops more on long code generation (truncation 0.163 vs 0.116; KernelBench L1 0.18 vs 0.32).
> U312 runs only on the Thor CUDA server; there is no U312 GGUF. Details: [S10 write-up](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor/blob/main/docs/S10_WRITEUP.md),
> [scores](https://huggingface.co/datasets/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-eval-scores).
"""


def insert(card: str) -> str:
    lines = card.splitlines(keepends=True)
    # first H1 after any YAML front matter
    i, fm = 0, lines[0].strip() == "---" if lines else False
    if fm:
        i = 1 + next(k for k, l in enumerate(lines[1:]) if l.strip() == "---") + 1
    h1 = next(k for k in range(i, len(lines)) if lines[k].startswith("# "))
    new = "".join(lines[:h1 + 1]) + "\n" + NOTE + "".join(lines[h1 + 1:])
    assert new.replace("\n" + NOTE, "", 1) == card, "not a pure insertion"
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    h = HfApi()
    for r in REPOS:
        with tempfile.TemporaryDirectory() as td:
            p = Path(hf_hub_download(r, "README.md", local_dir=td))
            card = p.read_text()
            if MARK in card:
                print(f"{r}: note already present, skipped")
                continue
            new = insert(card)
            if a.dry_run:
                print(f"== {r}\n" + "\n".join(new.splitlines()[:40]))
                continue
            out = Path(td) / "README.new.md"
            out.write_text(new)
            h.upload_file(path_or_fileobj=str(out), path_in_repo="README.md", repo_id=r,
                          commit_message="Card: add a note recommending U312-Thor (S10 results); nothing else changed")
            print(f"{r}: note added")


if __name__ == "__main__":
    sys.exit(main())
