#!/usr/bin/env bash
# FP-9 (informational): requant error of every D2 IQ2 slot (all layers, all experts) with the wired-in
# py+imat quantizer (nsig 5 = the write path), vs the D2 dequant and vs the teacher MXFP4 master.
# CPU only; run inside a MemoryMax scope / unit. Resumable: skips layers whose json exists.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-$HOME/models/v41-work/gguf/requant_all}
mkdir -p "$OUT"
for L in $(seq 0 39); do
  [ -s "$OUT/L$L.json" ] && { echo "[rq-all] L$L exists, skip"; continue; }
  echo "[rq-all] $(date -Iseconds) L$L start"
  .venv/bin/python ops/gguf/thor2gguf.py requant1 --layer "$L" --all-experts --master --nsig 5 \
      --arms py+imat --json "$OUT/L$L.tmp.json"
  if [ -s "$OUT/L$L.tmp.json" ]; then mv "$OUT/L$L.tmp.json" "$OUT/L$L.json"; else echo '[]' > "$OUT/L$L.json"; fi
done
echo "[rq-all] $(date -Iseconds) done rc=0"
