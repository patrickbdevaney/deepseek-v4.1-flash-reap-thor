#!/usr/bin/env bash
# Full U312+GPTQ GGUF (thor2gguf write), owner 12-07 "start it immediately". CPU lane, MemoryMax 6G.
# Writes .partial, renames on rc=0, then sha256. Log: ops/logs/gguf_convert.log
set -euo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
OUT=~/models/v41-work/gguf/full/DeepSeek-V4.1-Flash-1017-U312-GPTQ.gguf
echo "[convert] $(date -Is) start; NVMe free $(df -BG --output=avail / | tail -1)"
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 python3 -I ops/gguf/thor2gguf.py write --out "$OUT.partial"
mv "$OUT.partial" "$OUT"
echo "[convert] $(date -Is) written $(stat -c%s "$OUT") B; NVMe free $(df -BG --output=avail / | tail -1)"
sha256sum "$OUT" > "$OUT.sha256"
echo "[convert] $(date -Is) done rc=0 sha256 $(cut -c1-16 "$OUT.sha256")"
