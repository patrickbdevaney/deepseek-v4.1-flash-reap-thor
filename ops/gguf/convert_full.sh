#!/usr/bin/env bash
# Full U312+GPTQ GGUF (thor2gguf write), owner 12-07 "start it immediately". CPU lane, MemoryMax 6G.
# Writes .partial, renames on rc=0, then sha256. Log: ops/logs/gguf_convert.log
set -euo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
# 1214 SHIP: V41_GGUF_NAME / V41_GGUF_OUT (+ T2G_WORK / T2G_OVERLAY / T2G_DONOR for thor2gguf); defaults = 1017.
# gguf/full is a symlink onto the Seagate: a 1214 run must set V41_GGUF_OUT on the NVMe (never write the Seagate).
NAME=${V41_GGUF_NAME:-DeepSeek-V4.1-Flash-1017-U312-GPTQ}
OUT=${V41_GGUF_OUT:-$HOME/models/v41-work/gguf/full/$NAME.gguf}
case $(realpath -m "$OUT") in /media/*) [ -z "${V41_GGUF_OUT:-}" ] || { echo "[convert] refusing $OUT (removable media)"; exit 2; } ;; esac
mkdir -p "$(dirname "$OUT")"
echo "[convert] $(date -Is) start; NVMe free $(df -BG --output=avail / | tail -1)"
systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 python3 -I ops/gguf/thor2gguf.py write --out "$OUT.partial"
mv "$OUT.partial" "$OUT"
echo "[convert] $(date -Is) written $(stat -c%s "$OUT") B; NVMe free $(df -BG --output=avail / | tail -1)"
sha256sum "$OUT" > "$OUT.sha256"
echo "[convert] $(date -Is) done rc=0 sha256 $(cut -c1-16 "$OUT.sha256")"
