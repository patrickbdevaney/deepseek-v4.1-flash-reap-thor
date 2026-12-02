#!/bin/bash
# Undo ops/park_build.sh <NAME>: copy each parked layer file back to NVMe, verify it against the parking manifest, replace the
# symlink. The Seagate copy is kept.
set -u
NAME=${1:?build name}
SRC=${A192_PARK_SRC:-$HOME/models/v41-work/thor/$NAME}
SUMS=${A192_PARK_SUMS:-$HOME/models/v41-work/park_$NAME.sha256}
L=${A192_PARK_LOG:-$HOME/deepseek-v4.1-flash-reap-thor/ops/logs/park_$NAME.log}
say(){ echo "== $(date +%FT%T) $*" | tee -a "$L"; }
todo=$(find "$SRC" -maxdepth 1 -type l -name 'layer-*.safetensors' | wc -l)
[ "$todo" -gt 0 ] || { say "restore: nothing parked"; exit 0; }
need=$(du -sL --apparent-size -BG "$SRC" | cut -f1 | tr -d G)
avail=$(df --output=avail -BG "$SRC" | tail -1 | tr -dc 0-9)
[ "$avail" -ge $((need + 10)) ] || { say "STOP: only ${avail}G free on NVMe, need ${need}G + 10"; exit 1; }
chmod u+w "$SRC" || exit 1
trap 'chmod a-w "$SRC"' EXIT
for f in "$SRC"/layer-*.safetensors; do
  [ -L "$f" ] || continue
  b=$(basename "$f")
  cp --no-preserve=mode,ownership "$f" "$SRC/.$b.part" || { say "STOP: copy back $b failed (symlink kept)"; exit 1; }
  want=$(grep -F "  $b" "$SUMS" | tail -1 | cut -d' ' -f1)
  got=$(sha256sum < "$SRC/.$b.part" | cut -d' ' -f1)
  [ -n "$want" ] && [ "$want" = "$got" ] || { say "STOP: $b verify failed (symlink kept)"; exit 1; }
  chmod a-w "$SRC/.$b.part" && mv -fT "$SRC/.$b.part" "$f" || { say "STOP: swap $b failed"; exit 1; }
  say "restored $b"
done
say "RESTORED (verified, read-only). NVMe free $(df -h / | tail -1 | awk '{print $4}')"
