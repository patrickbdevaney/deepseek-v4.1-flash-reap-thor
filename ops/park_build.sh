#!/bin/bash
# Park a build's layer files to the Seagate: ops/park_build.sh <NAME> (run inside a gpuq turn so no other job
# starts or calls sync meanwhile). Every path keeps working: each layer-*.safetensors becomes a symlink to its verified
# Seagate copy, the other files (globals, mtp, vision: shared by hardlink with the other build) stay on NVMe.
# Reading works through the symlinks but at HDD speed; speed jobs need ops/restore_build.sh <NAME> first.
# Per file: copy to .part -> sha256 of NVMe source vs read-back of the copy -> rename -> atomic symlink swap.
# Resumable: files that are already symlinks are skipped. A192_PARK_SRC / _DST / _SUMS are for tests.
set -u
NAME=${1:?build name}
SRC=${A192_PARK_SRC:-$HOME/models/v41-work/thor/$NAME}
DST=${A192_PARK_DST:-/media/patrickd/Seagate Portable Drive/v41_1017_parked/$NAME}
SUMS=${A192_PARK_SUMS:-$HOME/models/v41-work/park_$NAME.sha256}
L=${A192_PARK_LOG:-$HOME/deepseek-v4.1-flash-reap-thor/ops/logs/park_$NAME.log}
say(){ echo "== $(date +%FT%T) $*" | tee -a "$L"; }
if [ -z "${A192_PARK_SRC:-}" ]; then
  grep -q 'FA206 DONE' "$HOME/models/v41-work/fa/STATUS" || { say "STOP: F-A not DONE"; exit 1; }
  mountpoint -q "/media/patrickd/Seagate Portable Drive" || { say "STOP: Seagate not mounted"; exit 1; }
fi
for p in $(pgrep -x v41_decode; pgrep -x v41_server); do say "STOP: engine pid $p running"; exit 1; done
mkdir -p "$DST" || { say "STOP: mkdir failed"; exit 1; }
need=$(du -s --apparent-size -BG "$SRC" | cut -f1 | tr -d G)
avail=$(df --output=avail -BG "$DST" | tail -1 | tr -dc 0-9)
[ "$avail" -ge $((need + 20)) ] || { say "STOP: only ${avail}G on destination"; exit 1; }
chmod u+w "$SRC" || exit 1
trap 'chmod a-w "$SRC"' EXIT
n=0
for f in "$SRC"/layer-*.safetensors; do
  [ -L "$f" ] && continue
  b=$(basename "$f")
  [ "$(stat -c %h "$f")" = 1 ] || { say "STOP: $b has other hardlinks"; exit 1; }
  a=$(sha256sum < "$f" | cut -d' ' -f1)
  cp --no-preserve=mode,ownership "$f" "$DST/$b.part" || { say "STOP: copy $b failed (source kept)"; exit 1; }
  sync -d "$DST/$b.part" || { say "STOP: sync $b failed (source kept)"; exit 1; }
  dd if="$DST/$b.part" iflag=nocache count=0 status=none   # drop it from the page cache so the hash reads the disk
  c=$(sha256sum < "$DST/$b.part" | cut -d' ' -f1)
  [ "$a" = "$c" ] || { say "STOP: $b sha256 mismatch $a != $c (source kept)"; exit 1; }
  mv -T "$DST/$b.part" "$DST/$b" || { say "STOP: rename $b failed (source kept)"; exit 1; }
  echo "$a  $b" >> "$SUMS"
  ln -s "$DST/$b" "$SRC/.$b.lnk" && mv -fT "$SRC/.$b.lnk" "$f" || { say "STOP: link swap $b failed"; exit 1; }
  n=$((n+1)); say "parked $b"
done
say "PARKED $n file(s). NVMe free $(df -h / | tail -1 | awk '{print $4}')"
