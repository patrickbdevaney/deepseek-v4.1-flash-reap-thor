#!/usr/bin/env bash
# Tick 214 (2026-12-09) OPS FIX, no gate change: gate0's g0-prep Engram re-gather (s03_saliency unit engram) wrote its
# memmapped L*_vals/L*_scales.npy + ledger into $W/s1/s03_cov_{a,b,c} -> Seagate (ntfs-3g fuse, SMR). Random 4 KB
# writeback ran at ~60 IOPS / ~0.3 MB/s: cov_a L1 (0.55 GB) took 3.4 h, the remaining 5 layer gathers ~17 h with the
# GPU lane held. This relocates each chunk's s03 dir to NVMe:
#   $W/gate0/s03_nvme/s03_<tag>/   real dir: s03_ledger.json (copied), engram/hash.npy (copied + cmp), every other child
#                                  of the Seagate dir as a symlink to it (teacher etc. read-only, unchanged bytes)
#   $W/s1/s03_<tag>                symlink swapped to the NVMe dir (old target recorded in relocate.json)
# then runs the UNCHANGED ops/levers/gate0.sh (g0_prep regathers into NVMe; gate0.py reads through the same path).
# Idempotent: a tag already relocated is skipped. Output bytes are the same code's output; only the directory moves.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/gate0.log
N=$W/gate0/s03_nvme
cd $R
log() { echo "[gate0-nvme] $(date -Is) $*" | tee -a $LOG; }
mkdir -p $N
for tag in cov_a cov_b cov_c; do
  L=$W/s1/s03_$tag; D=$N/s03_$tag
  tgt=$(readlink "$L")
  if [ "$tgt" = "$D" ]; then log "$tag: already on NVMe"; continue; fi
  case "$tgt" in "/media/patrickd/Seagate Portable Drive/"*) ;; *) log "STOP: $L -> '$tgt' unexpected"; exit 1;; esac
  rm -rf "$D.tmp"; mkdir -p "$D.tmp/engram"
  for e in "$tgt"/*; do
    b=$(basename "$e")
    case "$b" in engram|s03_ledger.json) ;; *) ln -s "$e" "$D.tmp/$b";; esac
  done
  [ -s "$tgt/s03_ledger.json" ] || { log "STOP: $tag no ledger"; exit 1; }
  cp "$tgt/s03_ledger.json" "$D.tmp/s03_ledger.json"
  cp "$tgt/engram/hash.npy" "$D.tmp/engram/hash.npy" && cmp "$tgt/engram/hash.npy" "$D.tmp/engram/hash.npy" \
    || { log "STOP: $tag hash.npy copy/cmp failed"; exit 1; }
  printf '{"tag": "%s", "old_target": "%s", "ts": "%s"}\n' "$tag" "$tgt" "$(date -Is)" > "$D.tmp/relocate.json"
  mv -T "$D.tmp" "$D"
  ln -sfn "$D" "$L.new" && mv -T "$L.new" "$L"
  log "$tag: s03 dir -> NVMe $D (was $tgt); children: $(ls $D | tr '\n' ' ')"
done
log "relocation done; running unchanged ops/levers/gate0.sh"
exec bash ops/levers/gate0.sh
