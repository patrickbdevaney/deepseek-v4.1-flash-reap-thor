#!/usr/bin/env bash
# F-A G3 decode arm (ops/bench/s0_arm.sh with the checkpoint and keep-set as arguments). Run it through ops/zenith/gpuq.sh.
# One model load, --repeat R on one prompt: run 0 is the cold prefill, runs 1..R-1 reuse the resident prefix.
#   ops/fa/fa_arm.sh TAG CKPT KEEPSET SEQMAX IDS_FILE N REPEAT "ENV=.. ENV=.." "extra v41_decode args"
# Logs to ops/logs/fa/bench/TAG.{log,json,mem}; .mem = MemAvailable (KiB) every 1 s; a guard SIGTERMs the decoder (by
# PID) if MemAvailable < 2 GiB (unified memory: an OOM here can hard-reboot Thor).
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
export PATH=/usr/local/cuda/bin:$PATH
W=$HOME/models/v41-work; O=ops/logs/fa/bench; mkdir -p $O
tag=$1 ckpt=$2 keep=$3 seqmax=$4 ids=$5 n=$6 rep=$7 envs=${8:-} extra=${9:-}
BIN=${V41_BIN:-cuda/build/v41_decode}   # G3 of a D2 build: the s5-build engine (main lacks the D2 pool loader)
# 1214 SHIP: V41_ENGRAM_DIR (default the 1017 rows) and V41_FA_OVERLAY (default the 1017 RTN overlay; $envs still wins)
K="--ckpt $ckpt --keepset $keep --engram ${V41_ENGRAM_DIR:-$W/engram_rows}"
echo "[fa-arm] $tag start $(date -Is) ckpt $ckpt seqmax $seqmax ids $ids n $n rep $rep env [$envs] extra [$extra] bin md5 $(md5sum $BIN | cut -c1-12) MemAvailable $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB" | tee $O/$tag.log
env DSV4_NVFP4_OVERLAY=${V41_FA_OVERLAY:-$W/thor/overlay_nvfp4} $envs timeout ${FA_TIMEOUT:-4h} $BIN $K --seqmax $seqmax --ids-file $ids \
    --n $n --repeat $rep $extra --json $O/$tag.json >> $O/$tag.log 2>&1 &
pid=$!
: > $O/$tag.mem
while kill -0 $pid 2>/dev/null; do
  a=$(awk '/MemAvailable/{print $2}' /proc/meminfo); echo "$(date +%s) $a" >> $O/$tag.mem
  if [ "$a" -lt 2097152 ]; then echo "[fa-arm] GUARD: MemAvailable ${a} KiB < 2 GiB, SIGTERM $pid" | tee -a $O/$tag.log; kill $pid; fi
  sleep 1
done
wait $pid; rc=$?
minkb=$(awk 'NR==1||$2<m{m=$2} END{print m}' $O/$tag.mem)
echo "[fa-arm] $tag rc=$rc end $(date -Is) min MemAvailable $(awk -v k=$minkb 'BEGIN{printf "%.2f", k/1048576}') GiB" | tee -a $O/$tag.log
grep -E '\[v41\] run|tok/s mean|state|error|what\(\)' $O/$tag.log | tail -8
exit $rc
