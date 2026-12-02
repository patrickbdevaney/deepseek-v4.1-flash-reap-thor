#!/usr/bin/env bash
# D2 integration item 5: full-model wiring test (detached; every arm is its own gpuq job, < 15 min each).
#   setsid nohup ops/d2/d2_wiring.sh OUTDIR > OUTDIR/driver.log 2>&1 &
# arm 0k A192 with V41_KQT=0: every K-quant unit on k_kqm (the md5 control; pools run k_kqm at every M, while the
#        default prefill puts units of >= 9 tokens on tcgen05 k_kqt, which is tolerance-gated, not bitwise)
# arm 0  A192 default (k_kqt prefill): the production reference, recorded only
# arm 1  A192 + V41_D2_SIDECAR side_arm1: 3 K-quant pools per layer + the 384-row teacher gate with the resident
#        mask slot_of -> MUST be md5-identical to arm 0k (no-spec AND every spec K)
# arm 2  A192 + side_arm2: layers 5 and 20 carry D2_IQ2_XXS / D2_IQ2_XS / D2_IQ1_M experts and one tier rung (lossy:
#        no md5 vs arm 0); gates: spec == AR identity for K = 1..4 (verify widths M = 2..5), --repeat determinism,
#        decode == prefill consistency; the telemetry ring is dumped (192 of 384 rows resident)
# Each run: printing-press chat (the zenith prompt), --n 256, --seqmax 4096, --spec-sweep 1,2,3,4.
set -uo pipefail
OUT=${1:?outdir}; mkdir -p "$OUT"
WT=/home/patrickd/v41-d2; W=$HOME/models/v41-work
BIN=$WT/cuda/build/v41_decode; GPUQ=$HOME/deepseek-v4.1-flash-reap-thor/ops/zenith/gpuq.sh
K="--ckpt $W/thor/A192 --keepset $W/s04/keepset.json --engram $W/engram_rows"
P="Write a short paragraph about the history of the printing press."
export GPUQ_MIN_GIB=108
run() {  # run <tag> <env...> -- <extra args>
    local tag=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    $GPUQ d2w-$tag timeout 840 env "${envs[@]}" $BIN $K --chat "$P" --seqmax 4096 "$@" --json $OUT/$tag.json > $OUT/$tag.log 2>&1
    echo "[d2w] $tag rc=$?" | tee -a $OUT/$tag.log
}
run a0k V41_KQT=0 -- --n 256 --spec-sweep 1,2,3,4
run a0 V41_D2_WIRING=0 -- --n 256 --spec-sweep 1,2,3,4
run a1 V41_D2_SIDECAR=$WT/work-d2/side_arm1 -- --n 256 --spec-sweep 1,2,3,4
# arm 2's sidecar is quantized on the CPU (d2_convert.py sidecar --d2-layers 5 20); wait for it
until grep -q "arm2 rc=0" $WT/work-d2/side_arm2.log 2>/dev/null; do grep -q "arm2 rc=[1-9]" $WT/work-d2/side_arm2.log 2>/dev/null && { echo "[d2w] side_arm2 FAILED"; exit 1; }; sleep 60; done
run a2 V41_D2_SIDECAR=$WT/work-d2/side_arm2 V41_ROUTE_TELE=4096 V41_ROUTE_TELE_OUT=$OUT/a2_tele.bin -- --n 256 --spec-sweep 1,2,3,4
run a2r V41_D2_SIDECAR=$WT/work-d2/side_arm2 -- --n 128 --repeat 3 --consistency 16
python3 -I $WT/ops/d2/d2_wiring_cmp.py $OUT | tee $OUT/summary.txt
