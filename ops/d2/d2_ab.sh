#!/usr/bin/env bash
# D2 open item 1: repeated A/B of the pooled-arm decode slowdown (item 5 single runs: no-spec 19.25 tok/s on
# arm 0k vs 17.95 on arm 1 and 18.16 on arm 2; arm 0, whose decode kernels equal arm 0k's, ran 18.18).
#   setsid nohup ops/d2/d2_ab.sh OUTDIR > OUTDIR/driver.log 2>&1 < /dev/null &
# Arms (all A192, the item 5 sidecars, the same v41_decode binary, md5 recorded):
#   a0k   V41_KQT=0                         k_kqm control (single format per layer, 192-row gate)
#   a0    default                           k_kqt prefill; decode kernels identical to a0k
#   a1    side_arm1                         3 K-quant pools per layer + 384-row teacher gate with slot_of mask
#   a1p1  side_arm1p1 (--pools 1)           1 pool per layer + the same 384-row masked gate: isolates the router
#   a2    side_arm2                         a1 + D2 / rung slots in layers 5 and 20 (lossy)
# 3 rounds; each round is ONE gpuq job (5 processes, < 15 min) and the arm order rotates per round, so drift
# and warm-up cannot alias with an arm. Each process: printing-press chat, --n 256 no-spec, --repeat 3.
# The process (not the in-process repeat) is the unit of replication: per arm n = 3 process means.
set -uo pipefail
OUT=${1:?outdir}; mkdir -p "$OUT"
W=$HOME/models/v41-work
BIN=${D2AB_BIN:-$HOME/v41-d2/cuda/build/v41_decode}
GPUQ=$HOME/deepseek-v4.1-flash-reap-thor/ops/zenith/gpuq.sh
S1=$HOME/v41-d2/work-d2/side_arm1; S1P1=$HOME/v41-s5/work-s5/side_arm1p1; S2=$HOME/v41-d2/work-d2/side_arm2
for d in "$S1" "$S1P1" "$S2"; do [ -f "$d/pools.json" ] || { echo "[d2ab] missing sidecar $d"; exit 1; }; done
md5sum "$BIN" | tee "$OUT/binary.md5"
export GPUQ_MIN_GIB=108
cat > "$OUT/round.sh" <<EOF
#!/usr/bin/env bash
# one round: run the arms in the order given (each a separate process)
set -uo pipefail
r=\$1; shift
K="--ckpt $W/thor/A192 --keepset $W/s04/keepset.json --engram $W/engram_rows"
P="Write a short paragraph about the history of the printing press."
for a in "\$@"; do
  case \$a in
    a0k)  E="V41_KQT=0" ;;
    a0)   E="V41_D2_WIRING=0" ;;
    a1)   E="V41_D2_SIDECAR=$S1" ;;
    a1p1) E="V41_D2_SIDECAR=$S1P1" ;;
    a2)   E="V41_D2_SIDECAR=$S2" ;;
  esac
  timeout 280 env \$E $BIN \$K --chat "\$P" --seqmax 4096 --n 256 --repeat 3 --json $OUT/r\${r}_\$a.json > $OUT/r\${r}_\$a.log 2>&1
  echo "[d2ab] round \$r \$a rc=\$?" | tee -a $OUT/rounds.log
done
EOF
chmod +x "$OUT/round.sh"
ORD=("a0k a0 a1 a1p1 a2" "a1 a2 a0k a1p1 a0" "a1p1 a0 a2 a0k a1")
for r in 1 2 3; do
    $GPUQ d2ab-r$r timeout 840 "$OUT/round.sh" $r ${ORD[$((r - 1))]}
    echo "[d2ab] round $r gpuq rc=$?"
done
python3 -I "$(dirname "$(readlink -f "$0")")/d2_ab_cmp.py" "$OUT" | tee "$OUT/summary.txt"
