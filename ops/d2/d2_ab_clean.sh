#!/usr/bin/env bash
# Clean rounds of the D2 item 1 A/B (ops/d2/d2_ab.sh rounds 1-3 ran beside the F-A alloc CPU job).
#   setsid nohup ops/d2/d2_ab_clean.sh OUTDIR FIRST LAST > log 2>&1 < /dev/null &
# One gpuq job per round, queued serially (never two waiting). Waits for no fa.py alloc / s5 CPU job BEFORE queueing;
# because the wait for the lane can be long, the host state is ALSO recorded inside the job, before and after every
# arm (load, competing processes): a round is "clean" by that record, not by this script's intention.
set -uo pipefail
OUT=${1:?outdir}; FIRST=${2:?first round}; LAST=${3:?last round}
GPUQ=$HOME/deepseek-v4.1-flash-reap-thor/ops/zenith/gpuq.sh
export GPUQ_MIN_GIB=108
[ -x "$OUT/round.sh" ] || { echo "no $OUT/round.sh (run d2_ab.sh first)"; exit 1; }
cat > "$OUT/round_rec.sh" <<'EOR'
#!/usr/bin/env bash
set -uo pipefail
r=$1; shift
D=$(dirname "$(readlink -f "$0")")
host() { echo "$(date -Is) round $r $1: load $(cut -d' ' -f1-3 /proc/loadavg) avail_kb $(awk '/^MemAvailable/{print $2}' /proc/meminfo)"
         ps -eo pcpu,rss,args --sort=-pcpu | grep -v "[v]41_decode" | awk 'NR>1 && $1>20' | cut -c1-110 | head -4; }
for a in "$@"; do host "before $a" >> "$D/host.log"; "$D/round.sh" $r $a; host "after $a" >> "$D/host.log"; done
EOR
chmod +x "$OUT/round_rec.sh"
ORD=("a0k a0 a1 a1p1 a2" "a1 a2 a0k a1p1 a0" "a1p1 a0 a2 a0k a1")
for r in $(seq "$FIRST" "$LAST"); do
    while pgrep -f "[f]a.py alloc" >/dev/null || pgrep -f "[s]5_build.py" >/dev/null; do sleep 30; done
    $GPUQ d2ab-r$r timeout 840 "$OUT/round_rec.sh" $r ${ORD[$(((r - 1) % 3))]}
    echo "[d2ab] round $r gpuq rc=$?"
done
