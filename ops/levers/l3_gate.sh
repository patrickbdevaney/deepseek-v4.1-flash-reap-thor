#!/usr/bin/env bash
# Lever 3 gate job (gate text: docs/levers/LEVER3_PLAN.md "Gate text", REGISTERED tick 168; plumbing checks P1/P2/P3
# registered tick 172). FP-0: queued behind v41-l3-train; every GPU step is its own gpuq job (one at a time).
#   systemd-run --user --unit=v41-l3-gate --working-directory=$HOME/deepseek-v4.1-flash-reap-thor \
#     -p StandardOutput=append:ops/logs/l3_gate.log -p StandardError=append:ops/logs/l3_gate.log bash ops/levers/l3_gate.sh
# Order: null check (best step 0 -> FAIL by construction) -> candidate build (CPU) -> P1+P2 (full_a held-out rows)
# -> P3 server equivalence (fallback: control re-run on the current server) -> item 2 L1 kl rows -> item 1 + guard L2
# suites -> kernelbench rescore -> item 3 8k AR speed. The verdict is computed by a separate CPU report step.
# Resumable: finished kl rows / L2 suite files / bench json are skipped on a rerun.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; V=/home/patrickd/v41-s5; W=/home/patrickd/models/v41-work
LOG=$R/ops/logs/l3_gate.log; PY="$R/.venv/bin/python -I"
export GPUQ_MIN_GIB=108 V41_BIN=$V/cuda/build/v41_decode V41_SRC=$W/fa/src_mirror PATH=/usr/local/cuda/bin:$PATH
log() { echo "[l3-gate] $(date -Is) $*" >> $LOG; }
dropc() { echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true; }
cpu() { systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 "$@"; }
OV=$W/thor/overlay_nvfp4_gptq; KU=$W/thor/KU312; G=$W/lever3/gate; CAND=$W/lever3/cand; NOOP=$W/lever3/cand_noop
CODE="gamedev.humanevalpack_rust mlsys.kernelbench_l1 quantum.qiskit_he_hard rtl.verilogeval_v2 rtl.rtllm"
GUARD="guard.ifeval guard.mmlu_pro guard.toolcall_parse guard.toolfmt"
cd $R; mkdir -p $G
sleep 30
while systemctl --user is-active -q v41-l3-train; do sleep 120; done
RES=$W/lever3/train/result.json
[ -f $RES ] || { log "STOP: no $RES (training did not finish)"; exit 1; }
BEST=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['best_step'])" $RES)
if [ "$BEST" = 0 ]; then
  echo "{\"verdict\": \"FAIL\", \"reason\": \"best step 0: no distinct candidate (null result, registered tick 172)\", \"ts\": \"$(date -Is)\"}" > $G/verdict.json
  log "NULL: best step 0 -> lever 3 FAIL by construction (registered tick 172); release proceeds with U312+GPTQ"; exit 0
fi
md5=$(md5sum $V41_BIN | cut -c1-12); [ "$md5" = ef6c59cd975d ] || { log "STOP: v41_decode md5 $md5 != control ef6c59cd975d"; exit 1; }
log "start: best step $BEST, v41_decode md5 $md5, v41_server md5 $(md5sum $V/cuda/build/v41_server | cut -c1-12)"

# ---- candidate build (CPU)
if [ ! -f $CAND/thor.json ]; then
  cpu $PY ops/levers/l3_candidate.py build --gains $W/lever3/train/best.safetensors --out $CAND >> $LOG 2>&1 || { log "STOP: candidate build"; exit 1; }
fi
[ -f $NOOP/thor.json ] || { cpu $PY ops/levers/l3_candidate.py build --noop --out $NOOP >> $LOG 2>&1 || { log "STOP: noop build"; exit 1; }; }

# ---- P1 + P2 (full_a held-out rows 10, 13)
kl() {  # kl ARM CKPT PANEL OUTROOT [ROWS]
  local rows=${5:-$($PY $V/ops/s5/s10_l1.py rows $3 2>/dev/null)}
  [ -n "$rows" ] || return 0
  log "kl $1 $3 rows $rows"
  dropc; V41_G3_OVERLAY=$OV V41_G3_PANEL=$3 V41_G3_OUT=$4 V41_G3_ROWS=$rows ops/zenith/gpuq.sh l3g-$1-$3 \
    $PY $V/ops/s5/s5_g3.py kl $1 $2 $2/keepset.json >> $LOG 2>&1
}
kl L3noop $NOOP full_a $G/p1/full_a 10,13 || { log "STOP kl L3noop"; exit 1; }
kl L3c $CAND full_a $W/lever2/ab/full_a 10,13 || { log "STOP kl L3c full_a"; exit 1; }
$PY ops/levers/l3_gate_check.py p12 $G/p1/full_a/L3noop/metrics $W/lever2/ab/full_a/L3c/metrics $W/lever2/ab/full_a/U312g/metrics 10,13 \
  > $G/p12.json 2>> $LOG || { log "STOP: P1/P2 FAIL $(cat $G/p12.json)"; exit 1; }
log "P1/P2 PASS $(cat $G/p12.json)"

# ---- P3 server equivalence (current v41_server vs the cached U312g.l2 rows)
CTRL=U312g
if [ ! -f $G/p3.json ]; then
  dropc; ops/zenith/gpuq.sh l3g-p3 ops/levers/l3_l2_arm.sh U312gP3 $KU $KU/keepset.json "rtl.rtllm guard.ifeval guard.toolfmt" 10 >> $LOG 2>&1 \
    || { log "STOP: P3 run failed"; exit 1; }
  $PY ops/levers/l3_gate_check.py p3 $W/eval_results/U312gP3.l2 $W/eval_results/U312g.l2 > $G/p3.json 2>> $LOG
fi
if python3 -I -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['pass'] else 1)" $G/p3.json; then
  log "P3 PASS $(cat $G/p3.json)"
else
  CTRL=U312gR
  log "P3 FAIL $(cat $G/p3.json) -> registered fallback: control re-run on the current server as $CTRL (gate suites)"
  dropc; ops/zenith/gpuq.sh l3g-ctrl ops/levers/l3_l2_arm.sh $CTRL $KU $KU/keepset.json "$CODE $GUARD" >> $LOG 2>&1 \
    || { log "STOP: control re-run failed"; exit 1; }
  dropc; ops/zenith/gpuq.sh l3g-ctrl-rescore $PY ops/eval/run.py rescore $W/eval_results/$CTRL.l2/mlsys.kernelbench_l1.jsonl >> $LOG 2>&1 \
    || { log "STOP: control kernelbench rescore"; exit 1; }
fi
echo "$CTRL" > $G/control_tag

# ---- item 2: held-out L1 rows (same panels as lever 2's U312g control)
for p in dsml50k old_confirm full_a full_b full_d full_e; do
  kl L3c $CAND $p $W/lever2/ab/$p || { log "STOP kl L3c $p"; exit 1; }
done

# ---- item 1 + guard suites (candidate), then the heavy-verifier kernelbench rescore with the server down
dropc; ops/zenith/gpuq.sh l3g-l2 ops/levers/l3_l2_arm.sh L3c $CAND $CAND/keepset.json "$CODE $GUARD" >> $LOG 2>&1 \
  || { log "STOP: candidate L2 run"; exit 1; }
if [ ! -s $W/eval_results/L3c.l2/mlsys.kernelbench_l1.rescored.jsonl ]; then
  dropc; ops/zenith/gpuq.sh l3g-rescore $PY ops/eval/run.py rescore $W/eval_results/L3c.l2/mlsys.kernelbench_l1.jsonl >> $LOG 2>&1 \
    || { log "STOP: kernelbench rescore"; exit 1; }
fi

# ---- item 3: 8k AR speed (control = KU312L1g_c8k_ar, same argv as the lever 1/2 arms)
I8=ops/logs/s0/ids/ids_8192.txt
if [ ! -f ops/logs/fa/bench/KU312L3c_c8k_ar.json ]; then
  log "speed KU312L3c_c8k_ar"
  dropc; FA_TIMEOUT=10h ops/zenith/gpuq.sh l3g-speed ops/fa/fa_arm.sh KU312L3c_c8k_ar $CAND $CAND/keepset.json 524288 $I8 256 3 "V41_SFX=0 DSV4_NVFP4_OVERLAY=$OV" "" >> $LOG 2>&1 \
    || { log "STOP speed"; exit 1; }
fi
log "done (control tag $CTRL); next: CPU report ops/levers/l3_report.py"
