#!/usr/bin/env bash
# Weekend GPU queue (owner 12-04 21:20: no idle GPU until Sunday afternoon, minimal Claude tokens). Runs after the
# coverage chain (v41-cov-chain) ends, whatever its outcome, each step as one gpuq job; a failed step is logged and the
# queue moves on. Log ops/logs/weekend_queue.log. Launch detached:
#   systemd-run --user --unit=v41-weekend --working-directory=$HOME/deepseek-v4.1-flash-reap-thor bash -c "exec ops/weekend_queue.sh < /dev/null"
#  1. lever 3 Gate-0 check 1: cuda layertime (STATE: needs a GPU gap after cov)              ~minutes
#  2. S10 L2 domain evals on the RECOMMENDED build U312 + GPTQ overlay (arm U312g; pairs with
#     U312 RTN / A192p.e2 by the same argv replay)                                               ~17 h (U312 RTN: 60,999 s)
#  3. KernelBench rescore of U312g (heavy verifier, server down)                                 ~1-2 h
#  4. long-context speed at 460k (server-track item a/b data, GPTQ overlay, AR and spec)        ~1-2 h
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; LOG=$R/ops/logs/weekend_queue.log
cd $R; export GPUQ_MIN_GIB=108
log() { echo "[weekend] $(date -Is) $*" >> $LOG; }
log "waiting for v41-cov-chain to end"
while systemctl --user is-active -q v41-cov-chain; do sleep 60; done
log "cov-chain ended (last: $(tail -1 ops/logs/cov_chain.log))"
OV=$W/thor/overlay_nvfp4_gptq
ops/zenith/gpuq.sh l3-layertime .venv/bin/python -I ops/levers/l3_d2_torch.py layertime --device cuda --layers 0,20,39 >> $LOG 2>&1 \
  && log "l3 layertime done ($W/lever3/d2_layertime_cuda.json)" || log "FAIL l3 layertime (continuing)"
V41_L2_OVERLAY=$OV ops/zenith/gpuq.sh s10-l2-U312g ops/s10_l2_arm.sh U312g $W/thor/KU312 $W/thor/KU312/keepset.json >> $LOG 2>&1 \
  && log "L2 U312g done" || log "FAIL L2 U312g (continuing)"
ops/zenith/gpuq.sh l2-rescore-U312g .venv/bin/python ops/eval/run.py rescore $W/eval_results/U312g.l2/mlsys.kernelbench_l1.jsonl >> $LOG 2>&1 \
  && log "rescore U312g done" || log "FAIL rescore U312g (continuing)"
I=ops/logs/s0/ids/ids_460000.txt
for m in "KU312g_c460k_ar|V41_SFX=0 DSV4_NVFP4_OVERLAY=$OV|" "KU312g_c460k_spec|DSV4_NVFP4_OVERLAY=$OV|--spec 3"; do
  IFS='|' read -r tag envs extra <<< "$m"
  [ -f ops/logs/fa/bench/$tag.json ] && continue
  FA_TIMEOUT=6h ops/zenith/gpuq.sh wk-$tag ops/fa/fa_arm.sh $tag $W/thor/KU312 $W/thor/KU312/keepset.json 524288 $I 256 1 "$envs" "$extra" >> $LOG 2>&1 \
    && log "speed $tag done" || log "FAIL speed $tag (continuing)"
done
log "done"
