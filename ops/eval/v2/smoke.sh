#!/usr/bin/env bash
# GPU-chain item: live smoke of the eval driver (not eval data). Launch B: 1 GPQA item cut at 512 tokens (continuation
# path not needed), 1 BFCL item, 1 DocVQA item. Launch C: does seqmax 1M load with spec 3, plus 1 AA-LCR item.
cd /home/patrickd/deepseek-v4.1-flash-reap-thor
ops/eval/v2/launch.sh B smoke; b=$?
ops/eval/v2/launch.sh C smoke; c=$?
echo "[eval-smoke] $(date -Is) B rc=$b C rc=$c"
[ $b = 0 ] && [ $c = 0 ]
