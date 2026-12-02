#!/usr/bin/env bash
# Sprint 11-24: pause the S1 chain after full_b so the F-A (K208 Q2_K) build gets the GPU lane. Remove $S/HOLD to resume c..e.
S=$HOME/models/v41-work/s1
until grep -q 'full_b start' ops/logs/s1/chain_full.log; do sleep 120; done
touch $S/HOLD; echo "[hold] $(date -Is) HOLD set after full_b start (sprint: F-A build next; rm $S/HOLD to resume c..e)" >> ops/logs/s1/chain_full.log
