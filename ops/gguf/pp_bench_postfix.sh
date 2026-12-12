#!/usr/bin/env bash
# GGUF post-fix speed (REPORTED, NOT a gate; registered SPRINT_LOG tick 210, 2026-12-09, before data).
# Question: did the D3 MoE MMQ fix (fork v41-moe-cuda-fix @9d19db67f: tile grid sized n_tokens*n_expert_used) cost
# prefill speed? Exactly the H2H-ISTA (b) bench (pre-fix: pp512 124.7 +- 0.4, tg128 9.0 +- 0.1) plus pp2048:
#   llama-bench -m U312 GGUF -ngl 99 -p 512,2048 -n 128 -r 3 -o json, LLAMA_ENGRAM_ROWFILE_DIR=$W/engram_rows.
# Runs on the NVMe copy while it still exists (gguf_park_after_fix deletes it only after the Seagate sha verifies;
# an open mmap stays valid after unlink). Skips (rc 0, no data) if the NVMe copy is already gone or a symlink.
# Waits for v41-batch-s5check to finish; the GPU part goes through gpuq (flock lane).
#   systemd-run --user --unit=v41-gguf-ppbench --working-directory=REPO bash ops/gguf/pp_bench_postfix.sh
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
exec >>ops/logs/gguf_ppbench.log 2>&1
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
W=$HOME/models/v41-work; OUT=$W/gguf/ppbench_postfix; F=llamacpp/fork-pub; B=$F/build-validate
GGUF=$W/gguf/full/DeepSeek-V4.1-Flash-1017-U312-GPTQ.gguf
say() { echo "[ppbench] $(date -Is) $*"; }
say "start"
while systemctl --user is-active -q v41-batch-s5check; do sleep 60; done
[ -f "$GGUF" ] && [ ! -L "$GGUF" ] || { say "SKIP: NVMe GGUF gone or symlink (parked); bench must read the Seagate copy"; exit 0; }
[ "$(git -C $F rev-parse --abbrev-ref HEAD)" = v41-moe-cuda-fix ] || { say "STOP: fork not on v41-moe-cuda-fix"; exit 1; }
git -C $F merge-base --is-ancestor 9d19db67f HEAD || { say "STOP: fork HEAD lacks 9d19db67f"; exit 1; }
mkdir -p $OUT
[ -s $OUT/bench.json ] && { say "already done"; exit 0; }
ops/zenith/gpuq.sh gguf-ppbench bash -c "
  nice -n 19 cmake --build $B -j 8 --target llama-bench || exit 3
  [ -f '$GGUF' ] || { echo 'GGUF gone before bench'; exit 4; }
  LLAMA_ENGRAM_ROWFILE_DIR=$W/engram_rows $B/bin/llama-bench -m '$GGUF' -ngl 99 -p 512,2048 -n 128 -r 3 -o json \
    > $OUT/bench.json.tmp 2> $OUT/bench.stderr.log && mv $OUT/bench.json.tmp $OUT/bench.json"
rc=$?
say "done rc=$rc"
[ -s $OUT/bench.json ] && python3 -I -c "
import json,sys
for r in json.load(open(sys.argv[1])):
    print(f\"  n_prompt {r['n_prompt']} n_gen {r['n_gen']}: {r['avg_ts']:.1f} +- {r['stddev_ts']:.1f} tok/s\")
" $OUT/bench.json
exit $rc
