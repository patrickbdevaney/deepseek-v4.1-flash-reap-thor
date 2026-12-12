#!/usr/bin/env bash
# engine_batch step-6 check: the server scheduler (--slots), online B-1..B-4 + the n=1 regression.
# Queue it in $W/gpu_chain/queue.txt (run by v41-gpu-chain). Registered commit d53ae61 (REGC below) (branch engine-batch-s6,
# ~/v41-s5-batch); the rule below is the registration, written before any data.
#   build   v41_decode + v41_server in ~/v41-s5-batch/cuda, inside the gpuq lane, alone
#   three server sessions, one at a time, each its own gpuq job (load ~10 min each; never two servers at once):
#     ref5  the s5 server ($HOME/v41-s5/cuda/build/v41_server), default config: n=1 regression requests
#     s1    the s6 server, no --slots (= the g_lock path), V41_H2S_CHECK=1: the same n=1 regression requests, then
#           the batch-1 refs: 6 bench prompts greedy 256 tok (cache_prompt false) and seeds 1..8 x 6 prompts sampled
#           (T 1.0, top_p 0.95, 256 tok)
#     s4    the s6 server --slots 4, V41_H2S_CHECK=1: B-1 (press/chat00/code06/math12 concurrent), B-2 mid-run
#           admission (max_tokens 64/128/192/256 + agentic18 and long0 queued), width 1 through the scheduler,
#           B-3 (per seed: 6 sampled + 2 greedy co-tenants, seed-rotated order)
#   all sessions: KU312 + GPTQ overlay, seqmax 524288, V41_SFX=0, no --spec, thinking_mode "chat" pinned,
#   B requests cache_prompt false (full prefill in every arm).
#   verdict PASS iff
#     n1  s1 n=1 regression ids + prompt ids == ref5's, all 6 prompts
#     B-1 aggregate tok/s over the window where all 4 streams decode >= 1.4 x mean batch-1 tok/s (s1, same run)
#     B-2 every greedy stream (width 4, mid-run admission, width 1, B-3 greedy co-tenants) == its batch-1 ids
#         (prefix of the 256-token ref at its max_tokens) AND a queued stream's first token landed while an earlier
#         stream was still decoding (mid-run admission observed)
#     B-3 every seeded stream at batch 4 == its batch-1 ids (8 seeds x 6 prompts)
#     B-4 /metrics dsv4_h2s_check_rows >= 100 and dsv4_h2s_tv_max <= 2e-9 in the s4 session (V41_H2S_CHECK=1 samples
#         from the two-stage row as without the check); B-3 implies B-4 given the batch-1 sampler, both recorded
#   -> $W/engine_batch/s6check.json. FAIL = first_diff per row reported; no gate weakening.
# Log: ops/logs/batch_s6check.log (unit stdout); server logs ops/logs/batch_s6_<mode>.server.log.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
exec >>ops/logs/batch_s6check.log 2>&1
export PATH=/usr/local/cuda/bin:$PATH GPUQ_MIN_GIB=108
W=$HOME/models/v41-work; OUT=$W/engine_batch; mkdir -p $OUT
REGC=${S6_REGC:-d53ae61}   # the registered engine-batch-s6 commit; override only by re-registering
NEWD=$HOME/v41-s5-batch/cuda; REF=$HOME/v41-s5/cuda/build/v41_server; NEW=$NEWD/build/v41_server
CK=$W/thor/KU312; KS=$CK/keepset.json; OV=$W/thor/overlay_nvfp4_gptq; PY=.venv/bin/python
CL=ops/engine/batch_s6client.py; HP=ops/bench/heldout_prompts.jsonl; LZ=ops/bench/heldout/long_zenith.txt
SARGS="--ckpt $CK --keepset $KS --engram $W/engram_rows --seqmax 524288"
say() { echo "[batch-s6] $(date -Is) $*"; }

[ "$REGC" != UNSET ] || { say "STOP: S6_REGC (registered commit) not set"; exit 1; }
[ "$(git -C $HOME/v41-s5-batch rev-parse --abbrev-ref HEAD)" = engine-batch-s6 ] || { say "STOP: worktree not on engine-batch-s6"; exit 1; }
NC=$(git -C $HOME/v41-s5-batch rev-parse --short=7 HEAD); say "new commit $NC"
git -C $HOME/v41-s5-batch diff --quiet $REGC HEAD -- cuda || { say "STOP: cuda/ at $NC differs from registered $REGC"; exit 1; }
[ -z "$(git -C $HOME/v41-s5-batch status --porcelain --untracked-files=no)" ] || { say "STOP: worktree dirty"; exit 1; }
for f in $REF $CK/thor.json $KS $OV $W/engram_rows $CL $HP $LZ ops/zenith/gpuq.sh; do [ -e $f ] || { say "STOP: missing $f"; exit 1; }; done
pgrep -x v41_server >/dev/null && { say "STOP: a v41_server is already running"; exit 1; }

ops/zenith/gpuq.sh bs6-build bash -c "cd $NEWD && mkdir -p build/obj && bash scripts/build_v41.sh v41_decode && bash scripts/build_v41.sh v41_server" \
  || { say "STOP: build failed"; exit 1; }
say "build done: new server md5 $(md5sum $NEW | cut -c1-12), ref server md5 $(md5sum $REF | cut -c1-12)"

sess() { # mode bin envs
  local j=$OUT/s6_$1.json
  if [ -f $j ] && $PY -I -c "import json,sys; sys.exit(0 if json.load(open('$j')).get('ok') else 1)"; then say "$1 exists (ok), skip"; return 0; fi
  ops/zenith/gpuq.sh bs6-$1 env DSV4_NVFP4_OVERLAY=$OV V41_SFX=0 $3 timeout 4h $PY -I $CL session --mode $1 --bin $2 \
    --out $j --log ops/logs/batch_s6_$1.server.log --server-args "$SARGS"
  say "$1 rc=$?"
}
sess ref5 $REF ""
sess s1   $NEW "V41_H2S_CHECK=1"
sess s4   $NEW "V41_H2S_CHECK=1"

$PY -I $CL verdict --dir $OUT --out $OUT/s6check.json
say "done"
