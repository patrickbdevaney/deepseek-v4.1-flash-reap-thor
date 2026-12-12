#!/usr/bin/env bash
# D3 GPU verification driver (SPRINT_LOG 2026-12-08/09 "D3 = MoE CUDA fix + re-validation under the unchanged registered
# gguf_validate gate"). Run by the v41-gpu-chain item ops/gguf/fix_check.sh once $W/gguf/fix/READY exists (stdout is
# appended to ops/logs/gguf_fix.log by that wrapper). Everything that compiles or touches CUDA runs in gpuq jobs.
#   (a) gpuq gguf-fix-build: fork-pub -> branch v41-moe-cuda-fix (must contain FIX_COMMIT), build build-validate
#       (llama, llama-server; the dir validate.sh / serve_check.sh / logits_dump use; its only consumers are the
#       serial chain's gguf items), rebuild logits_dump, build + run test-backend-ops -o MUL_MAT_ID -p pool_dup
#       (CUDA0 vs CPU). A pool_dup FAILURE stops here (fix broken, gate not run); a test BUILD failure is logged and
#       the run continues (the registered gate decides, not the unit test). Full MUL_MAT_ID suite: reported only.
#   (b) gpuq gguf-fix-d3: logits_dump on CUDA (ngl 99) with D2's LD_DUMP set + ffn_moe_topk-0..3 on D2's 256 tokens
#       -> $D/d3_cuda.*; CPU report fix_d2_compare.py vs the EXISTING D2 CPU dump. Diagnostic, not a gate.
#   (c) the REGISTERED gguf_validate gate, scripts unchanged: v1 FAIL outputs moved (never deleted) to
#       $W/gguf/validate_v1_fail/, then ops/gguf/validate.sh (kl, own gpuq job) and serve_check.sh (gpuq gguf-serve).
set -uo pipefail
R=$HOME/deepseek-v4.1-flash-reap-thor; cd $R
W=$HOME/models/v41-work; D=$W/gguf/kl_diag; FX=$W/gguf/fix
GGUF=$W/gguf/full/DeepSeek-V4.1-Flash-1017-U312-GPTQ.gguf
F=llamacpp/fork-pub; B=$F/build-validate
BRANCH=v41-moe-cuda-fix; FIX_COMMIT=9d19db67f
say() { echo "[gguf-fix] $(date -Is) $*"; }
mkdir -p $FX
say "fix_check_gpu start; gguf $GGUF; branch $BRANCH (fix $FIX_COMMIT)"
[ -s $GGUF ] && [ ! -L $GGUF ] || { say "STOP: $GGUF missing or not a regular NVMe file (parked?)"; exit 2; }
[ -s $D/tokens.txt ] && [ -s $D/d2_cpu.meta ] || { say "STOP: D2 tokens/CPU dump missing in $D"; exit 2; }

# ---- (a) checkout + build + unit test (gpuq)
cat > $FX/gpu_a.sh <<EOS
set -uo pipefail
export PATH=/usr/local/cuda/bin:\$PATH
cd $R
echo "[gguf-fix] \$(date -Is) (a) checkout"
if [ -n "\$(git -C $F status --porcelain --untracked-files=no)" ]; then echo "[gguf-fix] STOP: $F has local changes"; exit 2; fi
git -C $F checkout -q $BRANCH || { echo "[gguf-fix] STOP: checkout $BRANCH failed"; exit 2; }
git -C $F merge-base --is-ancestor $FIX_COMMIT HEAD || { echo "[gguf-fix] STOP: HEAD lacks $FIX_COMMIT"; exit 2; }
echo "[gguf-fix] fork HEAD \$(git -C $F rev-parse --short=9 HEAD) (\$(git -C $F rev-parse --abbrev-ref HEAD))"
[ -f $B/CMakeCache.txt ] || { echo "[gguf-fix] STOP: $B not configured (validate.sh configures it; refusing to guess flags)"; exit 2; }
echo "[gguf-fix] \$(date -Is) (a) build llama + llama-server in $B"
nice -n 19 cmake --build $B -j 8 --target llama llama-server || { echo "[gguf-fix] STOP: build failed"; exit 3; }
g++ -O2 -std=c++17 ops/gguf/logits_dump.cpp -I$F/include -I$F/ggml/include -L$B/bin -lllama -lggml -lggml-base \
  -Wl,-rpath,\$(realpath $B/bin) -o $B/bin/logits_dump || { echo "[gguf-fix] STOP: logits_dump build failed"; exit 3; }
echo "[gguf-fix] \$(date -Is) (a) build test-backend-ops against $B libs"
if nice -n 19 g++ -O2 -std=c++17 $F/tests/test-backend-ops.cpp -I$F/ggml/include -L$B/bin -lggml -lggml-base -lpthread \
     -Wl,-rpath,\$(realpath $B/bin) -o $B/bin/test-backend-ops-fix; then
  echo "[gguf-fix] \$(date -Is) (a) unit test: MUL_MAT_ID pool_dup, CUDA0 vs CPU"
  $B/bin/test-backend-ops-fix test -o MUL_MAT_ID -p pool_dup -b CUDA0 > $FX/unit_pool_dup.log 2>&1; urc=\$?
  grep -E "FAIL|tests passed|Backend CUDA0" $FX/unit_pool_dup.log | tail -15
  echo "[gguf-fix] unit pool_dup rc=\$urc (log $FX/unit_pool_dup.log)"
  if grep -qE " 0/0 tests passed" $FX/unit_pool_dup.log; then
    echo "[gguf-fix] (a) unit test ran 0 pool_dup cases (filter/support): reported, not a stop"
  elif [ \$urc -ne 0 ] || grep -q ": FAIL" $FX/unit_pool_dup.log; then
    echo "[gguf-fix] STOP: pool_dup unit test FAILED on the fix branch; gate not run"; exit 4; fi
  echo "[gguf-fix] \$(date -Is) (a) reported only: full MUL_MAT_ID suite (regression read, not blocking)"
  timeout 1200 $B/bin/test-backend-ops-fix test -o MUL_MAT_ID -b CUDA0 > $FX/unit_mmid_all.log 2>&1
  echo "[gguf-fix] full MUL_MAT_ID rc=\$? fails=\$(grep -c 'FAIL' $FX/unit_mmid_all.log) \$(grep -E 'tests passed' $FX/unit_mmid_all.log | tail -1)"
else
  echo "[gguf-fix] (a) test-backend-ops BUILD FAILED: unit test skipped (reported); continuing to (b)/(c)"
fi
exit 0
EOS
say "(a) gpuq gguf-fix-build"
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh gguf-fix-build bash $FX/gpu_a.sh; rc=$?
say "(a) rc=$rc"
[ $rc -eq 0 ] || { say "STOP after (a)"; exit $rc; }

# ---- (b) D3 diagnostic dump on CUDA, compare with the existing D2 CPU dump (diagnostic only)
NAMES=attn_norm,q,qr,kv,attn_out_raw,attn_out,hc_attn_post,ffn_norm,ffn_moe_out,ffn_moe_out_healed,ffn_shexp,ffn_out,hc_out,engram_out
DUMP=$(for L in 0 1 2 3; do for n in ${NAMES//,/ }; do printf '%s-%d,' $n $L; done; done)ffn_moe_topk-0,ffn_moe_topk-1,ffn_moe_topk-2,ffn_moe_topk-3
cat > $FX/gpu_b.sh <<EOS
set -uo pipefail
cd $R
export LLAMA_ENGRAM_ROWFILE_DIR=$W/engram_rows
export LD_DUMP=$DUMP
rm -f $D/d3_cuda.f32 $D/d3_cuda.f32.*
$B/bin/logits_dump $GGUF $D/tokens.txt $D/d3_cuda.f32 99 > $D/d3_cuda.meta 2>&1; rc=\$?
echo "[gguf-fix] logits_dump cuda rc=\$rc dumps=\$(grep -c ' dump ' $D/d3_cuda.meta)"; tail -2 $D/d3_cuda.meta
exit \$rc
EOS
say "(b) gpuq gguf-fix-d3 (diagnostic dump, CUDA only)"
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh gguf-fix-d3 bash $FX/gpu_b.sh; rc=$?
say "(b) gpu rc=$rc"
if [ $rc -eq 0 ]; then
  CUDA_VISIBLE_DEVICES="" systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/gguf/fix_d2_compare.py 256
  say "(b) report rc=$? ($D/d3.json; diagnostic only, not a gate)"
else
  say "(b) dump failed: diagnostic missing, continuing to the registered gate"
fi

# ---- (c) registered gguf_validate gate, unchanged scripts; preserve v1 FAIL outputs first
V=$W/gguf/validate; V1=$W/gguf/validate_v1_fail
if [ -e $V1 ]; then
  say "(c) $V1 already exists (v1 preserved earlier); $V left as is"
elif [ -e $V ]; then
  mv $V $V1 && say "(c) moved v1 FAIL outputs $V -> $V1" || { say "STOP: could not move $V"; exit 5; }
fi
[ -s $V/verdict.json ] && { say "STOP: $V/verdict.json exists (would be a stale or v1 verdict); refusing to proceed"; exit 5; }
say "(c) validate.sh (kl part; its own gpuq job; log ops/logs/gguf_validate.log)"
bash ops/gguf/validate.sh $GGUF >> ops/logs/gguf_validate.log 2>&1; rc=$?
say "(c) validate.sh rc=$rc"
say "(c) serve_check.sh in gpuq gguf-serve (log ops/logs/gguf_serve.log)"
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh gguf-serve bash ops/gguf/serve_check.sh $GGUF >> ops/logs/gguf_serve.log 2>&1; rc2=$?
say "(c) serve rc=$rc2"
python3 -I - $V/verdict.json $V/serve_verdict.json <<'EOF'
import json, sys
for p in sys.argv[1:]:
    try:
        d = json.load(open(p))
    except Exception as e:  # noqa: BLE001
        print(f"[gguf-fix] {p}: unreadable ({e})"); continue
    if "G1" in d:
        print(f"[gguf-fix] KL verdict {d['verdict']}: G1 diff {d['G1']['diff']:.4f} (max {d['G1']['max']}) "
              f"kl32 gguf {d['G1']['kl32_gguf']:.4f} ctrl {d['G1']['kl32_ctrl']:.4f}; G2 top1 {d['G2']['top1_gguf']:.4f} "
              f"vs {d['G2']['top1_ctrl']:.4f}; per_panel {d.get('reported', {}).get('per_panel')}")
    else:
        cs = {k: (v.get('pass'), (v.get('response') or {}).get('choices', [{}])[0].get('finish_reason'))
              for k, v in d.get('cases', {}).items()}
        print(f"[gguf-fix] SERVE verdict {d.get('verdict')}: S1 {d.get('S1')} cases {cs}")
EOF
say "fix_check_gpu done (validate rc=$rc, serve rc=$rc2; fork-pub left on $BRANCH)"
[ $rc -eq 0 ] && [ $rc2 -eq 0 ]
