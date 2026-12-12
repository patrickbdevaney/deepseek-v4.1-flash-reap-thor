#!/usr/bin/env bash
# gguf_validate FAIL diagnosis D2 (registered SPRINT_LOG 2026-12-08 tick 201; diagnostic, not a gate). Queue item of
# v41-gpu-chain (serial), before gguf_park. One gpuq job: logits_dump (already built by D1 in build-validate) on the
# same 256 tokens (D1 tokens.txt), CUDA then CPU, dumping layers 0-3 intermediates; then CPU report kl_diag2.py.
set -uo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
W=$HOME/models/v41-work; D=$W/gguf/kl_diag; GGUF=$W/gguf/full/DeepSeek-V4.1-Flash-1017-U312-GPTQ.gguf; N=256
exec >> ops/logs/gguf_kl_diag.log 2>&1
[ -s $D/d2.json ] && { echo "[kl-diag2] done already"; exit 0; }
[ -s $D/tokens.txt ] || { echo "[kl-diag2] STOP no D1 tokens.txt"; exit 2; }
echo "[kl-diag2] $(date -Is) start"
NAMES=attn_norm,q,qr,kv,attn_out_raw,attn_out,hc_attn_post,ffn_norm,ffn_moe_out,ffn_moe_out_healed,ffn_shexp,ffn_out,hc_out,engram_out
DUMP=$(for L in 0 1 2 3; do for n in ${NAMES//,/ }; do printf '%s-%d,' $n $L; done; done)
cat > /tmp/v41_kl_diag2_gpu.sh <<EOS
set -euo pipefail
cd ~/deepseek-v4.1-flash-reap-thor
B=llamacpp/fork-pub/build-validate
export LLAMA_ENGRAM_ROWFILE_DIR=$W/engram_rows
export LD_DUMP=$DUMP
for a in cuda cpu; do
  ngl=0; [ \$a = cuda ] && ngl=99
  rm -f $D/d2_\$a.f32 $D/d2_\$a.f32.*
  \$B/bin/logits_dump $GGUF $D/tokens.txt $D/d2_\$a.f32 \$ngl > $D/d2_\$a.meta 2>&1
  grep -c ' dump ' $D/d2_\$a.meta; tail -2 $D/d2_\$a.meta
done
EOS
GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh gguf-kl-diag2 bash /tmp/v41_kl_diag2_gpu.sh; rc=$?
echo "[kl-diag2] $(date -Is) gpu rc=$rc"
[ $rc -eq 0 ] || exit $rc
CUDA_VISIBLE_DEVICES="" systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/gguf/kl_diag2.py report $N; rc=$?
echo "[kl-diag2] $(date -Is) done rc=$rc"
exit $rc
