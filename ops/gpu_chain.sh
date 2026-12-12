#!/usr/bin/env bash
# GPU lane chain (12-07): keeps the GPU busy back to back after lever 3 training. Only waits and dispatches; every GPU
# step inside the driver scripts goes through ops/zenith/gpuq.sh (one GPU job at a time, drop_caches, MemAvailable).
#   systemd-run --user --unit=v41-gpu-chain --working-directory=$HOME/deepseek-v4.1-flash-reap-thor \
#     -p StandardOutput=append:$HOME/deepseek-v4.1-flash-reap-thor/ops/logs/gpu_chain.log \
#     -p StandardError=append:$HOME/deepseek-v4.1-flash-reap-thor/ops/logs/gpu_chain.log bash ops/gpu_chain.sh
# Order (each only if its precondition holds, else a skip line):
#   (bg) H2H prep, CPU: waits for v41-h2h-download2 inactive + all ISTA shards present, sync, ops/h2h/h2h_ista.py prep
#   0. wait for v41-l3-train inactive
#   a. gguf_validate: wait for v41-gguf-convert inactive; needs the full GGUF (no .partial) -> ops/gguf/validate.sh, then
#      the registered serving part (ops/gguf/serve_check.sh inside gpuq)
#   b. h2h_ista: needs $W/h2h/ista/prep.json -> ops/h2h/h2h_ista.sh
#   c. l3_screen: needs $W/lever3/train/result.json -> ops/levers/l3_screen.sh
#   d. queue: every line of $W/gpu_chain/queue.txt not yet in done.txt, in order, run as `bash <line>` (the line is a
#      DRIVER script that calls gpuq itself; never wrapped in gpuq here); rc logged, done.txt appended, failures do not
#      stop the chain. queue.txt is re-read every 10 min. Exit only when $W/gpu_chain/STOP exists.
# Never edit this file while v41-gpu-chain runs (bash reads it by offset): write .new and mv.
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; PY="$R/.venv/bin/python -I"
Q=$W/gpu_chain; GGUF=$W/gguf/full/DeepSeek-V4.1-Flash-1017-U312-GPTQ.gguf
SG="/media/patrickd/Seagate Portable Drive/v41_h2h/ista_coder"
STEM=DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS
cd $R; mkdir -p $Q; touch $Q/queue.txt $Q/done.txt
say() { echo "[gpu-chain] $(date -Is) $*"; }
stopped() { [ -e $Q/STOP ]; }
mark() {  # mark SEGMENT key=value ... (progress marker ops/progress/state/<seg>.json; values are JSON literals)
  python3 -I - "$@" <<'EOP'
import json, sys, os, datetime
seg, kv = sys.argv[1], sys.argv[2:]
p = f"/home/patrickd/deepseek-v4.1-flash-reap-thor/ops/progress/state/{seg}.json"
d = json.load(open(p)) if os.path.exists(p) else {"started": None, "done": None, "frac": 0.0, "est_h": None, "skip": False, "note": ""}
now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
for x in kv:
    k, v = x.split("=", 1)
    d[k] = now if v == "NOW" else json.loads(v)
tmp = p + ".tmp"; json.dump(d, open(tmp, "w"), indent=1); os.replace(tmp, p)
EOP
}
say "start (pid $$)"

# ---- background: H2H prep (CPU lane) as soon as the ISTA download is complete
(
  while systemctl --user is-active -q v41-h2h-download2; do sleep 60; done
  n=0; for i in 1 2 3 4 5; do [ -s "$SG/IQ2_XXS/$STEM-0000$i-of-00006.gguf" ] && n=$((n + 1)); done
  if [ $n -ne 5 ] || [ ! -s "$SG/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf" ]; then
    say "h2h prep: SKIP: download unit inactive but only $n/5 ISTA shards present (h2h_ista will be skipped)"; exit 0
  fi
  say "h2h prep: download done, all shards present; sync"; sync
  if [ -s $W/h2h/ista/prep.json ]; then say "h2h prep: already done"; exit 0; fi
  systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/h2h/h2h_ista.py prep >> $R/ops/logs/h2h_ista.log 2>&1
  say "h2h prep: rc=$? (log ops/logs/h2h_ista.log)"
) &
PREP=$!

# ---- 0. lever 3 training
while systemctl --user is-active -q v41-l3-train; do stopped && { say "STOP file"; exit 0; }; sleep 120; done
say "v41-l3-train inactive"

# ---- a. gguf_validate (kl part, then the registered serving part)
while systemctl --user is-active -q v41-gguf-convert; do sleep 120; done
if stopped; then say "STOP file"; exit 0; fi
if [ -s $W/gguf/validate/verdict.json ] && [ -s $W/gguf/validate/serve_verdict.json ]; then
  say "gguf_validate: already done, skip"
elif [ -s $GGUF ] && [ ! -e $GGUF.partial ]; then
  mark gguf_validate started=NOW 'note="gpu_chain: kl part (validate.sh) then serving part (serve_check.sh)"'
  if [ ! -s $W/gguf/validate/verdict.json ]; then
    say "gguf_validate: kl part"
    bash ops/gguf/validate.sh $GGUF >> ops/logs/gguf_validate.log 2>&1; rc=$?
    say "gguf_validate: kl rc=$rc"
  fi
  mark gguf_validate frac=0.7
  if [ -f llamacpp/fork-pub/build-validate/CMakeCache.txt ] && [ ! -s $W/gguf/validate/serve_verdict.json ]; then
    say "gguf_validate: serving part"
    GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh gguf-serve bash ops/gguf/serve_check.sh $GGUF >> ops/logs/gguf_serve.log 2>&1
    say "gguf_validate: serve rc=$?"
  fi
  v=$(python3 -I -c "import json; print(json.load(open('$W/gguf/validate/verdict.json'))['verdict'])" 2>/dev/null || echo none)
  mark gguf_validate done=NOW frac=1.0 "note=\"gpu_chain: kl verdict $v; serve $( [ -s $W/gguf/validate/serve_verdict.json ] && echo ran || echo missing); see ops/logs/gguf_validate.log, gguf_serve.log\""
else
  say "gguf_validate: SKIP: no complete $GGUF (convert inactive; .partial present or file missing)"
  mark gguf_validate skip=true 'note="gpu_chain: skipped, no complete GGUF when convert ended"'
fi

# ---- b. h2h_ista
if stopped; then say "STOP file"; exit 0; fi
if [ -s $W/h2h/ista/report.json ]; then
  say "h2h_ista: already done, skip"
else
  wait $PREP 2>/dev/null
  if [ -s $W/h2h/ista/prep.json ]; then
    mark h2h_ista started=NOW 'note="gpu_chain: upstream b11870 build + ISTA 12 rows + 41 coverage rows + llama-bench"'
    say "h2h_ista: start"
    bash ops/h2h/h2h_ista.sh >> ops/logs/h2h_ista.log 2>&1; rc=$?
    say "h2h_ista: rc=$rc"
    if [ $rc -eq 0 ]; then mark h2h_ista done=NOW frac=1.0 'note="gpu_chain: done; docs/h2h/H2H_ISTA.md"'
    else mark h2h_ista "note=\"gpu_chain: FAILED rc=$rc, see ops/logs/h2h_ista.log\""; fi
  else
    say "h2h_ista: SKIP: no prep.json (download incomplete or prep failed; ops/logs/h2h_ista.log)"
    mark h2h_ista skip=true 'note="gpu_chain: skipped, H2H prep missing"'
  fi
fi

# ---- c. l3_screen
if stopped; then say "STOP file"; exit 0; fi
if [ -s $W/screens/L3c/screen.json ]; then
  say "l3_screen: already done, skip"
elif [ -s $W/lever3/train/result.json ]; then
  mark l3_screen started=NOW 'note="gpu_chain: kl 12 rows + P1 noop + Rust loop part"'
  say "l3_screen: start"
  bash ops/levers/l3_screen.sh >> ops/logs/l3_screen.log 2>&1; rc=$?
  v=$(python3 -I -c "import json; print(json.load(open('$W/screens/L3c/screen.json'))['verdict'])" 2>/dev/null || echo none)
  say "l3_screen: rc=$rc verdict $v"
  mark l3_screen done=NOW frac=1.0 "note=\"gpu_chain: rc=$rc verdict $v; docs/screens/L3c.md\""
else
  say "l3_screen: SKIP: no $W/lever3/train/result.json (lever 3 training failed or did not finish)"
  mark l3_screen skip=true 'note="gpu_chain: skipped, lever 3 training produced no result.json"'
fi

# ---- d. extension hook
say "queue: polling $Q/queue.txt (exit on $Q/STOP)"
while ! stopped; do
  ran=0
  while IFS= read -r line; do
    line=$(echo "$line" | sed 's/[[:space:]]*$//')
    [ -n "$line" ] && [ "${line:0:1}" != "#" ] || continue
    grep -qxF -- "$line" $Q/done.txt && continue
    stopped && break
    if [ -f "$line" ]; then
      say "queue: run $line"
      bash "$line" < /dev/null; rc=$?
      say "queue: $line rc=$rc"
    else
      say "queue: $line is not a file: marked done without running"
    fi
    echo "$line" >> $Q/done.txt; ran=1
    break                     # re-read queue.txt after every item (lines may have been appended meanwhile)
  done < $Q/queue.txt
  [ $ran -eq 1 ] && continue
  for i in $(seq 60); do stopped && break; sleep 10; done
done
say "STOP file present: exit"
