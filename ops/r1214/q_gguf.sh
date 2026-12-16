#!/bin/bash
# 1214 SHIP gpu_chain line (CPU + GPU): the 1214 U312 GGUF, its gate G-GGUF, the drafter gate G-DRAFT and the mmproj.
# Same converter and rules as the 1017 U312 GGUF (docs/gguf/FP9_MAPPING_CHECK.md, PARITY_PLAN.md, P2B_DRAFTER.md):
#   0. needs G-KL + G-SMOKE PASS (no GGUF of a failed build); fork-pub on v41-moe-cuda-fix with code == 9d19db67f
#   1. kv donor  ops/gguf/kv_donor.py --base <1214> --template <1214 chat_template.jinja> (CPU)
#   2. convert   thor2gguf plan (size/issue check) + ops/gguf/convert_full.sh (streaming writer, no temp file needed,
#                MemoryMax 6G scope, CUDA hidden) -> $W/1214/gguf/full/DeepSeek-V4.1-Flash-1214-U312-GPTQ.gguf (+ .sha256)
#   3. validate  ops/gguf/validate.sh (gpuq): kl vs the engine. CONTROL = the engine's G-KL scores of the SAME 1214 rows
#                ($W/1214/gates/gkl/U312g-1214, same teacher s1/s03_x1214): rows = EXACTLY the rows of
#                gates/gkl_rows.json (15 after the G-KL amendment dropped row 152); every one must be scored whole,
#                <= 16,384 tokens (gguf_score n_ctx) and have its engine metrics, else STOP (no silent subset).
#                Exposed as panel x1214 through $W/1214/gguf/val_ab/x1214 -> gates/gkl. No extra engine run.
#   4. mmproj    llamacpp/llama.cpp convert_hf_to_gguf.py --mmproj --outtype bf16 --use-temp-file on a stub dir that
#                holds base shard 1 + the vision sidecars ($W/1214/engram_small/model-000{03..34}, vision/aligner only)
#                and an index built from their headers; structure compared with the shipped 1017 mmproj (reported)
#   5. drafter   ops/s09_dspark.py convert (S09_CONVERT_EXTRA=--use-temp-file) on a stub with shards 43-46;
#                dflash.target_layers must read [37, 38, 39] (header) or G-DRAFT FAILs without a measurement
#   6. serve     ONE gpuq job (bash $0 gpu-serve): llama-server -c 16384 -np 1 --jinja (the EMBEDDED template, no
#                --chat-template-file) --no-prefill-assistant --mmproj, LLAMA_ENGRAM_ROWFILE_DIR=$W/1214/engram_rows:
#                template/EOS/stop check (ops/r1214/gguf_tmpl_check.py -> gates/gguf_template.json: /apply-template +
#                /tokenize vs encode_messages + tokenize_prompt on the 5 goldens + the g_enc parallel-call conversation,
#                header eos/eot/eom, real generations stop at the terminator), 20-prompt smoke (ops/r1214/smoke.py ->
#                gates/smoke_gguf.json), image sanity (ops/gguf/parity.py vision: 12 images + newspaper), P2 plain arm
#                (parity.py text); then the drafter server (no mmproj: acceptance does not depend on it and 1017's
#                drafter + mmproj left 2.82 GiB) with -md -ngld 999 --spec-type draft-dspark --spec-draft-n-max 3
#                --spec-draft-p-min 0.5 -> P2 draft arm. Server killed below 2 GiB MemAvailable (as parity.sh).
#   7. verdicts  gates/g_gguf.json (PASS iff validate PASS and smoke PASS and template_match and eos terminator_ok and
#                stop_ok -- coordinator amendment (3), SPRINT_LOG dca4fa0), gates/g_draft.json (PASS iff acceptance =
#                sum accepted / sum drafted over the 12 P2 prompts >= 0.369 = 0.5 x 1017's 0.738, all 12 answered,
#                drafted > 0, target layers [37,38,39]).
# Resumable: every step skips when its output exists (delete an output to redo that step). rc: 0 = G-GGUF PASS
# (G-DRAFT may FAIL: the GGUF then ships without the drafter, as registered), 1 = G-GGUF FAIL / step error, 2 = not ready,
# 3 = disk floor. Log ops/logs/1214_gguf.log.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env1214.sh"
cd $R
B=${B1214:-$W14/thor/KU312}; OVL=$B/overlay_nvfp4_gptq; G=$W14/gates; GW=$W14/gguf
NAME=DeepSeek-V4.1-Flash-1214-U312-GPTQ; GGUF=$GW/full/$NAME.gguf; DONOR=$GW/kv_donor.gguf
TPL=$V41_SRC/chat_template.jinja; F=$R/llamacpp/fork-pub; FB=$F/build-validate
MMD=$W14/s09/mmproj; MM=$MMD/mmproj-DeepSeek-V4.1-Flash-1214-bf16.gguf; MM17=$W/s09/mmproj/mmproj-DeepSeek-V4.1-Flash-1017-bf16.gguf
DR=$W14/s09/dspark/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
DR17=${DR17:-$W/s09/dspark2/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf}   # the 1017 drafter (optional: structure comparison only)
PAR=$GW/parity; PORT=18081; URL=http://127.0.0.1:$PORT; HR="$PY -I $R/ops/r1214/hfrel.py"
TMPW=$W14/scratch/tmp
cpu() { systemd-run --user --scope -q -p MemoryMax=${CPU_MEM:-6G} nice -n 19 env CUDA_VISIBLE_DEVICES= TMPDIR=$TMPW "$@"; }
verdict() { python3 -I -c "import json,sys; print(json.load(open(sys.argv[1])).get('verdict'))" "$1" 2>/dev/null || echo missing; }
free_gib() { df -BG --output=avail $W | tail -1 | tr -dc 0-9; }

# ------------------------------------------------------------------------------------------- GPU part (inside gpuq)
if [ "${1:-}" = gpu-serve ]; then
  export PATH=/usr/local/cuda/bin:$PATH
  say "gpu-serve start"
  SP=
  stop_server() { [ -n "$SP" ] && { kill "$SP" 2>/dev/null; for i in $(seq 60); do kill -0 "$SP" 2>/dev/null || break; sleep 2; done; kill -9 "$SP" 2>/dev/null; }; SP=; }
  trap stop_server EXIT
  start_server() {  # tag extra-args...; 0 = healthy and serving $GGUF
    local tag=$1 t0; shift
    stop_server; sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
    LLAMA_ENGRAM_ROWFILE_DIR=$W14/engram_rows $FB/bin/llama-server -m "$GGUF" -ngl 999 -c 16384 -np 1 --jinja \
      --no-prefill-assistant --host 127.0.0.1 --port $PORT "$@" > $PAR/server_$tag.log 2>&1 < /dev/null &
    SP=$!; t0=$(date +%s); say "$tag: llama-server pid $SP"
    ( echo -e "ts\tmem_avail_kib"
      while kill -0 $SP 2>/dev/null; do
        a=$(awk '/^MemAvailable/{print $2}' /proc/meminfo); echo -e "$(date +%s)\t$a"
        [ "$a" -lt 2097152 ] && { echo "$tag MemAvailable $a KiB" > $PAR/guard_tripped_$tag; kill $SP; }
        sleep 2
      done ) > $PAR/mem_$tag.tsv &
    while [ $(($(date +%s) - t0)) -lt 3600 ]; do
      if curl -sf $URL/health >/dev/null; then
        local mp; mp=$(curl -sf $URL/props | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('model_path',''))")
        [ "$(realpath -m "$mp")" = "$(realpath "$GGUF")" ] || { say "$tag: serves '$mp', not $GGUF"; stop_server; return 1; }
        say "$tag: healthy after $(($(date +%s) - t0)) s"; return 0
      fi
      kill -0 $SP 2>/dev/null || { say "$tag: server EXITED (see $PAR/server_$tag.log)"; SP=; return 1; }
      sleep 10
    done
    say "$tag: not healthy after 1 h"; stop_server; return 1
  }
  nice -n 19 cmake --build $FB -j 8 --target llama-server > $PAR/build.log 2>&1 || { say "STOP: llama-server build"; exit 2; }
  if [ ! -s $G/gguf_template.json ] || [ ! -s $G/smoke_gguf.json ] || [ ! -s $PAR/vision.json ] || [ ! -s $PAR/text_plain.json ]; then
    start_server plain --mmproj "$MM" || exit 3
    [ -s $G/gguf_template.json ] || { CUDA_VISIBLE_DEVICES= $PY -I ops/r1214/gguf_tmpl_check.py --base $URL --gguf "$GGUF" \
      --template "$TPL" --model $NAME --out $G/gguf_template.json; say "template/eos/stop check rc=$?"; }
    [ -s $G/smoke_gguf.json ] || { $PY -I ops/r1214/smoke.py --base $URL --model $NAME --out $G/smoke_gguf.json; say "smoke rc=$?"; }
    [ -s $PAR/vision.json ] || { $PY -I ops/gguf/parity.py vision $URL $PAR/img $F/tools/mtmd/test-1.jpeg $PAR/vision.json; say "vision rc=$?"; }
    [ -s $PAR/text_plain.json ] || { $PY -I ops/gguf/parity.py text $URL $PAR/text_plain.json; say "P2 plain rc=$?"; }
    stop_server
  fi
  if [ -s "$DR" ] && [ -e $PAR/draft_target_ok ] && [ ! -s $PAR/text_draft.json ]; then
    if start_server draft -md "$DR" -ngld 999 --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-p-min 0.5; then
      $PY -I ops/gguf/parity.py text $URL $PAR/text_draft.json; say "P2 draft rc=$?"
    fi
    stop_server
  fi
  say "gpu-serve done"; exit 0
fi

# ------------------------------------------------------------------------------------------- CPU driver
exec >> $R/ops/logs/1214_gguf.log 2>&1
fail() { local rc=$1; shift; say "FAIL: $*"; mark r1214_gguf note="\"FAIL $*\""; act "GGUF FAIL: $*"; exit $rc; }
say "start build $B gguf $GGUF"
mkdir -p $GW/full $PAR $MMD $TMPW
for g in g_kl g_smoke; do
  v=$(verdict $G/$g.json); [ "$v" = PASS ] || { say "STOP: $g verdict $v (needs PASS)"; mark r1214_gguf note="\"waiting: $g $v\""; exit 2; }
done
# the validate gate re-reads the S1 teacher top-32 cache (same teacher as G-KL): S1 scratch must outlive G-GGUF
for f in $B/thor.json $OVL $TPL $W14/engram_rows/engram_L1.v41rows $W14/engram_rows/engram_L14.v41rows $G/gkl_rows.json \
         $W14/s1/s03_x1214/teacher/top32_logprob.npy $W14/s1/s03_x1214/teacher/top32_ids.npy $W14/s1/corpus_x1214/manifest.json; do
  [ -e "$f" ] || fail 2 "missing $f"
done
# fork: the proven llama.cpp code (9d19db67f; later commits on the branch touch thor/ scripts only)
FORK_COMMIT=$(git -C $F rev-parse --short=9 HEAD)
[ "$(git -C $F rev-parse HEAD)" = "$(git -C $F rev-parse v41-moe-cuda-fix)" ] || fail 2 "fork-pub not on v41-moe-cuda-fix"
# 12-15: + 3d2f02cbc (jinja dict() / **kwargs, needed by the official 1214 chat template); touches common/jinja + tests/test-jinja.cpp only
# 12-15 (owner-approved template amendment): + 23ecb22d4 (DeepSeek V4.1 images as typed blocks: the template's \n\n around images)
# 12-16 (owner (a), s20): + 67db788b2 (llama_tokenize_ordinary) + f40d8b978 (1214 control-token spans: user text stays
#        ordinary text, as encoding.py tokenize_prompt; chat/jinja/common/server only, other templates byte-identical)
CHG="common/jinja tests/test-jinja.cpp common/chat.cpp common/chat.h common/common.cpp common/common.h common/parsers include/llama.h src/llama-vocab.cpp src/llama-vocab.h tools/server"
EXC=$(for p in thor .github docs $CHG; do printf " :(exclude)%s" $p; done)
git -C $F merge-base --is-ancestor f40d8b978 HEAD || fail 2 "fork-pub lacks 3d2f02cbc + 23ecb22d4 + 0a6f85776 + 67db788b2 + f40d8b978"
git -C $F diff --quiet f40d8b978 HEAD -- $CHG || fail 2 "fork-pub jinja/chat/server/vocab differs from f40d8b978"
git -C $F diff --quiet 9d19db67f HEAD -- . $EXC || fail 2 "fork-pub code differs from 9d19db67f outside thor/ and the 12-15/16 fix set"
git -C $F diff --quiet HEAD -- . ':(exclude)thor' || fail 2 "fork-pub has uncommitted code changes"
say "fork-pub $FORK_COMMIT (code == 9d19db67f + jinja 3d2f02cbc + chat 23ecb22d4 + 0a6f85776 + 67db788b2 + f40d8b978)"
mark r1214_gguf started=NOW note='"running"'

# ---- 1. kv donor (1214 hparams/tokenizer + 1214's own chat template)
if [ ! -s $DONOR ]; then
  cpu $PY -I ops/gguf/kv_donor.py --base $V41_SRC --out $DONOR.partial --template $TPL || fail 1 "kv donor"
  mv $DONOR.partial $DONOR
fi
python3 -I - "$DONOR" "$TPL" "$R" <<'P' || fail 1 "kv donor template/name check"
import json, subprocess, sys
donor, tpl, R = sys.argv[1:]
kv = lambda k: json.loads(subprocess.run([R + "/.venv/bin/python", "-I", R + "/ops/r1214/hfrel.py", "gguf-kv", donor, k],
                                         capture_output=True, text=True).stdout or "null")
assert kv("tokenizer.chat_template") == open(tpl, encoding="utf-8").read(), "donor template != 1214 chat_template.jinja"
assert "1214" in (kv("general.name") or ""), f"general.name {kv('general.name')}"
print("donor ok:", kv("general.name"))
P

# ---- 2. convert (CPU, ~2.5 h on 1017)
export V41_GGUF_NAME=$NAME V41_GGUF_OUT=$GGUF T2G_WORK=$B T2G_OVERLAY=$OVL T2G_DONOR=$DONOR
if [ ! -s $GGUF ] || [ ! -s $GGUF.sha256 ]; then
  cpu python3 -I ops/gguf/thor2gguf.py plan --json $GW/plan.json > $GW/plan.txt 2>&1 || fail 1 "thor2gguf plan (see $GW/plan.txt)"
  python3 -I - $GW/plan.json $B/thor.json <<'P' || fail 1 "thor2gguf plan check"
import json, sys
p, tj = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
assert not p["issues"], p["issues"][:5]
assert p["by_src"].get("pool") == tj["expert_bytes"], (p["by_src"].get("pool"), tj["expert_bytes"])
gib = p["total"] / 2**30
assert abs(gib - 97.6) <= 0.976, f"text GGUF {gib:.2f} GiB, outside 97.6 +- 1%"
print(f"plan ok: {gib:.3f} GiB, pools == thor.json expert_bytes")
P
  need=$(python3 -I -c "import json; print(int(json.load(open('$GW/plan.json'))['padded'] / 2**30) + 1)")
  [ "$(free_gib)" -ge $((60 + need + 5)) ] || fail 3 "NVMe $(free_gib) GiB < 60 floor + ${need} GiB GGUF + 5"
  rm -f $GGUF.partial
  act "GGUF convert starting (CPU, ~2.5 h)"; mark r1214_gguf note='"converting (CPU)"' frac=0.05
  CUDA_VISIBLE_DEVICES= timeout 8h bash ops/gguf/convert_full.sh || fail 1 "convert_full.sh"
fi
python3 -I - "$GGUF" "$B/thor.json" "$V41_REV" "$TPL" "$R" <<'P' || fail 1 "GGUF header check"
import json, subprocess, sys
g, tj, rev, tpl, R = sys.argv[1:]
tj = json.load(open(tj))
kv = lambda k: json.loads(subprocess.run([R + "/.venv/bin/python", "-I", R + "/ops/r1214/hfrel.py", "gguf-kv", g, k],
                                         capture_output=True, text=True).stdout or "null")
assert kv("deepseek41.reap.source_revision") == rev, kv("deepseek41.reap.source_revision")
assert kv("deepseek41.reap.keep_set_sha256") == tj["keepset_sha256"], "keep-set differs from the build"
assert kv("deepseek41.expert_count") == 312
assert kv("tokenizer.chat_template") == open(tpl, encoding="utf-8").read(), "embedded template != 1214 jinja"
print("GGUF header ok: revision, keep-set, 312 experts, 1214 template")
P
mark r1214_gguf frac=0.35 note='"converted; validate next"'

# ---- 3. validate (GPU, through gpuq inside validate.sh): control = the engine's G-KL scores on the same rows
ROWS=$(python3 -I - "$G" <<'P'
import json, os, sys
G = sys.argv[1]
sel = json.load(open(f"{G}/gkl_rows.json"))["rows"]
ok = [r["row"] for r in sel if list(r["score_positions"]) == [0, r["length"]] and r["length"] <= 16384
      and os.path.exists(f"{G}/gkl/U312g-1214/metrics/r{r['row']:05d}.npz")]
if len(ok) != len(sel):  # validate rows must equal the G-KL rows: never a silent subset
    bad = sorted(set(r["row"] for r in sel) - set(ok))
    sys.exit(f"rows {bad} of gkl_rows.json are not whole/<=16384/scored by the engine")
print(",".join(map(str, ok)))
P
)
[ -n "$ROWS" ] || fail 2 "validate rows != gkl_rows.json rows (see log)"
say "validate rows (= gates/gkl_rows.json, $(echo $ROWS | tr ',' '\n' | wc -l) rows): $ROWS"
mkdir -p $GW/val_ab; [ -L $GW/val_ab/x1214 ] || ln -s $G/gkl $GW/val_ab/x1214
export V41_GGUF_VAL_PANELS=x1214 V41_GGUF_VAL_AB=$GW/val_ab V41_GGUF_VAL_ROWS=$ROWS V41_ENGRAM_DIR=$W14/engram_rows
VJ=$GW/validate/verdict.json
if [ ! -s $VJ ]; then
  act "G-GGUF validate starting (gpuq, $(echo $ROWS | tr ',' ' ' | wc -w) rows)"
  timeout -k 300 8h bash ops/gguf/validate.sh $GGUF U312g-1214 >> $R/ops/logs/1214_gguf.log 2>&1
  pkill -x gguf_score 2>/dev/null
fi
say "validate verdict: $(verdict $VJ)"

# ---- 4. mmproj (CPU): shard 1 + vision sidecars only
if [ ! -s $MM ]; then
  # 1214 moved image_newline / image_start / image_end into shard 2 (1017 had them in shard 1): include it
  args="model-00001-of-00048.safetensors=$V41_SRC/model-00001-of-00048.safetensors model-00002-of-00048.safetensors=$V41_SRC/model-00002-of-00048.safetensors"
  for i in $(seq 3 34); do f=$(printf 'model-%05d-of-00048.safetensors' $i); args="$args $f=$W14/engram_small/$f"; done
  STUB=$W14/scratch/mmproj_src/DeepSeek-V4.1-Flash-1214
  cpu $HR stub-src --src $V41_SRC --out $STUB $args || fail 1 "mmproj stub (shard 1 / sidecars missing?)"
  cpu $PY -I -c "
import sys; L='$R/llamacpp/llama.cpp'; sys.path[:0] = [L, L + '/gguf-py']
sys.argv = [L + '/convert_hf_to_gguf.py', '$STUB', '--mmproj', '--outtype', 'bf16', '--use-temp-file', '--outfile', '$MM.partial']
import convert_hf_to_gguf; convert_hf_to_gguf.main()" > $MMD/convert.log 2>&1 || fail 1 "mmproj convert (see $MMD/convert.log)"
  [ -s $MM.partial ] || fail 1 "mmproj convert wrote no $MM.partial (see $MMD/convert.log)"
  mv $MM.partial $MM
fi
[ -s $MM.struct.json ] || { $HR gguf-compare $MM $MM17 --out $MM.struct.json; say "mmproj vs 1017 structure rc=$?"; }

# ---- 5. drafter (CPU): 1214's own DSpark heads; target layers asserted from the header
if [ ! -s $DR ]; then
  args=""; for i in 43 44 45 46; do f=$(printf 'model-%05d-of-00048.safetensors' $i); args="$args $f=$V41_SRC/$f"; done
  STUB=$W14/scratch/dspark_src/DeepSeek-V4.1-Flash-1214
  if cpu $HR stub-src --src $V41_SRC --out $STUB $args; then
    CPU_MEM=24G cpu env V41_SRC=$STUB S09_CONVERT_EXTRA=--use-temp-file $PY -I ops/s09_dspark.py convert > $W14/s09/dspark_convert.log 2>&1 \
      || say "drafter convert FAILED (see $W14/s09/dspark_convert.log); G-DRAFT will FAIL without a measurement"
  else
    say "drafter stub failed (shards 43-46 missing?); G-DRAFT will FAIL without a measurement"
  fi
fi
rm -f $PAR/draft_target_ok
if [ -s $DR ]; then
  arch=$($HR gguf-kv $DR general.architecture | tr -d '"'); tl=$($HR gguf-kv $DR $arch.target_layers | tr -d ' ')
  say "drafter $arch target_layers $tl"
  [ "$tl" = "[37,38,39]" ] && touch $PAR/draft_target_ok
  [ -s $DR.struct.json ] || { [ -r "$DR17" ] && $HR gguf-compare $DR "$DR17" --out $DR.struct.json; say "drafter vs 1017 structure rc=$?"; }
fi

# ---- 6. serve: template/EOS/stop + smoke + image sanity + P2 arms (one gpuq job)
[ -s $PAR/img/items.json ] || $PY -I ops/gguf/parity.py images $PAR/img > /dev/null || fail 1 "parity images"
if [ ! -s $G/gguf_template.json ] || [ ! -s $G/smoke_gguf.json ] || [ ! -s $PAR/vision.json ] || [ ! -s $PAR/text_plain.json ] \
   || { [ -s $DR ] && [ -e $PAR/draft_target_ok ] && [ ! -s $PAR/text_draft.json ]; }; then
  act "G-GGUF smoke + G-DRAFT serving starting (gpuq)"; mark r1214_gguf note='"serving: template/eos/stop, smoke, image sanity, drafter"' frac=0.7
  GPUQ_MIN_GIB=108 timeout -k 300 5h ops/zenith/gpuq.sh 1214-gguf-serve bash $R/ops/r1214/q_gguf.sh gpu-serve; src=$?
  pkill -x llama-server 2>/dev/null
  say "gpu-serve rc=$src"
fi

# ---- 7. verdicts
python3 -I - "$G" "$GW" "$PAR" "$B" "$GGUF" "$MM" "$DR" "$FORK_COMMIT" "$ROWS" "$R" <<'P'
import json, os, statistics, sys, time
G, GW, PAR, B, GGUF, MM, DR, FORK, ROWS, R = sys.argv[1:]
sys.path.insert(0, R + "/ops/r1214")
from make_cards import level_text
load = lambda p: json.load(open(p)) if os.path.exists(p) else None  # noqa: E731
now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
val, sm, vis = load(f"{GW}/validate/verdict.json"), load(f"{G}/smoke_gguf.json"), load(f"{PAR}/vision.json")
tc = load(f"{G}/gguf_template.json") or {}
eos = tc.get("eos_ids") or {}
# template rule: b = DECIDED 12-14 12:54 (default); a = the original registered clause (kept for the record). Recomputed from the stored per-case results,
# so a decision needs no GPU rerun: G_GGUF_TEMPLATE_RULE=b bash q_gguf.sh (every other step skips on its outputs).
import importlib.util
_s = importlib.util.spec_from_file_location("tmplchk", R + "/ops/r1214/gguf_tmpl_check.py"); tmplchk = importlib.util.module_from_spec(_s)
sys.path.insert(0, R); _s.loader.exec_module(tmplchk)
RULE = os.environ.get("G_GGUF_TEMPLATE_RULE", "b")   # coordinator DECISION 12-14 12:54 (SPRINT_LOG): option (b)
assert RULE in ("a", "b"), RULE
template_match = bool(tc) and (tmplchk.rule_a(tc) if RULE == "a" else tmplchk.rule_b(tc))
eos_ok = bool(eos.get("terminator_ok"))
stop_ok = bool(tc.get("stop_ok"))
tdiff = [{k: c.get(k) for k in ("case", "mode", "cause", "error", "text_diff", "token_diff", "offline_template_equal")}
         for c in tc.get("template_cases", []) if not c.get("ok")]
tj = load(f"{B}/thor.json")
_, short, _ = level_text(tj)
vis_s = None
if vis:
    vis_s = {"correct": sum(r["correct"] for r in vis["rows"]), "n": len(vis["rows"]), "newspaper": vis["newspaper"]["correct"],
             "errors": [x["error"] for x in vis["rows"] + [vis["newspaper"]] if "error" in x]}
sha = open(GGUF + ".sha256").read().split()[0] if os.path.exists(GGUF + ".sha256") else None
v = "PASS" if ((val or {}).get("verdict") == "PASS" and (sm or {}).get("verdict") == "PASS"
              and template_match and eos_ok and stop_ok) else "FAIL"
out = {"gate": "G-GGUF", "verdict": v,
       "rule": "ops/gguf validate PASS (kl vs the engine) AND the 20-prompt smoke PASS on llama-server AND template_match "
               "(rule b, coordinator decision 12-14 12:54: embedded template byte-exact offline on all 7 cases + the plain parallel "
               "case, AND llama-server token-identical to encode_messages + tokenize_prompt on the API-expressible cases = "
               "goldens 1, 2, 5 + the non-namespaced parallel round trip; goldens 3, 4 and the namespaced parallel case are a "
               "documented llama-server limitation) AND the turn terminator is a header eos/eot/eom id AND stop_ok "
               "(real generations stop at the terminator) -- amendment SPRINT_LOG dca4fa0",
       "template_match": template_match, "template_rule": RULE,
       "template": {"n": tc.get("template_n"), "n_ok": tc.get("template_n_ok"), "served_template_equal": tc.get("served_template_equal"),
                    "rule_a": tmplchk.rule_a(tc) if tc else False, "rule_b": tmplchk.rule_b(tc) if tc else False,
                    "offline_exact": f"{sum(bool(c.get('offline_template_equal')) for c in tc.get('template_cases', []))}/{len(tc.get('template_cases', []))}",
                    "parallel_plain": [{k: c.get(k) for k in ("mode", "ok", "cause", "offline_template_equal", "token_diff")}
                                       for c in tc.get("template_extra_cases", [])],
                    "diff": tdiff, "missing": not tc},
       "eos_ids": {k: eos.get(k) for k in ("eos_token_id", "eot_token_id", "eom_token_id", "bos_token_id", "add_bos_token",
                                            "terminator", "terminator_id", "terminator_ok")},
       "stop_ok": stop_ok,
       "stop": [{k: c.get(k) for k in ("test", "ok", "stop_type", "finish_reason", "completion_tokens", "max_tokens",
                                        "role_token_in_text", "error")} for c in tc.get("stop", [])],
       "validate": dict(val or {"verdict": "missing"}, rows=[int(x) for x in ROWS.split(",")],
                        control="engine G-KL scores (gates/gkl/U312g-1214, same rows, same 1214 teacher)"),
       "smoke": {k: (sm or {}).get(k, "missing" if k == "verdict" else None) for k in ("verdict", "n", "n_ok", "loops", "parallel_max_calls")},
       "vision": vis_s, "mmproj_vs_1017": load(MM + ".struct.json"),
       "build": {"keepset_sha256": tj["keepset_sha256"], "expert_bpw": tj["expert_bpw"], "levels_short": short},
       "gguf": {"file": os.path.basename(GGUF), "bytes": os.path.getsize(GGUF) if os.path.exists(GGUF) else None, "sha256": sha},
       "fork": {"commit": FORK, "code_equals": "9d19db67f"},
       "serve_args": "-ngl 999 -c 16384 -np 1 --jinja (embedded template) --no-prefill-assistant --mmproj", "ts": now}
json.dump(out, open(f"{G}/g_gguf.json", "w"), indent=1)
print("G-GGUF", v, "validate", (val or {}).get("verdict"), "smoke", (sm or {}).get("verdict"), "vision", vis_s,
      "template_match", template_match, f"({tc.get('template_n_ok')}/{tc.get('template_n')})", "eos_ok", eos_ok, "stop_ok", stop_ok)
# G-DRAFT
pl, dr = load(f"{PAR}/text_plain.json"), load(f"{PAR}/text_draft.json")
d = {"gate": "G-DRAFT", "rule": "acceptance (sum draft_n_accepted / sum draft_n over the 12 P2 prompts) >= 0.369 = 0.5 x 1017's 0.738; "
     "1017 P2 method: 256 tokens, greedy, --spec-draft-n-max 3 --spec-draft-p-min 0.5, -c 16384 -np 1",
     "file": os.path.basename(DR), "target_layers": None, "ts": now, "drafter_vs_1017": load(DR + ".struct.json")}
if os.path.exists(DR):
    import subprocess
    kv = lambda k: json.loads(subprocess.run([R + "/.venv/bin/python", "-I", R + "/ops/r1214/hfrel.py", "gguf-kv", DR, k],
                                             capture_output=True, text=True).stdout or "null")
    d["target_layers"] = kv(f"{kv('general.architecture')}.target_layers")
if not os.path.exists(DR):
    d.update(verdict="FAIL", why="drafter conversion failed (no file)")
elif d["target_layers"] != [37, 38, 39]:
    d.update(verdict="FAIL", why=f"target_layers {d['target_layers']} != [37, 38, 39]")
elif not dr:
    d.update(verdict="FAIL", why="no drafter measurement (server did not start or run failed)")
else:
    rows = dr["rows"]; dn = sum(r["timings"].get("draft_n") or 0 for r in rows); da = sum(r["timings"].get("draft_n_accepted") or 0 for r in rows)
    errs = [r["prompt"][:40] for r in rows if "error" in r]
    rat, ident = [], 0
    for a, b in zip((pl or {}).get("rows", []), rows):
        x, y = a["timings"].get("predicted_per_second"), b["timings"].get("predicted_per_second")
        if x and y:
            rat.append(y / x); ident += a["content"] == b["content"]
    acc = da / dn if dn else None
    ok = len(rows) == 12 and not errs and dn > 0 and acc >= 0.369
    d.update(verdict="PASS" if ok else "FAIL", accept_rate=acc, draft_n=dn, draft_accepted=da, errors=errs,
             median_ratio=statistics.median(rat) if rat else None, ratios=rat, identical_text=ident,
             mmproj_loaded=False, ref_1017={"accept_rate": 0.738, "accepted": 1728, "drafted": 2340})
    if not ok:
        d["why"] = (f"acceptance {acc:.3f} < 0.369" if acc is not None and acc < 0.369 else f"incomplete run (rows {len(rows)}, errors {errs}, drafted {dn})")
json.dump(d, open(f"{G}/g_draft.json", "w"), indent=1)
print("G-DRAFT", d["verdict"], d.get("accept_rate"), d.get("why", ""))
P
gv=$(verdict $G/g_gguf.json); dv=$(verdict $G/g_draft.json)
sum=$(python3 -I -c "
import json; g=json.load(open('$G/g_gguf.json')); d=json.load(open('$G/g_draft.json')); v=g['validate']
f=lambda x: 'n/a' if x is None else f'{x:.4f}'
print(f\"G-GGUF {g['verdict']} (validate {v.get('verdict')}: kl32 gguf {f(v.get('G1',{}).get('kl32_gguf'))} vs engine {f(v.get('G1',{}).get('kl32_ctrl'))}, top-1 {f(v.get('G2',{}).get('top1_gguf'))} vs {f(v.get('G2',{}).get('top1_ctrl'))}; smoke {g['smoke']['verdict']} {g['smoke']['n_ok']}/{g['smoke']['n']}; template {g['template']['n_ok']}/{g['template']['n']} match={g['template_match']}; eos {g['eos_ids']['terminator_id']} ok={g['eos_ids']['terminator_ok']}; stop_ok={g['stop_ok']}; image sanity {g['vision']}); G-DRAFT {d['verdict']} (acceptance {f(d.get('accept_rate'))}{', ' + d['why'] if d.get('why') else ''})\")")
say "$sum"; act "$sum"
if [ "$gv" = PASS ]; then mark r1214_gguf done=NOW frac=1.0 note="\"G-GGUF PASS, G-DRAFT $dv\""; exit 0; fi
mark r1214_gguf note="\"FAIL: G-GGUF $gv (GGUF not uploaded; bug until proven otherwise)\""; exit 1
