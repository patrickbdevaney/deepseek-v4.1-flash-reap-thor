#!/bin/bash
# 1214 SHIP gpu_chain line (CPU only, no GPU): publish the 1214 U312 GGUF.
#   needs   gates/g_gguf.json PASS and gates/g_draft.json (any verdict; FAIL = no drafter, the card says why) (else exit 2)
#   0. tag     (coordinator amendment (4), SPRINT_LOG dca4fa0) lightweight tag v41-1214-u312 on the fork commit G-GGUF
#              ran on (g_gguf.json fork.commit; code == 9d19db67f outside thor/), pushed ONLY to our fork by explicit SSH
#              URL (never origin = ggml-org). The tagged commit must already be on our public branch
#              deepseek-v4.1-reap-thor, so the tag publishes no new objects: if the gated commit is not public (it may
#              carry unpublished thor/ launcher commits), the public branch head is tagged instead iff its code outside
#              thor/ is identical to the gated commit's; otherwise STOP (owner audit + branch push first). An existing
#              tag must point at the same commit. -> gates/fork_tag.json (the card names tag + commit). No code changes.
#   1. audit   release_audit.py over the unsplit GGUF (string KVs), mmproj, drafter (if G-DRAFT PASS), LICENSE
#              -> gates/audit_gguf_pre.json (FAIL = stop before anything is uploaded)
#   2. shards  ops/gguf/release_shards.py (llama-gguf-split 20G, one shard on disk at a time, PRIVATE repo, hub sha ==
#              local per shard) + ops/gguf/release_verify.py (tensor infos with trailing size-1 dims normalised, hub
#              sha/size, random content slices vs the source) -> $W/1214/gguf/release_shards/release.json PASS
#   3. card    ops/r1214/make_cards.py gguf (shard table from release.json, numbers from the gate JSONs)
#   4. audit   the card + the other files -> gates/audit_gguf.json (FAIL = stop)
#   5. upload  mmproj, drafter (only if G-DRAFT PASS), LICENSE, README (hfrel upload; skips files already there)
#   6. verify  remote list == shards (release.json) + the upload set, sizes + LFS sha256 -> gates/verify_gguf.json;
#              remote README re-audited (gates/audit_gguf_remote.json) and == the local card
#   7. public  update_repo_settings(private=False); RESULT line -> docs/SPRINT_LOG.md (append) + activity
# Resumable (release_shards skips shards in its ledger; uploads skip matching files). Log ops/logs/1214_up_gguf.log.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env1214.sh"
cd $R; exec >> $R/ops/logs/1214_up_gguf.log 2>&1
REPO=patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-312E-IQ1M-GGUF
G=$W14/gates; GW=$W14/gguf; RD=$W14/release; NAME=DeepSeek-V4.1-Flash-1214-U312-GPTQ; GGUF=$GW/full/$NAME.gguf
MM=$W14/s09/mmproj/mmproj-DeepSeek-V4.1-Flash-1214-bf16.gguf; DR=$W14/s09/dspark/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
LIC=$V41_SRC/LICENSE; CARD=$RD/gguf_README.md; REL=$GW/release_shards/release.json; HR="$PY -I $R/ops/r1214/hfrel.py"
cpu() { systemd-run --user --scope -q -p MemoryMax=${CPU_MEM:-6G} nice -n 19 env CUDA_VISIBLE_DEVICES= "$@"; }
fail() { local rc=$1; shift; say "FAIL: $*"; mark r1214_up_gguf note="\"FAIL $*\""; act "UP-GGUF FAIL: $*"; exit $rc; }
verdict() { python3 -I -c "import json,sys; print(json.load(open(sys.argv[1])).get('verdict'))" "$1" 2>/dev/null || echo missing; }
say "start repo $REPO"
if [ -s $G/shipped_gguf.json ]; then
  $HR private-check --repo $REPO; [ $? -eq 1 ] && { say "already shipped and public"; mark r1214_up_gguf done=NOW frac=1.0; exit 0; }
fi
v=$(verdict $G/g_gguf.json); [ "$v" = PASS ] || { say "STOP: g_gguf verdict $v (needs PASS)"; mark r1214_up_gguf note="\"waiting: g_gguf $v\""; exit 2; }
dv=$(verdict $G/g_draft.json); [ "$dv" = missing ] && { say "STOP: no g_draft.json"; exit 2; }
for f in $GGUF.sha256 $MM $LIC; do [ -s $f ] || fail 2 "missing $f"; done
FILES="$MM $LIC"; DRARG=""
if [ "$dv" = PASS ]; then [ -s $DR ] || fail 2 "G-DRAFT PASS but $DR missing"; FILES="$FILES $DR"; DRARG="--drafter $DR"; fi
say "G-DRAFT $dv -> drafter $( [ -n "$DRARG" ] && echo included || echo 'not included (card says why)')"
mkdir -p $RD
mark r1214_up_gguf started=NOW note='"running"'
# ---- 0. fork tag (after G-GGUF PASS; before the card, which names it)
F=$R/llamacpp/fork-pub; TAG=v41-1214-u312; FORKURL=git@github.com:patrickbdevaney/llama.cpp.git; PUBBR=deepseek-v4.1-reap-thor
if [ ! -s $G/fork_tag.json ]; then
  GATED=$(python3 -I -c "import json; print(json.load(open('$G/g_gguf.json'))['fork']['commit'])")
  GFULL=$(git -C $F rev-parse --verify "$GATED^{commit}") || fail 2 "gated fork commit $GATED not in $F"
  # 12-15/16 fix set on top of 9d19db67f (jinja 3d2f02cbc, images 23ecb22d4, DSML 0a6f85776, 67db788b2 + f40d8b978 control spans)
  CHG="common/jinja tests/test-jinja.cpp common/chat.cpp common/chat.h common/common.cpp common/common.h common/parsers include/llama.h src/llama-vocab.cpp src/llama-vocab.h tools/server"
  EXC=$(for p in thor .github docs $CHG; do printf " :(exclude)%s" $p; done)
  git -C $F merge-base --is-ancestor f40d8b978 $GFULL || fail 2 "gated commit $GATED lacks f40d8b978"
  git -C $F diff --quiet 9d19db67f $GFULL -- . $EXC || fail 2 "gated commit $GATED code != 9d19db67f outside thor/ and the fix set"
  PUB=$(timeout 120 git ls-remote $FORKURL refs/heads/$PUBBR | cut -f1); [ -n "$PUB" ] || fail 2 "ls-remote $PUBBR on our fork"
  git -C $F cat-file -e "$PUB^{commit}" 2>/dev/null || timeout 600 git -C $F fetch -q $FORKURL $PUBBR || fail 2 "fetch $PUBBR from our fork"
  if git -C $F merge-base --is-ancestor $GFULL $PUB; then TC=$GFULL
  elif git -C $F diff --quiet $GFULL $PUB -- . ':(exclude)thor'; then TC=$PUB; say "gated $GATED not public; tagging public head $PUB (same code outside thor/)"
  else fail 2 "gated $GATED is not on our public $PUBBR and the public head's code differs: audit + push the branch first"; fi
  git -C $F merge-base --is-ancestor $TC $PUB || fail 2 "tag target $TC not on public $PUBBR"
  REMT=$(timeout 120 git ls-remote $FORKURL "refs/tags/$TAG" "refs/tags/$TAG^{}" | awk '{print $1}' | tail -1)
  if [ -n "$REMT" ]; then
    [ "$REMT" = "$TC" ] || fail 2 "tag $TAG already on our fork at $REMT, not $TC"
    say "tag $TAG already on our fork at $TC"
  else
    LOC=$(git -C $F rev-parse -q --verify "refs/tags/$TAG^{commit}")
    if [ -z "$LOC" ]; then git -C $F tag $TAG $TC || fail 2 "git tag"; elif [ "$LOC" != "$TC" ]; then fail 2 "local tag $TAG at $LOC, not $TC"; fi
    timeout 300 git -C $F push $FORKURL refs/tags/$TAG:refs/tags/$TAG || fail 4 "tag push to our fork"
    REMT=$(timeout 120 git ls-remote $FORKURL "refs/tags/$TAG" | awk '{print $1}')
    [ "$REMT" = "$TC" ] || fail 4 "tag $TAG on our fork reads '$REMT', not $TC"
    act "fork tag $TAG -> $TC pushed to our fork (not origin)"
  fi
  python3 -I -c "import json,sys,time; json.dump({'tag': sys.argv[1], 'commit': sys.argv[2], 'gated_commit': sys.argv[3], 'public_branch': sys.argv[4], 'public_branch_head': sys.argv[5], 'code_equals': '9d19db67f + 3d2f02cbc 23ecb22d4 0a6f85776 67db788b2 f40d8b978', 'repo': 'https://github.com/patrickbdevaney/llama.cpp', 'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z')}, open(sys.argv[6], 'w'), indent=1)" \
    $TAG $TC $GATED $PUBBR $PUB $G/fork_tag.json || fail 1 "fork_tag.json"
fi
say "fork tag: $(python3 -I -c "import json; d=json.load(open('$G/fork_tag.json')); print(d['tag'], d['commit'])")"
export V41_GGUF_NAME=$NAME V41_GGUF_OUT=$GGUF V41_GGUF_REPO=${REPO#*/}
# 12-15: NVMe ~59 GiB free (< 60 + 42 needed for one 20G shard); the run staged shards on a second (USB) drive,
# V41_SHARD_DIR (default: next to release.json). Each shard is deleted after upload.
export V41_SHARD_DIR=${V41_SHARD_DIR:-$GW/release_shards} V41_SHARD_FLOOR_GIB=${V41_SHARD_FLOOR_GIB:-40}
# ---- 1. pre-upload audit (the unsplit GGUF's KVs are the shards' KVs plus split.*)
if [ "$(verdict $REL)" != PASS ]; then
  [ -s $GGUF ] || fail 2 "unsplit $GGUF missing and release.json not PASS"
  cpu $PY -I ops/r1214/release_audit.py $GGUF $FILES --out $G/audit_gguf_pre.json || fail 3 "pre-upload audit FAIL (see $G/audit_gguf_pre.json)"
  # ---- 2. shards (PRIVATE)
  act "UP-GGUF shards -> $REPO (private, audit PASS)"; mark r1214_up_gguf note='"uploading shards (private)"' frac=0.1
  timeout 12h systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env CUDA_VISIBLE_DEVICES= $PY -I ops/gguf/release_shards.py
  say "release_shards rc=$? (its own tensor-info check compares raw shapes; release_verify.py is the registered check)"
  [ -s $REL ] || fail 4 "release_shards wrote no release.json"
  timeout 2h systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env CUDA_VISIBLE_DEVICES= $PY -I ops/gguf/release_verify.py \
    || fail 4 "release_verify FAIL (see $REL)"
fi
[ "$(verdict $REL)" = PASS ] || fail 4 "release.json not PASS"
SHARDS=$(python3 -I -c "import json; print(' '.join(sorted(json.load(open('$REL'))['shards'])))")
say "shards on the Hub (verified): $SHARDS"
# ---- 3. card + 4. audit
cpu $PY -I ops/r1214/make_cards.py gguf --gates $G --release $REL --mmproj $MM $DRARG --out $CARD || fail 1 "card generation"
cpu $PY -I ops/r1214/release_audit.py $CARD $FILES --out $G/audit_gguf.json || fail 3 "release audit FAIL (see $G/audit_gguf.json)"
# ---- 5. upload the non-shard files
pairs="README.md=$CARD LICENSE=$LIC $(basename $MM)=$MM"; [ -n "$DRARG" ] && pairs="$pairs $(basename $DR)=$DR"
cpu $HR map --out $RD/gguf_map.json $pairs || fail 1 "upload map"
timeout 6h $HR upload --repo $REPO --map $RD/gguf_map.json --msg "1214 U312 GGUF release" || fail 4 "upload"
# ---- 6. verify (shards were hashed vs the Hub by release_shards/release_verify; deleted locally after upload)
python3 -I - $REL $RD/gguf_map.json <<'P' || fail 4 "a shard name collides with the upload map"
import json, sys
rel, m = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
assert not set(rel["shards"]) & set(m)
P
timeout 2h nice -n 19 $HR verify --repo $REPO --map $RD/gguf_map.json --out $G/verify_gguf.json --allow-extra $SHARDS \
  || fail 4 "remote verify FAIL (see $G/verify_gguf.json)"
$PY -I - $REL $G/verify_gguf.json "$REPO" <<'P' || fail 4 "shards missing on the Hub"  # .venv: system python3 has no huggingface_hub
import json, sys
from huggingface_hub import HfApi
rel, ver, repo = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
hub = {s.rfilename: s for s in HfApi().model_info(repo, files_metadata=True).siblings}
bad = [n for n, m in rel["shards"].items() if n not in hub or hub[n].size != m["bytes"] or hub[n].lfs.sha256 != m["sha256"]]
assert not bad, bad
print(f"{len(rel['shards'])} shards == release.json (size + LFS sha256)")
P
cpu $HR readme --repo $REPO --out $RD/gguf_README.remote.md || fail 4 "remote README download"
cmp -s $RD/gguf_README.remote.md $CARD || fail 4 "remote README differs from the generated card"
cpu $PY -I ops/r1214/release_audit.py $RD/gguf_README.remote.md --out $G/audit_gguf_remote.json || fail 3 "remote audit FAIL"
# ---- 7. public
$HR public --repo $REPO || fail 5 "flip to public"
python3 -I - "$G" "$REPO" "$REL" "$dv" <<'P' > $G/shipped_gguf.json || fail 5 "shipped record"
import json, sys, time
G, repo, rel, dv = sys.argv[1:]
v, r, g = json.load(open(f"{G}/verify_gguf.json")), json.load(open(rel)), json.load(open(f"{G}/g_gguf.json"))
print(json.dumps({"repo": repo, "public": True, "commit": v["sha"], "shards": len(r["shards"]),
                  "gguf_bytes": sum(x["bytes"] for x in r["shards"].values()), "drafter": dv == "PASS",
                  "validate": {k: g["validate"].get("G1", {}).get(k) for k in ("kl32_gguf", "kl32_ctrl", "diff")},
                  "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))
P
line=$(python3 -I -c "
import json; d=json.load(open('$G/shipped_gguf.json')); v=d['validate']
print(f\"SHIPPED GGUF {d['repo']} public @ {d['commit'][:10]} ({d['shards']} shards, {d['gguf_bytes']/1e9:.1f} GB; mmproj; drafter {'included' if d['drafter'] else 'NOT included (G-DRAFT FAIL)'}; release audit PASS x3, shard + file sha verify PASS; G-GGUF kl32 gguf {v['kl32_gguf']:.4f} vs engine {v['kl32_ctrl']:.4f}; comparative evals vs 1017 pending)\")")
echo "- $(date -Is) [DeepSeek-1214] RESULT $line" >> $R/docs/SPRINT_LOG.md
act "$line"; say "$line"
mark r1214_up_gguf done=NOW frac=1.0 note='"SHIPPED public"'
