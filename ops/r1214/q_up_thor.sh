#!/bin/bash
# 1214 SHIP gpu_chain line (CPU only, no GPU): publish the gated 1214 Thor build.
#   needs   $W/1214/gates/g_kl.json + g_smoke.json both PASS (else exit 2), the build $W/1214/thor/KU312 complete
#   1. stage   ops/r1214/hfrel.py stage-thor: hardlinks of the build + both overlays (build_1214.json left out),
#              thor.json/keepset.json with local paths scrubbed (metadata strings only), sanitized gate JSONs -> gates/
#   2. card    ops/r1214/make_cards.py thor (numbers from the gate JSONs; fails on a missing gate)
#   3. audit   ops/r1214/release_audit.py over the exact upload set -> gates/audit_thor.json (FAIL = stop, exit 3)
#   4. upload  PRIVATE repo: ops/release/upload_u312.py (build + RTN overlay + manifest + LICENSE),
#              ops/release/upload_lever1.py (GPTQ overlay + manifest), hfrel upload (README, gates/)
#   5. verify  remote file list == upload set, sizes, LFS sha256 (git blob sha1 for small files) -> gates/verify_thor.json
#   6. audit   the remote README (+ generated manifests) again -> gates/audit_thor_remote.json; README == local card
#   7. public  update_repo_settings(private=False); RESULT line -> docs/SPRINT_LOG.md (append) + activity
# Engram row files are NOT uploaded (the card says how to build them from the 1214 base repo).
# Resumable: uploads skip files already on the Hub with the same hash; a finished run (gates/shipped_thor.json + public)
# exits 0 at once. Log ops/logs/1214_up_thor.log.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env1214.sh"
cd $R; exec >> $R/ops/logs/1214_up_thor.log 2>&1
REPO=patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-312E-Thor
B=${B1214:-$W14/thor/KU312}; G=$W14/gates; RD=$W14/release; ST=$RD/thor_stage; CARD=$RD/thor_README.md
LIC=$V41_SRC/LICENSE; HR="$PY -I $R/ops/r1214/hfrel.py"
cpu() { systemd-run --user --scope -q -p MemoryMax=${CPU_MEM:-6G} nice -n 19 env CUDA_VISIBLE_DEVICES= "$@"; }
fail() { local rc=$1; shift; say "FAIL: $*"; mark r1214_up_thor note="\"FAIL $*\""; act "UP-THOR FAIL: $*"; exit $rc; }
verdict() { python3 -I -c "import json,sys; print(json.load(open(sys.argv[1])).get('verdict'))" "$1" 2>/dev/null || echo missing; }
say "start repo $REPO build $B"
if [ -s $G/shipped_thor.json ]; then
  $HR private-check --repo $REPO; [ $? -eq 1 ] && { say "already shipped and public"; mark r1214_up_thor done=NOW frac=1.0; exit 0; }
fi
# ---- preconditions
for g in g_kl g_smoke; do
  v=$(verdict $G/$g.json); [ "$v" = PASS ] || { say "STOP: $g verdict $v (needs PASS)"; mark r1214_up_thor note="\"waiting: $g $v\""; exit 2; }
done
python3 -I - "$B" "$G" "$V41_REV" <<'P' || fail 2 "build/gate mismatch"
import json, os, sys
B, G, rev = sys.argv[1:]
tj = json.load(open(os.path.join(B, "thor.json")))
assert tj.get("complete") and tj.get("n_routed_experts") == 312, "build not complete / not 312"
assert tj.get("source_revision") == rev, f"source_revision {tj.get('source_revision')} != {rev}"
ks = json.load(open(os.path.join(B, "keepset.json")))["sha256"]
assert ks == tj["keepset_sha256"], "keepset.json != thor.json keepset_sha256"
sm = json.load(open(os.path.join(G, "g_smoke.json")))
assert os.path.realpath(sm.get("build", B)) == os.path.realpath(B), f"G-SMOKE ran on {sm.get('build')}, not {B}"
assert os.path.basename(sm.get("overlay", "overlay_nvfp4_gptq").rstrip("/")) == "overlay_nvfp4_gptq", "gated overlay is not GPTQ"
kl = json.load(open(os.path.join(G, "g_kl.json")))
prov = os.path.join(kl["run_root"], kl["arm"], "provenance.json")
if os.path.exists(prov):
    p = json.load(open(prov))
    assert os.path.realpath(p["ckpt"]) == os.path.realpath(B), f"G-KL scored {p['ckpt']}"
    assert p["overlay"] and p["overlay"].rstrip("/").endswith("overlay_nvfp4_gptq"), f"G-KL overlay {p['overlay']}"
print("gates belong to", B, "keepset", ks[:16])
P
KEEP=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['sha256'])" $B/keepset.json)
mark r1214_up_thor started=NOW note='"running"'
mkdir -p $RD
[ "$(df -BG --output=avail $W | tail -1 | tr -dc 0-9)" -ge 61 ] || fail 3 "NVMe below the 60 GiB floor"
# ---- 1. stage + 2. card
cpu $HR stage-thor --build $B --stage $ST --gates $G || fail 1 "stage"
cpu $PY -I ops/r1214/make_cards.py thor --gates $G --stage $ST --corpus-summary $W14/s1/corpus_summary_x1214.json \
  --out $CARD || fail 1 "card generation"
# ---- 3. audit (exact upload set: staged build, overlays, gates, card, licence)
cpu $PY -I ops/r1214/release_audit.py $ST $CARD $LIC --out $G/audit_thor.json; arc=$?
say "audit_thor $(verdict $G/audit_thor.json) rc=$arc"
[ $arc -eq 0 ] || fail 3 "release audit FAIL (see $G/audit_thor.json)"
# ---- 4. upload (PRIVATE; never flips visibility)
$HR private-check --repo $REPO; pc=$?
[ $pc -eq 1 ] && say "NOTE: $REPO already exists and is PUBLIC before this upload"
act "UP-THOR uploading $REPO (private, audit PASS)"; mark r1214_up_thor note='"uploading (private)"' frac=0.2
export V41_RELEASE_REPO=${REPO#*/} V41_RELEASE_BUILD=$ST V41_RELEASE_OVERLAY=$ST/overlay_nvfp4 V41_RELEASE_KEEPSET=$KEEP \
  V41_RELEASE_OVERLAY_GPTQ=$ST/overlay_nvfp4_gptq \
  V41_RELEASE_L1_MSG="GPTQ-rounded NVFP4 overlay (lever-1 recipe; the gated 1214 configuration)"
mkdir -p $W14/release
timeout 12h systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env CUDA_VISIBLE_DEVICES= $PY -I ops/release/upload_u312.py \
  || fail 4 "upload_u312.py"
timeout 6h systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env CUDA_VISIBLE_DEVICES= $PY -I ops/release/upload_lever1.py \
  || fail 4 "upload_lever1.py (overlay_nvfp4_gptq does not verify)"
# the exact upload set as {path_in_repo: local file}
cpu $HR map --out $RD/thor_map.json README.md=$CARD LICENSE=$LIC \
  overlay_nvfp4/MANIFEST.json=$W14/release/u312_overlay_manifest.json \
  overlay_nvfp4_gptq/MANIFEST.json=$W14/release/u312_overlay_gptq_manifest.json --dir =$ST || fail 1 "upload map"
timeout 6h $HR upload --repo $REPO --map $RD/thor_map.json --msg "1214 U312 Thor release" || fail 4 "card/gates upload"
# ---- 5. verify every remote file against the local upload set
timeout 6h nice -n 19 $HR verify --repo $REPO --map $RD/thor_map.json --out $G/verify_thor.json || fail 4 "remote verify FAIL (see $G/verify_thor.json)"
# ---- 6. second audit: what the Hub serves
cpu $HR readme --repo $REPO --out $RD/thor_README.remote.md || fail 4 "remote README download"
cmp -s $RD/thor_README.remote.md $CARD || fail 4 "remote README differs from the generated card"
cpu $PY -I ops/r1214/release_audit.py $RD/thor_README.remote.md $W14/release/u312_overlay_manifest.json \
  $W14/release/u312_overlay_gptq_manifest.json --out $G/audit_thor_remote.json || fail 3 "remote audit FAIL (see $G/audit_thor_remote.json)"
# public GitHub main must carry the 1214 env port for the card's Engram instructions (warning only, never blocks)
git -C $R fetch -q origin main 2>/dev/null
git -C $R show origin/main:ops/lib/env.py 2>/dev/null | grep -q V41_REV \
  || { say "WARN: public GitHub main lacks the V41_REV env port (ops/lib/env.py): the card's Engram row-file steps need it pushed"; \
       act "UP-THOR WARN: public GitHub main lacks the 1214 env port the card's Engram steps use"; }
# ---- 7. public
$HR public --repo $REPO || fail 5 "flip to public"
python3 -I - "$G" "$REPO" <<'P' > $G/shipped_thor.json || fail 5 "shipped record"
import json, sys, time
G, repo = sys.argv[1:]
v = json.load(open(f"{G}/verify_thor.json")); kl = json.load(open(f"{G}/g_kl.json")); sm = json.load(open(f"{G}/g_smoke.json"))
print(json.dumps({"repo": repo, "public": True, "commit": v["sha"], "files": v["n_files"], "bytes": v["bytes"],
                  "kl32": kl["kl32"], "top1": kl["top1"], "ar8k_tok_s": sm["ar8k_tok_s"], "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))
P
line=$(python3 -I -c "
import json; d=json.load(open('$G/shipped_thor.json'))
print(f\"SHIPPED Thor {d['repo']} public @ {d['commit'][:10]} ({d['files']} files, {d['bytes']/2**30:.1f} GiB; release audit PASS x2, remote sha verify PASS; G-KL kl32 {d['kl32']:.4f} top-1 {d['top1']:.4f}, G-SMOKE 8k AR {d['ar8k_tok_s']:.2f} tok/s; comparative evals vs 1017 pending)\")")
echo "- $(date -Is) [DeepSeek-1214] RESULT $line" >> $R/docs/SPRINT_LOG.md
act "$line"; say "$line"
mark r1214_up_thor done=NOW frac=1.0 note='"SHIPPED public"'
