#!/usr/bin/env bash
# 1214 SHIP dry run of ops/r1214/build_sweep.sh on layers 0 and 1 (1214 shards 3 and 4), everything under
# $DRY = $W/1214/scratch/dry, with stand-ins for inputs the S1 pass has not produced yet:
#   plan        the 1017 U312 allocation (ops/s5/alloc/alloc_U312.json)
#   importance  the 1017 s03/s1 banks (S5_IMP_WORK=$W)
#   lever-1     a 2-row mini S1-layout corpus (rows of $W/corpus, cut to DRY_TOK tokens each) in $DRY/work/s1/corpus_dry,
#               its s03 hash + Engram-L1 rows gathered from ENGRAM_ROWS (default the 1214 row files)
# Ring with --no-delete (shards 3/4 stay). Launch detached:
#   systemd-run --user --unit=v41-1214-dry --working-directory=$V41_REPO bash -c "exec ops/r1214/dry_run.sh < /dev/null"
set -uo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); W=${V41_WORK_ROOT:-$HOME/models/v41-work}; DRY=${DRY:-$W/1214/scratch/dry}
cd $R
PY="$R/.venv/bin/python -I"
LOG=$R/ops/logs/1214_dry.log
log() { echo "[dry] $(date -Is) $*" | tee -a $LOG; }
die() { log "STOP: $*"; exit 1; }
export V41_SRC=${V41_1214_SRC:-$HOME/models/DeepSeek-V4.1-Flash-1214} V41_REV=1589ebaad349c28fa53ee02584ff0b48c1728522
export V41_BASE_REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214 V41_TREE=v41_1214_tree.json
export V41_WORK=$DRY/work V41_S1=dry V41_LEVER1_ROOT=$DRY/lever1 V41_LEVER1_BUCKETS=general,code
ENGRAM_ROWS=${ENGRAM_ROWS:-$W/1214/engram_rows}; ENGRAM_SMALL=${ENGRAM_SMALL:-$W/1214/engram_small}
DRY_TOK=${DRY_TOK:-2048}; DRY_LAYERS=${DRY_LAYERS:-0 1}   # layer 1 needs the 1214 Engram-L1 row file + engram_small
mkdir -p $DRY/work/s1
for l in engram_rows:$ENGRAM_ROWS engram_small:$ENGRAM_SMALL; do
  n=${l%%:*}; t=${l#*:}; [ -L $DRY/work/$n ] || ln -s $t $DRY/work/$n
done
log "start: engram rows $(readlink $DRY/work/engram_rows), small $(readlink $DRY/work/engram_small), $DRY_TOK tok/row"
C=$DRY/work/s1/corpus_dry
if [ ! -s $C/manifest.json ]; then
  CUDA_VISIBLE_DEVICES= $PY - $W/corpus $C $DRY_TOK <<'EOF' >> $LOG 2>&1 || die "mini corpus"
import hashlib, json, sys
from pathlib import Path
import numpy as np
src, dst, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
rows = [json.loads(l) for l in open(src / "rows.jsonl")]
pick = [next(r for r in rows if r["bucket"] == b and not r["heldout"] and not r["images"] and r["length"] >= n) for b in ("general", "code")]
arr = {k: np.load(src / f"{k}.npy", mmap_mode="r") for k in ("tokens", "types", "valid")}
dst.mkdir(parents=True, exist_ok=True)
out = {k: np.concatenate([np.asarray(arr[k][r["offset"]:r["offset"] + n]) for r in pick]) for k in arr}
for k, v in out.items():
    np.save(dst / f"{k}.npy", v)
with open(dst / "rows.jsonl", "w") as fh:
    for i, r in enumerate(pick):
        fh.write(json.dumps({"row": i, "bucket": r["bucket"], "bucket_id": i, "offset": i * n, "length": n, "heldout": False,
                             "n_valid": int(out["valid"][i * n:(i + 1) * n].sum()), "images": [],
                             "docs": [{"source": f"v41-work/corpus row {r['row']} (first {n} tokens)", "tokens": n}]}) + "\n")
sha = hashlib.sha256(out["tokens"].tobytes()).hexdigest()
json.dump({"buckets": ["general", "code"], "rows": 2, "tokens_total": 2 * n, "tokens_valid": int(out["valid"].sum()),
           "max_row_len": n, "spec_hash": "dry-" + sha[:12], "tokens_sha256": sha, "dry_run": True}, open(dst / "manifest.json", "w"), indent=1)
print("mini corpus", dst, [r["row"] for r in pick])
EOF
fi
t0=$(date +%s)
systemd-run --user --scope -q -p MemoryMax=12G nice -n 19 env CUDA_VISIBLE_DEVICES= $PY ops/s03_saliency.py unit hash --kernels torch >> $LOG 2>&1 || die "s03 hash"
case " $DRY_LAYERS " in *" 1 "*)
  systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 env CUDA_VISIBLE_DEVICES= $PY ops/s03_saliency.py unit engram --layer 1 --engram-dir /nonexistent >> $LOG 2>&1 || die "s03 engram L1" ;;
esac
log "s03 hash (+ engram L1 if layer 1) in $(( $(date +%s) - t0 )) s"
[ -s $DRY/lever1/config.json ] || { CUDA_VISIBLE_DEVICES= $PY ops/levers/l1_gptq_overlay.py prep >> $LOG 2>&1 || die "lever1 prep"; }
[ -s $DRY/plan.json ] || { $PY ops/s5/s5_build.py plan --alloc ops/s5/alloc/alloc_U312.json --out $DRY/plan.json >> $LOG 2>&1 || die "plan"; }
log "inputs ready; sweep"
PLAN=$DRY/plan.json OUT=$DRY/KU312 S5_GLOBALS_DIR=$DRY/globals S5_IMP_WORK=$W LAYERS="$DRY_LAYERS" FINISH=0 \
  RING_NO_DELETE=1 TAG=1214dry LOG=$R/ops/logs/1214_dry_sweep.log ops/r1214/build_sweep.sh || die "sweep"
log "dry sweep done"
