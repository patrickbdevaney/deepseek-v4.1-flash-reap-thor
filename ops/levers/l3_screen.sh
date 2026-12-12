#!/usr/bin/env bash
# Lever 3 SCREEN = the registered restructure of the lever 3 gate (SPRINT_LOG 2026-12-07 14:24 "AMENDMENT (owner 12-07,
# fastest path ..." : screen of the trained candidate vs U312g on the 12 gguf_validate rows, paired kl32, 95% row-cluster
# bootstrap, seed 1207, PASS = upper CI bound < 0, plus the loop count on the S10 humanevalpack_rust items). The other
# lever 3 gate items run once on the combined v1.1 build (v11_gate), not here.
# Carried over from the tick-172 registration (plumbing, not quality): null result (best step 0 -> FAIL by
# construction, no GPU), P1 noop == U312g bit for bit on the full_a rows, P2 the gains file loaded (kl32 differs).
#   systemd-run --user --unit=v41-l3-screen --working-directory=REPO -p StandardOutput=append:REPO/ops/logs/l3_screen.log \
#     -p StandardError=append:REPO/ops/logs/l3_screen.log bash ops/levers/l3_screen.sh
set -uo pipefail
R=/home/patrickd/deepseek-v4.1-flash-reap-thor; W=/home/patrickd/models/v41-work; PY="$R/.venv/bin/python -I"
CAND=$W/lever3/cand; NOOP=$W/lever3/cand_noop; RES=$W/lever3/train/result.json; S=$W/screens/L3c
say() { echo "[l3-screen] $(date -Is) $*"; }
cd $R
[ -f $RES ] || { say "STOP: no $RES (lever 3 training did not finish)"; exit 1; }
BEST=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['best_step'])" $RES)
if [ "$BEST" = 0 ]; then
  mkdir -p $S
  echo "{\"arm\": \"L3c\", \"verdict\": \"FAIL\", \"reason\": \"best step 0: no distinct candidate (null result, registered tick 172)\", \"ts\": \"$(date -Is)\"}" > $S/screen.json
  say "NULL: best step 0 -> lever 3 screen FAIL by construction; no GPU used"; exit 0
fi
GSHA=$(sha256sum $W/lever3/train/best.safetensors | cut -d' ' -f1)
if [ -f $CAND/thor.json ] && [ "$(python3 -I -c "import json; print(json.load(open('$CAND/thor.json'))['lever3']['gains_sha256'])")" != "$GSHA" ]; then
  say "candidate dir holds other gains: moving it aside"; mv $CAND $CAND.stale-$(date +%Y%m%d%H%M%S)
fi
if [ ! -f $CAND/thor.json ]; then
  systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/levers/l3_candidate.py build --gains $W/lever3/train/best.safetensors --out $CAND \
    || { say "STOP: candidate build"; exit 1; }
fi
[ -f $NOOP/thor.json ] || { systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 $PY ops/levers/l3_candidate.py build --noop --out $NOOP || { say "STOP: noop build"; exit 1; }; }
say "best step $BEST, gains sha $GSHA; screen L3c"
SCREEN_REG='2026-12-07 14:24 interactive: **AMENDMENT (owner 12-07, "fastest path' SCREEN_RULE=l3-1207 SCREEN_LOOP=1 SCREEN_NOOP=$NOOP \
  SCREEN_LOG=$R/ops/logs/l3_screen.log bash ops/levers/screen.sh L3c $CAND $CAND/keepset.json
rc=$?
say "done rc=$rc"
exit $rc
