#!/bin/bash
# 1214 SHIP gpu_chain line: G-SMOKE (engine loads; 8k AR >= 24.0 tok/s; 20 smoke prompts) + G-KL (16 held-out rows).
# Shipped v1.1 binaries from $V41_ENGINE (env1214.sh; unchanged). Resumable: s5_g3 skips scored rows; finished parts are skipped.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env1214.sh"
cd $R; exec >> $R/ops/logs/1214_gate.log 2>&1
B=${B1214:-$W14/thor/KU312}; KEEP=$B/keepset.json; OVL=${OVL1214:-$B/overlay_nvfp4_gptq}
BIN=$V41_ENGINE/cuda/build/v41_decode; G=$W14/gates
export V41_ENGRAM_DIR=$W14/engram_rows
say "start build $B overlay $OVL"; mark r1214_gate started=NOW note='"running"'
for f in $KEEP $B/thor.json $OVL $W14/engram_rows/engram_L1.v41rows $W14/engram_rows/engram_L14.v41rows $G/gkl_rows.json; do
  [ -e $f ] || { say "FAIL missing $f"; mark r1214_gate note='"FAIL missing inputs"'; act "gate FAIL: missing $f"; exit 2; }
done
# ---- G-KL
rows=$(python3 -c "import json;d=json.load(open('$G/gkl_rows.json'));r=d['rows'] if isinstance(d,dict) else d;print(','.join(str(x['row'] if isinstance(x,dict) else x) for x in r))")
if [ ! -s $G/g_kl.json ]; then
  GPUQ_MIN_GIB=108 timeout 6h ops/zenith/gpuq.sh 1214-gkl env V41_BIN=$BIN V41_G3_PANEL=x1214 V41_G3_OUT=$G/gkl V41_G3_ROWS=$rows \
    V41_G3_OVERLAY=$OVL $PY $V41_ENGINE/ops/s5/s5_g3.py kl U312g-1214 $B $KEEP || { say "FAIL G-KL scoring"; act "G-KL scoring FAIL"; exit 3; }
  $PY -I ops/r1214/g_kl.py $G/gkl U312g-1214; say "G-KL rc=$?"
fi
act "G-KL $(python3 -c "import json;d=json.load(open('$G/g_kl.json'));print(d['verdict'],'kl32 %.4f top-1 %.4f'%(d['kl32'],d['top1']))")"
# ---- G-SMOKE part 1: 8k AR speed (same harness as the registered 24.0 floor: lever-1 KU312L1g_c8k_ar)
tag=KU312g1214_c8k_ar
if [ ! -s ops/logs/fa/bench/$tag.json ]; then
  GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh 1214-ar8k env V41_BIN=$BIN V41_ENGRAM_DIR=$W14/engram_rows ops/fa/fa_arm.sh $tag $B $KEEP 524288 \
    ops/logs/s0/ids/ids_8192.txt 256 3 "V41_SFX=0 DSV4_NVFP4_OVERLAY=$OVL" "" || say "AR arm rc!=0"
fi
# ---- G-SMOKE amendment (12-14 coordinator, before data): 8k spec K=3, 200k AR (reported + gated floors below)
farm() {  # tag ids envs extra
  [ -s ops/logs/fa/bench/$1.json ] && return 0
  GPUQ_MIN_GIB=108 ops/zenith/gpuq.sh 1214-$1 env V41_BIN=$BIN V41_ENGRAM_DIR=$W14/engram_rows FA_TIMEOUT=5h ops/fa/fa_arm.sh $1 $B $KEEP 524288 \
    ops/logs/s0/ids/$2 256 3 "$3" "$4" || say "arm $1 rc!=0"
}
farm KU312g1214_c8k_spec ids_8192.txt "DSV4_NVFP4_OVERLAY=$OVL" "--spec 3"
farm KU312g1214_c200k_ar ids_200000.txt "V41_SFX=0 DSV4_NVFP4_OVERLAY=$OVL" ""
# ---- G-SMOKE part 2: 20 prompts on the v1.1 server. The shipped binary ($V41_ENGINE, f06df70) is launched directly with
# the v1.1 argument set (--spec 3, NVFP4 overlay env) instead of through a start.sh, so the GPTQ overlay is explicit.
# Same argv the 1017 U312g engine served with. (The gated f06df70 build predates the TempQuant sampling default, which
# only changes sampled requests; this smoke is greedy.)
if [ ! -s $G/smoke_engine.json ]; then
  GPUQ_MIN_GIB=108 timeout 3h ops/zenith/gpuq.sh 1214-smoke bash -c "
    cd $V41_ENGINE/cuda && DSV4_NVFP4_OVERLAY=$OVL setsid ./build/v41_server --ckpt $B --keepset $KEEP --engram $W14/engram_rows \
      --seqmax 32768 --host 127.0.0.1 --port 8014 --model DeepSeek-V4.1-Flash-1214-U312 --spec 3 > $R/ops/logs/1214_smoke_server.log 2>&1 &
    for i in \$(seq 180); do curl -sf http://127.0.0.1:8014/v1/models >/dev/null && break; sleep 10; done
    $PY -I $R/ops/r1214/smoke.py --base http://127.0.0.1:8014 --model DeepSeek-V4.1-Flash-1214-U312 --out $G/smoke_engine.json; rc=\$?
    p=\$(pgrep -x v41_server); [ -n \"\$p\" ] && kill \$p; for i in \$(seq 60); do pgrep -x v41_server >/dev/null || break; sleep 2; done
    exit \$rc" ; say "smoke rc=$?"
fi
$PY -I - <<P
import json, os
G = "$G"; ar = json.load(open("$R/ops/logs/fa/bench/$tag.json")) if os.path.exists("$R/ops/logs/fa/bench/$tag.json") else {}
sm = json.load(open(G + "/smoke_engine.json")) if os.path.exists(G + "/smoke_engine.json") else {}
tok = ar.get("decode_tok_s")
B = "$R/ops/logs/fa/bench/"
def j(t): return json.load(open(B + t + ".json")) if os.path.exists(B + t + ".json") else {}
def minmem(t):
    f = B + t + ".mem"
    v = [int(l.split()[1]) for l in open(f) if len(l.split()) == 2] if os.path.exists(f) else []
    return min(v) / 1048576 if v else None
sp, lc = j("KU312g1214_c8k_spec"), j("KU312g1214_c200k_ar")
mems = {t: minmem(t) for t in ("$tag", "KU312g1214_c8k_spec", "KU312g1214_c200k_ar")}
mem_ok = all(m is not None and m >= 3.0 for m in mems.values())
tok200 = lc.get("decode_tok_s")
pf = 8192 / (ar["prefill_ms"] / 1000) if ar.get("prefill_ms") else None
tpv = sp.get("tok_per_verify")
v = "PASS" if (tok or 0) >= 24.0 and (tok200 or 0) >= 22.0 and mem_ok and sm.get("verdict") == "PASS" else "FAIL"
out = {"gate": "G-SMOKE", "verdict": v, "ar8k_tok_s": tok, "ar8k_floor": 24.0, "ar200k_tok_s": tok200, "ar200k_floor": 22.0,
       "min_memavail_gib": mems, "mem_floor_gib": 3.0, "deterministic": {"ar8k": ar.get("deterministic"), "ar200k": lc.get("deterministic")},
       "reported": {"spec8k_tok_s": sp.get("decode_tok_s"), "spec8k_tok_per_verify": tpv,
                    "spec8k_acceptance": (tpv - 1) / 3 if tpv else None, "prefill8k_tok_s": pf},
       "ref_1017": {"ar8k": 24.91, "spec8k": 29.04, "ar200k": 23.35, "prefill8k": 581},
       "smoke": {k: sm.get(k) for k in ("verdict", "n", "n_ok", "loops", "parallel_max_calls")}, "build": "$B", "overlay": "$OVL"}
json.dump(out, open(G + "/g_smoke.json", "w"), indent=1); print("G-SMOKE", v, tok, out["smoke"])
P
kl=$(python3 -c "import json;print(json.load(open('$G/g_kl.json'))['verdict'])"); sm=$(python3 -c "import json;print(json.load(open('$G/g_smoke.json'))['verdict'])")
act "G-SMOKE $sm ($(python3 -c "import json;d=json.load(open('$G/g_smoke.json'));print('AR8k',d['ar8k_tok_s'],'AR200k',d['ar200k_tok_s'],'minmem',d['min_memavail_gib'],'reported',d['reported'],'smoke',d['smoke'])"))"
if [ "$kl" = PASS ] && [ "$sm" = PASS ]; then mark r1214_gate done=NOW frac=1.0 note='"G-KL + G-SMOKE PASS"'; exit 0; fi
mark r1214_gate note='"FAIL: G-KL '$kl' G-SMOKE '$sm' (see gates/*.json; bug until proven otherwise)"'; exit 1
