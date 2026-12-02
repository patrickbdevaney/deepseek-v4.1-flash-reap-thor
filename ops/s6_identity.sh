#!/usr/bin/env bash
# S6 sidecar identity check: no sidecar vs all-zero sidecar must give md5-identical greedy ids (8k prompt, 64 tokens).
set -uo pipefail
export GPUQ_MIN_GIB=108 V41_BIN=/home/patrickd/v41-s5/cuda/build/v41_decode
cd /home/patrickd/deepseek-v4.1-flash-reap-thor
ops/zenith/gpuq.sh s6-id-none ops/fa/fa_arm.sh S6ID_none /home/patrickd/models/v41-work/thor/KU312 /home/patrickd/models/v41-work/thor/KU312/keepset.json 524288 ops/logs/s0/ids/ids_8192.txt 64 1 "V41_SFX=0" "" >> ops/logs/s6.log 2>&1
ops/zenith/gpuq.sh s6-id-zero ops/fa/fa_arm.sh S6ID_zero /home/patrickd/models/v41-work/thor/KU312 /home/patrickd/models/v41-work/thor/KU312/keepset.json 524288 ops/logs/s0/ids/ids_8192.txt 64 1 "V41_SFX=0 V41_S6_SIDECAR=/home/patrickd/models/v41-work/s6/zero" "" >> ops/logs/s6.log 2>&1
/home/patrickd/deepseek-v4.1-flash-reap-thor/.venv/bin/python -I -c "
import json,hashlib; m=lambda t: hashlib.md5(json.dumps(json.load(open(f'ops/logs/fa/bench/S6ID_{t}.json'))['ids']).encode()).hexdigest()
a,b=m('none'),m('zero'); print('[s6] identity', 'PASS' if a==b else 'FAIL', a, b)" >> ops/logs/s6.log 2>&1
