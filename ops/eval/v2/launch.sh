#!/usr/bin/env bash
# PROTOCOL_V2 server session through the GPU lane. Run as a systemd unit or from a gpu_chain queue item.
#   ops/eval/v2/launch.sh LAUNCH PHASE [suite,suite]        e.g. launch.sh B smoke ; launch.sh B pilot
set -uo pipefail
cd /home/patrickd/deepseek-v4.1-flash-reap-thor
export GPUQ_MIN_GIB=108
exec ops/zenith/gpuq.sh "eval-$1-$2" .venv/bin/python -I ops/eval/v2/launch.py session --launch "$1" --phase "$2" ${3:+--suites "$3"} \
  >> ops/logs/eval_launch.log 2>&1
