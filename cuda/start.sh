#!/bin/bash
# Launch v41_server (OpenAI-compatible) for a DeepSeek-V4.1-Flash Thor build (1214 384E or 312E, 1017 U312 or 1017
# REAP192) on one Jetson AGX Thor.
#
#   ./start.sh                    32K context, port 8000, NVFP4 dense overlay on, DSpark speculation K=3
#   SPEC=0 ./start.sh             plain decoding (frees ~6 GiB)
#   SEQMAX=131072 ./start.sh
#
# Settings (environment):
#   CKPT        the thor-v1 build (e.g. hf download patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-312E-Thor)
#                                                                      default ~/models/DeepSeek-V4.1-Flash-1017-REAP192-Thor
#   ENGRAM_DIR  engram_L1.v41rows / engram_L14.v41rows on NVMe         default $CKPT/engram_rows
#   SEQMAX      context ceiling (sizes the KV caches)                  default 32768
#   OVERLAY     1 = serve the dense weights from an NVFP4 overlay      default 1
#   OVERLAY_DIR the overlay directory   default $CKPT/overlay_nvfp4_gptq if present (lever 1, GPTQ-rounded), else
#               $CKPT/overlay_nvfp4 (RTN, the S10-evaluated overlay)
#   SPEC        DSpark drafts per verify with the checkpoint's own drafter (0 = off)   default 3
#   EXPERTS     384 = serve all 384 experts per layer: the 72 pruned by U312 (and the 15 least-used residents) are read
#               from NVMe on demand into a 16-slot cache per layer. Needs $CKPT/tail384 on a local NVMe drive.
#                                                                      default 384 if $CKPT/tail384 exists, else 312
#               312 = the plain U312 engine path (tail384 is ignored)
#   MODEL_NAME  name the server reports                                default derived from CKPT (1214 / 1017 U312 / REAP192)
#   HOST PORT   listen address                                         default 127.0.0.1 8000
#   EXTRA       further v41_server arguments, appended verbatim
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
CKPT=${CKPT:-$HOME/models/DeepSeek-V4.1-Flash-1017-REAP192-Thor}
ENGRAM_DIR=${ENGRAM_DIR:-$CKPT/engram_rows}
SEQMAX=${SEQMAX:-32768}
OVERLAY=${OVERLAY:-1}
SPEC=${SPEC:-3}         # held-out: 1.345x mean over AR, never below 1.0x; greedy ids identical
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}

die() { echo "start.sh: $*" >&2; exit 1; }

[ -x "$here/build/v41_server" ] || die "no build/v41_server; run scripts/build_v41.sh v41_server first"
KEEPSET=$CKPT/reap_keepset.json
[ -f "$KEEPSET" ] || KEEPSET=$CKPT/keepset.json     # U312 builds also name it keepset.json
for f in thor.json globals.safetensors layer-39.safetensors tokenizer.json; do
    [ -f "$CKPT/$f" ] || die "missing $CKPT/$f"
done
[ -f "$KEEPSET" ] || die "missing $CKPT/reap_keepset.json (or keepset.json)"
for l in 1 14; do
    [ -f "$ENGRAM_DIR/engram_L$l.v41rows" ] || die "missing $ENGRAM_DIR/engram_L$l.v41rows (see README, 'Engram row files')"
done
case $(realpath "$ENGRAM_DIR") in /media/*|/mnt/usb*) die "ENGRAM_DIR is on removable media; copy the row files to NVMe" ;; esac

# Thor has unified memory: a second model-loading process beside this one can hard-reboot the box.
for p in v41_server v41_decode llama-server llama-cli llama-mtmd-cli vllm; do
    pgrep -x "$p" >/dev/null && die "$p is already running; stop it first (unified memory)"
done
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
if [ "$avail" -lt 112 ]; then
    echo "start.sh: only $avail GiB available; dropping page cache" >&2
    sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
    avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    [ "$avail" -ge 108 ] || die "only $avail GiB available, need ~108"
fi

if [ "$OVERLAY" = 1 ]; then
    if [ -z "${OVERLAY_DIR:-}" ]; then
        OVERLAY_DIR=$CKPT/overlay_nvfp4
        [ -d "$CKPT/overlay_nvfp4_gptq" ] && OVERLAY_DIR=$CKPT/overlay_nvfp4_gptq
    fi
    [ -d "$OVERLAY_DIR" ] || die "OVERLAY=1 but no $OVERLAY_DIR"
    export DSV4_NVFP4_OVERLAY=$OVERLAY_DIR
fi

TAIL=$CKPT/tail384
if [ -z "${EXPERTS:-}" ]; then EXPERTS=312; [ -d "$TAIL" ] && EXPERTS=384; fi
case $EXPERTS in
384)
    [ "$(ls "$TAIL"/L??.v41tail 2>/dev/null | wc -l)" = 40 ] || die "EXPERTS=384 needs the 40 L??.v41tail files in $TAIL"
    [ -f "$TAIL/demote.json" ] || die "missing $TAIL/demote.json"
    case $(realpath "$TAIL") in /media/*|/mnt/usb*) die "tail384 is on removable media; keep it on NVMe" ;; esac
    # the configuration the 384E gates ran: ASYNC tail cache, 16 slots per layer, at least 3 GiB of host memory kept free
    export V41_LF=1 V41_LF_MODE=${V41_LF_MODE:-async} V41_LF_K=${V41_LF_K:-16} V41_LF_RESERVE_GIB=${V41_LF_RESERVE_GIB:-3}
    export V41_LF_DIR=$TAIL V41_DEMOTE=$TAIL/demote.json V41_C1_MB=${V41_C1_MB:-512} V41_EMBED_NVME=1 V41_VISION_LAZY=1
    ;;
312) unset V41_LF V41_DEMOTE ;;
*) die "EXPERTS must be 384 or 312" ;;
esac
if [ -z "${MODEL_NAME:-}" ]; then
    [ "$EXPERTS" = 384 ] && MODEL_NAME=DeepSeek-V4.1-Flash-1214-384E
fi
if [ -z "${MODEL_NAME:-}" ]; then
    case $CKPT in *1214*) MODEL_NAME=DeepSeek-V4.1-Flash-1214-U312 ;;
                  *U312*) MODEL_NAME=DeepSeek-V4.1-Flash-1017-U312 ;; *) MODEL_NAME=DeepSeek-V4.1-Flash-1017-REAP192 ;; esac
fi
args=(--ckpt "$CKPT" --keepset "$KEEPSET" --engram "$ENGRAM_DIR" --seqmax "$SEQMAX"
      --host "$HOST" --port "$PORT" --model "$MODEL_NAME")
[ "$SPEC" -gt 0 ] && args+=(--spec "$SPEC")
echo "start.sh: v41_server ${args[*]} ${EXTRA:-}" >&2
# shellcheck disable=SC2086
exec "$here/build/v41_server" "${args[@]}" ${EXTRA:-}
