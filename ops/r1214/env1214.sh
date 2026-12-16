# sourced by every 1214 SHIP driver
# Locations (environment, with defaults; set them for your machine):
#   V41_REPO       this repository                          default: two levels above this file
#   V41_WORK_ROOT  work root ($W; the 1214 run lives in $W/1214) default: $HOME/models/v41-work
#   V41_1214_SRC   the 1214 base checkpoint directory       default: $HOME/models/DeepSeek-V4.1-Flash-1214
#   V41_OK_DIR     sha-verified download markers            default: $HOME/models/v41_1214_ok
#   V41_ENGINE     checkout whose cuda/build holds the v1.1 v41_decode / v41_server used by the gates  default: $V41_REPO
_R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export V41_SRC=${V41_1214_SRC:-$HOME/models/DeepSeek-V4.1-Flash-1214} V41_WORK=${V41_WORK_ROOT:-$HOME/models/v41-work}/1214
export V41_REV=1589ebaad349c28fa53ee02584ff0b48c1728522 V41_BASE_REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214 V41_TREE=v41_1214_tree.json
export HF_XET_HIGH_PERFORMANCE=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_PROGRESS_BARS=1
R=${V41_REPO:-$_R}; W=${V41_WORK_ROOT:-$HOME/models/v41-work}; W14=$W/1214
PY=$R/.venv/bin/python; OK=${V41_OK_DIR:-$HOME/models/v41_1214_ok}
V41_ENGINE=${V41_ENGINE:-$R}
mkdir -p $W14/gates
say() { echo "[1214 $(basename $0)] $(date -Is) $*"; }
act() { mkdir -p $R/ops/logs; echo "[$(date -Iseconds)] [DeepSeek-1214] $*" >> $R/ops/logs/activity.log; }
mark() {  # mark SEGMENT key=json ...  (ops/progress/state/<seg>.json)
  MARK_DIR=$R/ops/progress/state python3 -I - "$@" <<'EOP'
import json, sys, os, datetime
seg, kv = sys.argv[1], sys.argv[2:]
os.makedirs(os.environ["MARK_DIR"], exist_ok=True)
p = os.path.join(os.environ["MARK_DIR"], f"{seg}.json")
d = json.load(open(p)) if os.path.exists(p) else {"started": None, "done": None, "frac": 0.0, "est_h": None, "skip": False, "note": ""}
now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
for x in kv:
    k, v = x.split("=", 1)
    d[k] = now if v == "NOW" else json.loads(v)
tmp = p + ".tmp"; json.dump(d, open(tmp, "w"), indent=1); os.replace(tmp, p)
EOP
}
waitfor() {  # waitfor <max_h> <test command...>: poll every 2 min
  local h=$1; shift; local t=$(( $(date +%s) + h * 3600 ))
  until "$@"; do [ $(date +%s) -gt $t ] && return 1; sleep 120; done
}
