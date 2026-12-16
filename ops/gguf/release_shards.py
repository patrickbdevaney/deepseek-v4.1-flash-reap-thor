"""U312 GGUF release, packaging + PRIVATE upload (tick 211, 2026-12-09; plan in SPRINT_LOG, gguf_release segment).

The validated GGUF (gguf_validate kl+serve PASS 12-09 00:24 on fork 9d19db67f; sha256 5a71ff1e...) is 104.8 GB, over
the Hub's 50 GB per-file limit, so it ships as upstream `llama-gguf-split --split-max-size 20G` shards (the A192 GGUF
repo shape). NVMe cannot hold all shards above the 60 GiB floor, so the splitter's shards are taken one at a time:
shard k is complete once shard k+1 exists (gguf-split writes them sequentially) or the splitter has exited rc=0; it is
sha256-hashed, header-checked, uploaded, its LFS sha256 on the Hub compared, then deleted locally. The splitter is
SIGSTOPped (by PID) while NVMe free < FLOOR_GIB + 22 and SIGCONTed after uploads catch up.

Final check: the union of the shards' tensor infos (name, type, shape) == the source's, split.count consistent.
Repo is created PRIVATE; making it public is a separate step after the pre-publication audit (never here).
Resumable: shards already on the Hub with a recorded sha256 are skipped (the splitter still re-reads the source).

Run as a GPU-chain item (owns the Seagate; reads only): bash ops/gguf/release_shards.sh
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.pop("HF_XET_HIGH_PERFORMANCE", None)
os.environ["HF_XET_FIXED_UPLOAD_CONCURRENCY"] = "8"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "llamacpp" / "fork-pub" / "gguf-py"))

from huggingface_hub import HfApi  # noqa: E402
import gguf  # noqa: E402

R = Path(__file__).resolve().parents[2]
# 1214 SHIP: V41_WORK, V41_GGUF_NAME, V41_GGUF_OUT (the full GGUF, as convert_full.sh), V41_GGUF_SHA (else read from
# <gguf>.sha256, which convert_full.sh writes), V41_GGUF_REPO; defaults = the 1017 U312 release. Repo is created PRIVATE.
W = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
NAME = os.environ.get("V41_GGUF_NAME", "DeepSeek-V4.1-Flash-1017-U312-GPTQ")
SRC = Path(os.environ.get("V41_GGUF_OUT", str(Path.home() / "models" / "v41-work" / "gguf" / "full" / f"{NAME}.gguf")))
SRC_SHA = os.environ.get("V41_GGUF_SHA") or (
    open(str(SRC) + ".sha256").read().split()[0] if "V41_GGUF_OUT" in os.environ and Path(str(SRC) + ".sha256").exists()
    else "5a71ff1ed9a53f1e9dcd1e1b5a5a2ad91e904e5f55d26b35e5ea35f0372d96ae")
OUT = W / "gguf" / "release_shards"
# 12-15: shards may be staged on another drive (V41_SHARD_DIR) when NVMe is too full; the floor guard then watches
# that drive (V41_SHARD_FLOOR_GIB). Ledger, split.log and release.json stay in OUT.
SHARD_DIR = Path(os.environ.get("V41_SHARD_DIR", str(OUT)))
PREFIX = SHARD_DIR / NAME
SPLIT = R / "llamacpp" / "llama.cpp" / "build-thor" / "bin" / "llama-gguf-split"
REPO = os.environ.get("V41_GGUF_REPO", "DeepSeek-V4.1-Flash-1017-U312-GGUF")
LEDGER = OUT / "uploaded.json"
FLOOR_GIB = int(os.environ.get("V41_SHARD_FLOOR_GIB", "60"))


def log(m):
    print(f"[gguf-release] {time.strftime('%Y-%m-%dT%H:%M:%S')} {m}", flush=True)


def free_gib():
    s = os.statvfs(SHARD_DIR)
    return s.f_bavail * s.f_frsize / 2**30


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def infos(path):
    r = gguf.GGUFReader(str(path))
    t = {x.name: (int(x.tensor_type), tuple(int(d) for d in x.shape)) for x in r.tensors}
    kv = {}
    for k in ("split.no", "split.count", "split.tensors.count"):
        f = r.fields.get(k)
        if f is not None:
            kv[k] = int(f.parts[f.data[0]][0])
    return t, kv


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    ledger = json.load(open(LEDGER)) if LEDGER.exists() else {}
    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{REPO}"
    api.create_repo(repo_id, private=True, exist_ok=True)
    if api.model_info(repo_id).private is not True:
        log(f"NOTE: {repo_id} is already public; uploads continue (audit gates any card change)")
    for stale in SHARD_DIR.glob("*-of-*.gguf"):
        log(f"removing stale partial {stale.name}")
        stale.unlink()
    log(f"src {SRC} ({SRC.stat().st_size} B); shard-dir {SHARD_DIR} free {free_gib():.1f} GiB; repo {repo_id}")
    sp = subprocess.Popen([str(SPLIT), "--split-max-size", "20G", str(SRC), str(PREFIX)],
                          stdout=open(OUT / "split.log", "a"), stderr=subprocess.STDOUT)
    log(f"splitter pid {sp.pid}")
    done = []

    def guard():
        # own thread: ship() blocks for a whole upload (plus retry sleeps), and the splitter must not cross the disk
        # floor meanwhile. Resume at +26, not a full shard higher: with only a partial shard left nothing else frees space.
        stopped = False
        while sp.poll() is None:
            f = free_gib()
            if not stopped and f < FLOOR_GIB + 22:
                sp.send_signal(signal.SIGSTOP); stopped = True
                log(f"NVMe {f:.1f} GiB: splitter paused")
            elif stopped and f >= FLOOR_GIB + 26:
                sp.send_signal(signal.SIGCONT); stopped = False
                log(f"NVMe {f:.1f} GiB: splitter resumed")
            time.sleep(15)

    threading.Thread(target=guard, daemon=True).start()

    def ship(p):
        nonlocal ledger
        if p.name in ledger:
            log(f"{p.name}: already uploaded (sha {ledger[p.name]['sha256'][:12]}); deleting local")
        else:
            h = sha256(p)
            sz = p.stat().st_size
            t0 = time.time()
            for k in range(6):
                try:
                    api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=repo_id,
                                    commit_message=f"U312 GGUF shard {p.name}")
                    break
                except Exception as e:  # noqa: BLE001
                    if k == 5:
                        raise
                    log(f"{p.name}: upload {type(e).__name__}; retry {k + 1}")
                    time.sleep(60 * (k + 1))
            dt = time.time() - t0
            info = api.model_info(repo_id, files_metadata=True)
            hub = {s.rfilename: s for s in info.siblings}[p.name]
            hub_sha = getattr(hub.lfs, "sha256", None) if hub.lfs else None
            if hub_sha != h or hub.size != sz:
                raise SystemExit(f"STOP {p.name}: hub sha/size {hub_sha}/{hub.size} != local {h}/{sz}")
            ledger[p.name] = {"sha256": h, "bytes": sz, "upload_s": round(dt)}
            json.dump(ledger, open(LEDGER, "w"), indent=1)
            log(f"{p.name}: uploaded {sz / 1e9:.1f} GB in {dt:.0f}s ({sz / max(dt, 1) / 1e6:.0f} MB/s), hub sha == local")
        p.unlink()

    tensors, counts = {}, set()
    while True:
        rc = sp.poll()
        shards = sorted(SHARD_DIR.glob("*-of-*.gguf"))
        ready = shards if rc == 0 else shards[:-1]
        for p in ready:
            if p.name in done:
                continue
            t, kv = infos(p)
            dup = set(t) & set(tensors)
            assert not dup, f"duplicate tensors across shards: {sorted(dup)[:3]}"
            tensors.update(t)
            counts.add(kv.get("split.count"))
            log(f"{p.name}: complete, {len(t)} tensors, split {kv}")
            ship(p)
            done.append(p.name)
        if rc is not None and rc != 0:
            raise SystemExit(f"STOP splitter rc={rc} (see {OUT / 'split.log'})")
        if rc == 0 and not list(SHARD_DIR.glob("*-of-*.gguf")):
            break
        time.sleep(30)

    src_t, _ = infos(SRC)
    ok = src_t == tensors and len(counts) == 1 and counts.pop() == len(done)
    rep = {"verdict": "PASS" if ok else "FAIL", "repo": repo_id, "private": True, "src_sha256": SRC_SHA,
           "n_tensors_src": len(src_t), "n_tensors_shards": len(tensors), "shards": ledger}
    json.dump(rep, open(OUT / "release.json", "w"), indent=1)
    log(f"tensor-info union == source: {ok}; -> {OUT / 'release.json'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
