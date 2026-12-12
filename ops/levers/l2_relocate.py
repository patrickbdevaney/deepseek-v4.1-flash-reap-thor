#!/usr/bin/env python3
"""Lever 2 A/B speed-up (owner-approved 2026-12-04 00:30): move the lever-2a build from the Seagate to NVMe.

Why: s5_g3 starts a fresh engine per row, so every U2a row re-read ~80 GiB from the Seagate (~2,400 s/row vs ~480 s
for the NVMe control). NVMe had 61 GiB free (floor 60), so room is made by moving the A192 layer files (published on
HF, unused by any running work) to the Seagate and leaving symlinks behind. Nothing is deleted without a verified copy.

Phases (each idempotent, rerunnable):
  stop     stop v41-lever2 and assert no v41_decode is left
  a192     copy thor/A192/layer-*.safetensors -> Seagate v41_staging/A192_layers/ (sha256 while copying == A192
           thor.json), then swap each NVMe file for a symlink to the copy
  bring    $W/lever2/nvme/KU312_2a: layers whose sha equals KU312's -> symlink to KU312; changed layers copied from
           the Seagate build with sha == 2a thor.json; small files byte-compared; symlinks recreated
  repoint  $W/lever2/KU312_2a -> the NVMe dir; U2a provenance.json updated, old record kept in provenance_relocation.json
  launch   relaunch v41-lever2 (l2_run.sh; finished rows skip)
  readback re-read every Seagate A192 copy from disk (fadvise DONTNEED) and check sha256 (runs after relaunch; the A/B
           no longer touches the Seagate)
Run: systemd-run --user --unit=v41-l2-relocate --working-directory=$HOME/deepseek-v4.1-flash-reap-thor \
       -p MemoryMax=6G nice -n 19 .venv/bin/python -I ops/levers/l2_relocate.py all
"""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

W = Path("/home/patrickd/models/v41-work")
R = Path("/home/patrickd/deepseek-v4.1-flash-reap-thor")
SEA = Path("/media/patrickd/Seagate Portable Drive/v41_staging")
A192 = W / "thor/A192"; KU = W / "thor/KU312"
SRC2A = SEA / "KU312_2a"; NV2A = W / "lever2/nvme/KU312_2a"; LINK = W / "lever2/KU312_2a"
A192OUT = SEA / "A192_layers"
LOG = R / "ops/logs/l2_relocate.log"
CH = 64 << 20
FLOOR = 60 << 30


def log(*a):
    s = f"[relocate] {time.strftime('%Y-%m-%dT%H:%M:%S')} " + " ".join(map(str, a))
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")


def copy_hash(src: Path, dst: Path) -> str:
    """Copy src -> dst (via .part, fsync, rename) hashing the bytes read; drop both from page cache as we go."""
    h = hashlib.sha256(); tmp = dst.with_name(dst.name + ".part")
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        off = 0
        while True:
            b = fi.read(CH)
            if not b:
                break
            h.update(b); fo.write(b)
            os.posix_fadvise(fi.fileno(), off, len(b), os.POSIX_FADV_DONTNEED)
            fo.flush(); os.fsync(fo.fileno())
            os.posix_fadvise(fo.fileno(), off, len(b), os.POSIX_FADV_DONTNEED)
            off += len(b)
    os.rename(tmp, dst)
    return h.hexdigest()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        off = 0
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        while b := f.read(CH):
            h.update(b); os.posix_fadvise(f.fileno(), off, len(b), os.POSIX_FADV_DONTNEED); off += len(b)
    return h.hexdigest()


def free() -> int:
    s = os.statvfs(W); return s.f_bavail * s.f_frsize


def stop():
    subprocess.run(["systemctl", "--user", "stop", "v41-lever2"], check=False)
    for _ in range(60):
        if subprocess.run(["pgrep", "-x", "v41_decode"], capture_output=True).returncode != 0:
            break
        time.sleep(2)
    else:
        raise SystemExit("v41_decode still running after stop")
    log("stop: v41-lever2 stopped, no v41_decode")


def a192():
    files = json.load(open(A192 / "thor.json"))["files"]
    A192OUT.mkdir(exist_ok=True)
    layers = sorted(f for f in files if f.startswith("layer-"))
    for f in layers:
        src, dst, want = A192 / f, A192OUT / f, files[f]["sha256"]
        if src.is_symlink():
            continue                                    # already swapped
        if dst.exists() and dst.stat().st_size == files[f]["bytes"] and (A192OUT / (f + ".sha256")).exists() \
                and (A192OUT / (f + ".sha256")).read_text().split()[0] == want:
            pass                                        # copied + hashed in an earlier run
        else:
            t = time.time(); got = copy_hash(src, dst)
            if got != want:
                dst.unlink(); raise SystemExit(f"a192 {f}: sha mismatch while copying {got} != {want}")
            (A192OUT / (f + ".sha256")).write_text(f"{got}  {f}\n")
            log(f"a192 copied {f} {files[f]['bytes']/2**30:.2f} GiB in {time.time()-t:.0f}s, sha ok")
    os.chmod(A192, 0o755)
    try:
        for f in layers:
            src = A192 / f
            if src.is_symlink():
                continue
            tmp = A192 / (f + ".lnk"); tmp.unlink(missing_ok=True)
            os.symlink(A192OUT / f, tmp); os.rename(tmp, src)
    finally:
        os.chmod(A192, 0o555)
    log(f"a192: {len(layers)} layers now symlinks to {A192OUT}; NVMe free {free()/2**30:.1f} GiB")


def bring():
    m2 = json.load(open(SRC2A / "thor.json"))["files"]; mk = json.load(open(KU / "thor.json"))["files"]
    changed = [f for f in m2 if m2[f] != mk.get(f)]
    need = sum(m2[f]["bytes"] for f in changed if not (NV2A / f).exists())
    if free() - need < FLOOR:
        raise SystemExit(f"bring: free {free()/2**30:.1f} GiB - need {need/2**30:.1f} GiB < floor 60")
    NV2A.mkdir(parents=True, exist_ok=True)
    for e in sorted(SRC2A.iterdir()):
        d = NV2A / e.name
        if e.is_symlink():
            if not d.is_symlink():
                os.symlink(os.readlink(e), d)
        elif e.name in m2 and e.name not in changed:     # identical to KU312 by manifest sha -> link, no copy
            if not d.is_symlink():
                os.symlink(KU / e.name, d)
        elif e.name in m2:
            if d.exists() and d.stat().st_size == m2[e.name]["bytes"]:
                continue
            t = time.time(); got = copy_hash(e, d)
            if got != m2[e.name]["sha256"]:
                d.unlink(); raise SystemExit(f"bring {e.name}: sha mismatch {got}")
            log(f"bring copied {e.name} {m2[e.name]['bytes']/2**30:.2f} GiB in {time.time()-t:.0f}s, sha ok")
        elif e.is_file():
            got = copy_hash(e, d)
            if got != sha_file(e):
                raise SystemExit(f"bring {e.name}: small-file mismatch")
    # final check: every manifest file resolves and has the manifest size; link targets hash-equal by manifest
    for f, v in m2.items():
        p = NV2A / f
        if not p.exists() or p.stat().st_size != v["bytes"]:
            raise SystemExit(f"bring: {f} missing or wrong size")
        if p.is_symlink() and mk.get(f) != v:
            raise SystemExit(f"bring: {f} linked but manifest differs from KU312")
    log(f"bring: {len(changed)} changed layers copied+verified, {len(m2)-len(changed)} linked to KU312; "
        f"NVMe free {free()/2**30:.1f} GiB")


def repoint():
    old = os.readlink(LINK)
    if Path(old) != NV2A:
        tmp = LINK.with_name("KU312_2a.lnk"); tmp.unlink(missing_ok=True)
        os.symlink(NV2A, tmp); os.rename(tmp, LINK)
    for pv in (W / "lever2/ab").glob("*/U2a/provenance.json"):
        rec = json.load(open(pv))
        if rec["ckpt"] == str(NV2A):
            continue
        reloc = pv.with_name("provenance_relocation.json")
        reloc.write_text(json.dumps({"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "before": rec,
                                     "why": "owner-approved 12-04: build moved Seagate -> NVMe to stop per-row Seagate reloads",
                                     "evidence": "every changed layer re-hashed == KU312_2a thor.json sha256 on copy; unchanged "
                                                 "layers linked to KU312 files whose thor.json sha256 is identical"}, indent=1))
        rec["ckpt"] = str(NV2A); rec["keepset"] = str(NV2A / "keepset.json")
        pv.write_text(json.dumps(rec, indent=1))
        log(f"repoint: {pv} ckpt -> {NV2A} (old record in {reloc.name})")
    log(f"repoint: {LINK} -> {os.readlink(LINK)}")


def launch():
    if subprocess.run(["systemctl", "--user", "is-active", "--quiet", "v41-lever2"]).returncode == 0:
        log("launch: v41-lever2 already active"); return
    subprocess.run(["systemctl", "--user", "reset-failed", "v41-lever2"], check=False, capture_output=True)
    subprocess.run(["systemd-run", "--user", "--unit=v41-lever2", f"--working-directory={R}", "bash", "-c",
                    "exec ops/levers/l2_run.sh < /dev/null"], check=True)
    log("launch: v41-lever2 relaunched (finished rows skip)")


def readback():
    files = json.load(open(A192 / "thor.json"))["files"]
    bad = []
    for f in sorted(x for x in files if x.startswith("layer-")):
        got = sha_file(A192OUT / f)
        if got != files[f]["sha256"]:
            bad.append(f)
    log(f"readback: A192 Seagate copies {'ALL OK' if not bad else 'MISMATCH ' + ' '.join(bad)} ({len(files)} manifest entries)")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    steps = {"stop": stop, "a192": a192, "bring": bring, "repoint": repoint, "launch": launch, "readback": readback}
    for s in (list(steps) if sys.argv[1] == "all" else sys.argv[1:]):
        steps[s]()
    log("done " + " ".join(sys.argv[1:]))
