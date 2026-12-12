#!/usr/bin/env python3
"""Move finished GPTQ-IQ1M full-run layer files to the Seagate (sha256-verified against layer.json, symlinked back), or
back again. Run only under the gpuq lane lock (gptq_iq1m_full.sh does), so no Seagate write overlaps a GPU job.
  stash            every finished real layer file -> Seagate
  unstash FREE     copy layers back while NVMe keeps >= FREE GiB"""
import hashlib, json, os, sys
from pathlib import Path
W = Path.home() / "models/v41-work/gptq_iq1m/full"
B = W / "KU312g1m"
SG = Path("/media/patrickd/Seagate Portable Drive/v41_cold/gptq_iq1m_full")
if not SG.parent.is_dir():
    sys.exit("Seagate v41_cold missing")
SG.mkdir(exist_ok=True)


def copy(s, d, want):
    h = hashlib.sha256()
    t = d.with_name(d.name + ".partial")
    with open(s, "rb") as f, open(t, "wb") as g:
        for b in iter(lambda: f.read(1 << 22), b""):
            g.write(b)
        g.flush(); os.fsync(g.fileno())
    with open(t, "rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)   # re-read the disk, not the page cache
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    if h.hexdigest() != want:
        t.unlink(); sys.exit(f"sha mismatch {s} -> {d}")
    os.replace(t, d)


for lj in sorted(W.glob("L*/layer.json")):
    j = json.load(open(lj))
    f = B / f"layer-{j['layer']:02d}.safetensors"
    far = SG / f.name
    if sys.argv[1] == "stash" and not f.is_symlink():
        copy(f, far, j["sha256"])
        l = f.with_name(f.name + ".lnk"); l.symlink_to(far); os.replace(l, f)
        print("stashed", f.name, flush=True)
    elif sys.argv[1] == "unstash" and f.is_symlink() and Path(os.readlink(f)) == far:
        st = os.statvfs(W)
        if st.f_bavail * st.f_frsize / 2**30 - far.stat().st_size / 2**30 < float(sys.argv[2]):
            print("stop: NVMe", f.name, flush=True); break
        copy(far, f, j["sha256"])   # writes <f>.partial, then os.replace swaps the link for the file
        print("restored", f.name, flush=True)
