#!/usr/bin/env python3
"""Re-hash every GPTQ-IQ1M layer file against full/L*/layer.json, from the disk. CPU only, read-only.
Run after the unstash, before the G1M screen verdict is used; best with the GPU idle and the Seagate quiet.
drop_caches first: ntfs-3g keeps a second copy in the block-device cache that posix_fadvise doesn't reach.
  gptq_iq1m_verify.py          links (layers still on the Seagate) only
  gptq_iq1m_verify.py all      every layer
Exit 0 = every checked file matches; 1 = a mismatch, a missing file, or not all 40 layers present."""
import hashlib, json, os, subprocess, sys
from pathlib import Path
W = Path.home() / "models/v41-work/gptq_iq1m/full"
subprocess.run(["sudo", "-n", "tee", "/proc/sys/vm/drop_caches"], input=b"3", stdout=subprocess.DEVNULL, check=True)
js = sorted(W.glob("L*/layer.json"))
bad, n = len(js) != 40, 0
if bad:
    print(f"only {len(js)}/40 layers have layer.json")
for lj in js:
    j = json.load(open(lj))
    f = W / "KU312g1m" / f"layer-{j['layer']:02d}.safetensors"
    if sys.argv[1:] != ["all"] and not f.is_symlink():
        continue
    n += 1
    h = hashlib.sha256()
    try:
        with open(f, "rb") as g:
            for b in iter(lambda: g.read(1 << 22), b""):
                h.update(b)
            os.posix_fadvise(g.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        ok = h.hexdigest() == j["sha256"]
    except OSError as e:
        ok = False; print(e)
    bad |= not ok
    print(f.name, "link" if f.is_symlink() else "nvme", "OK" if ok else "MISMATCH", flush=True)
print(f"{n} files checked:", "FAIL" if bad else "PASS")
sys.exit(int(bad))
