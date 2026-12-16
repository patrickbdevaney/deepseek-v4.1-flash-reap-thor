"""sha256 a downloaded file against the pinned HF tree listing (page cache dropped as it goes)."""
import hashlib, json, os, sys
tree, path = sys.argv[1], sys.argv[2]
name = os.path.basename(path)
want = {x["path"]: x for x in json.load(open(tree)) if x.get("type") == "file"}[name]
oid = want["lfs"]["oid"] if "lfs" in want else None
h = hashlib.sha256()
with open(path, "rb") as f:
    while b := f.read(1 << 26):
        h.update(b); os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
ok = oid is not None and h.hexdigest() == oid and os.path.getsize(path) == want["lfs"]["size"]
print(f"{name} {'ok' if ok else 'SHA MISMATCH'} {h.hexdigest()}", flush=True)
sys.exit(0 if ok else 1)
