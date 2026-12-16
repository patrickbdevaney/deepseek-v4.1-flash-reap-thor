#!/usr/bin/env python3
"""1214 SHIP release helper (q_up_thor.sh / q_up_gguf.sh / q_gguf.sh). CPU only; prints no token, no e-mail.

  stage-thor --build B --stage S --gates G      hardlink the Thor build into S (files only, build_1214.json and any
                                                README left out), S/overlay_nvfp4{,_gptq}/L*.safetensors hardlinked,
                                                thor.json + keepset.json copied with local paths scrubbed (metadata
                                                strings only; the loader reads neither path), sanitized gate JSONs
                                                -> S/gates/. Idempotent (re-links if the source changed).
  sanitize IN OUT                               JSON copy with /home/<user>/ -> ~/ and /media/... -> <removable>/
  map --out M.json [DST=LOCAL ...] [--dir PREFIX=DIR ...]
                                                the exact upload set as {path_in_repo: local_path}
  upload --repo R --map M.json --msg TEXT [--only-missing]
                                                upload every mapped file that the remote lacks or holds with a
                                                different sha (LFS sha256 or git blob sha1), with retries
  verify --repo R --map M.json --out REPORT.json [--allow-extra P ...]
                                                remote file list == map (+ .gitattributes): sizes equal, LFS sha256
                                                == local sha256, small files' git blob sha1 == local; sha cache by
                                                (size, mtime_ns) in <map>.shacache.json. exit 0 = PASS
  readme --repo R --out FILE                    download the remote README.md (for the second audit)
  public --repo R                               update_repo_settings(private=False), then confirm
  private-check --repo R                        exit 0 iff the repo exists and is private
  gguf-kv FILE KEY                              print one GGUF KV as JSON (header only)
  stub-src --src SRC --out DIR NAME=PATH ...    a converter input dir: symlinks to SRC's small files and dirs (no shards,
                                                no index) + the given shards (NAME=PATH, e.g. vision sidecars named as
                                                the base shard they replace), and a model.safetensors.index.json built
                                                from those files' own headers (so the converter sees only them)
  gguf-compare OURS REF [--out J]               tensor infos (name, type, shape) of OURS == REF, and the KV key sets
                                                (values not compared: a different checkpoint). exit 0 = same structure
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path

os.environ.pop("HF_XET_HIGH_PERFORMANCE", None)          # project upload rule (as upload_u312.py)
os.environ.setdefault("HF_XET_FIXED_UPLOAD_CONCURRENCY", "8")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

HOME_RX = re.compile(r"/home/[A-Za-z0-9_.-]+/")


def log(m: str) -> None:
    print(f"[hfrel] {time.strftime('%Y-%m-%dT%H:%M:%S')} {m}", flush=True)


# ------------------------------------------------------------------------------------------------ scrub / stage
def scrub_str(s: str) -> str:
    s = HOME_RX.sub("~/", s)
    if "/media/" in s:
        s = re.sub(r"/media/.*", "<removable media path>", s)   # drive names hold spaces: to the end
    return s


def scrub(o):
    if isinstance(o, str):
        return scrub_str(o)
    if isinstance(o, list):
        return [scrub(x) for x in o]
    if isinstance(o, dict):
        return {scrub_str(k) if isinstance(k, str) else k: scrub(v) for k, v in o.items()}
    return o


def write_json(p: Path, obj, indent=1) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=indent))
    os.replace(tmp, p)


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        if os.path.samefile(src, dst):
            return
        dst.unlink()
    os.link(src, dst)


SKIP_BUILD = {"build_1214.json"}
SCRUB_COPY = {"thor.json", "keepset.json", "reap_keepset.json"}
GATE_FILES = ("g_enc.json", "g_kl.json", "g_smoke.json", "smoke_engine.json")


def cmd_stage_thor(a) -> int:
    B, S, G = Path(a.build), Path(a.stage), Path(a.gates)
    S.mkdir(parents=True, exist_ok=True)
    if os.stat(B).st_dev != os.stat(S).st_dev:
        raise SystemExit(f"{S} is not on the build's filesystem (hardlinks needed)")
    want = set()
    for p in sorted(B.iterdir()):
        if not p.is_file() or p.name in SKIP_BUILD or p.name.lower().startswith("readme"):
            continue
        want.add(p.name)
        if p.name in SCRUB_COPY:
            write_json(S / p.name, scrub(json.load(open(p))), indent=None if p.name == "thor.json" else 1)
        else:
            link(p, S / p.name)
    for ov in ("overlay_nvfp4", "overlay_nvfp4_gptq"):
        src = sorted((B / ov).glob("L*.safetensors"))
        if len(src) != 40:
            raise SystemExit(f"{B / ov}: {len(src)} layer files, expected 40")
        (S / ov).mkdir(exist_ok=True)
        for p in src:
            link(p, S / ov / p.name)
        for old in (S / ov).glob("L*.safetensors"):
            if not (B / ov / old.name).exists():
                old.unlink()
    for old in S.iterdir():                    # a file the build no longer has must not be uploaded
        if old.is_file() and old.name not in want:
            old.unlink()
    (S / "gates").mkdir(exist_ok=True)
    for g in GATE_FILES:
        if (G / g).exists():
            write_json(S / "gates" / g, scrub(json.load(open(G / g))))
    tj = json.load(open(S / "thor.json"))
    log(f"staged {S}: {len(want)} build files, 2 x 40 overlay files, gates {sorted(os.listdir(S / 'gates'))}; "
        f"thor.json complete={tj.get('complete')} keepset {tj.get('keepset_sha256', '')[:16]}")
    return 0


def cmd_sanitize(a) -> int:
    write_json(Path(a.out), scrub(json.load(open(a.inp))))
    return 0


# ------------------------------------------------------------------------------------------------ map / hashing
def cmd_map(a) -> int:
    m = {}
    for x in a.pairs:
        dst, src = x.split("=", 1)
        if not Path(src).is_file():
            raise SystemExit(f"map: {src} is not a file")
        m[dst] = str(Path(src).absolute())
    for x in a.dir or []:
        pre, d = x.split("=", 1)
        pre = pre.strip("/")
        for p in sorted(Path(d).rglob("*")):
            if p.is_file():
                rel = p.relative_to(d).as_posix()
                m[f"{pre}/{rel}" if pre else rel] = str(p.absolute())
    write_json(Path(a.out), m)
    log(f"map {a.out}: {len(m)} files, {sum(Path(v).stat().st_size for v in m.values()) / 2**30:.2f} GiB")
    return 0


class ShaCache:
    def __init__(self, path: Path):
        self.path = path
        self.d = json.load(open(path)) if path.exists() else {}

    def sha256(self, p: str) -> str:
        st = os.stat(p)
        k = f"{os.path.realpath(p)}|{st.st_size}|{st.st_mtime_ns}"
        if k not in self.d:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while b := f.read(1 << 24):
                    h.update(b)
                    try:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
            self.d[k] = h.hexdigest()
            write_json(self.path, self.d)
        return self.d[k]


def git_blob_sha1(p: str) -> str:
    data = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def api():
    from huggingface_hub import HfApi
    return HfApi()


def retry(fn, what, tries=6, wait=60.0):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            code = getattr(getattr(e, "response", None), "status_code", None)
            transient = code is None or code >= 500 or code in (408, 429)
            if not transient or k == tries - 1:
                raise
            log(f"{what}: transient {type(e).__name__} {code}; retry {k + 1} in {wait * (k + 1):.0f}s")
            time.sleep(wait * (k + 1))


def remote_index(h, repo) -> dict:
    out = {}
    for e in retry(lambda: list(h.list_repo_tree(repo, recursive=True)), "list_repo_tree"):
        if hasattr(e, "size"):
            lfs = getattr(e, "lfs", None)
            sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            out[e.path] = {"size": e.size, "sha256": sha, "blob_id": getattr(e, "blob_id", None)}
    return out


def matches(r: dict | None, local: str, cache: ShaCache) -> tuple[bool, str]:
    if r is None:
        return False, "missing"
    size = os.path.getsize(local)
    if r["size"] != size:
        return False, f"size {r['size']} != {size}"
    if r.get("sha256"):
        got = cache.sha256(local)
        return (r["sha256"] == got), ("lfs sha256 ok" if r["sha256"] == got else f"lfs sha256 {r['sha256'][:12]} != {got[:12]}")
    if r.get("blob_id"):
        got = git_blob_sha1(local)
        return (r["blob_id"] == got), ("blob sha1 ok" if r["blob_id"] == got else f"blob {r['blob_id'][:12]} != {got[:12]}")
    return False, "no remote hash"


def repo_id(h, name: str) -> str:
    return name if "/" in name else f"{h.whoami()['name']}/{name}"


def cmd_upload(a) -> int:
    h = api()
    repo = repo_id(h, a.repo)
    m = json.load(open(a.map))
    cache = ShaCache(Path(a.map + ".shacache.json"))
    rem = remote_index(h, repo)
    n = 0
    for dst, src in m.items():
        ok, why = matches(rem.get(dst), src, cache)
        if ok:
            continue
        t0 = time.time()
        retry(lambda: h.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=repo,
                                    commit_message=f"{a.msg}: {dst}"), dst)
        n += 1
        log(f"uploaded {dst} ({os.path.getsize(src) / 2**30:.2f} GiB, was: {why}) in {time.time() - t0:.0f} s")
    log(f"upload {repo}: {n} files sent, {len(m) - n} already there")
    return 0


def cmd_verify(a) -> int:
    h = api()
    repo = repo_id(h, a.repo)
    m = json.load(open(a.map))
    cache = ShaCache(Path(a.map + ".shacache.json"))
    rem = remote_index(h, repo)
    rows, bad = [], []
    for dst, src in sorted(m.items()):
        ok, why = matches(rem.get(dst), src, cache)
        rows.append({"path": dst, "bytes": os.path.getsize(src), "ok": ok, "check": why})
        if not ok:
            bad.append(f"{dst}: {why}")
    allow = {".gitattributes", *(a.allow_extra or [])}
    extra = sorted(p for p in rem if p not in m and p not in allow)
    bad += [f"{p}: on the Hub but not in the upload set" for p in extra]
    info = retry(lambda: h.model_info(repo), "model_info")
    rep = {"verdict": "PASS" if not bad else "FAIL", "repo": repo, "private": info.private, "sha": info.sha,
           "n_files": len(m), "bytes": sum(r["bytes"] for r in rows), "n_bad": len(bad), "bad": bad[:50],
           "files": rows, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_json(Path(a.out), rep)
    log(f"verify {repo}: {rep['verdict']} ({len(m)} files, {rep['bytes'] / 2**30:.2f} GiB, {len(bad)} bad"
        + (f": {bad[:3]}" if bad else "") + f"), private={info.private}")
    return 0 if not bad else 1


def cmd_readme(a) -> int:
    from huggingface_hub import hf_hub_download
    h = api()
    repo = repo_id(h, a.repo)
    d = Path(a.out).parent / ".readme_dl"
    p = hf_hub_download(repo, "README.md", local_dir=str(d), force_download=True)
    shutil.copyfile(p, a.out)
    shutil.rmtree(d, ignore_errors=True)
    log(f"remote README of {repo} -> {a.out}")
    return 0


def cmd_public(a) -> int:
    h = api()
    repo = repo_id(h, a.repo)
    if retry(lambda: h.model_info(repo), "model_info").private is False:
        log(f"{repo} is already public")
        return 0
    retry(lambda: h.update_repo_settings(repo, private=False), "update_repo_settings")
    for _ in range(10):
        if retry(lambda: h.model_info(repo), "model_info").private is False:
            log(f"{repo} is now PUBLIC")
            return 0
        time.sleep(5)
    log(f"{repo}: still private after update_repo_settings")
    return 1


def cmd_private_check(a) -> int:
    h = api()
    try:
        info = h.model_info(repo_id(h, a.repo))
    except Exception as e:  # noqa: BLE001
        log(f"{a.repo}: {type(e).__name__}")
        return 2
    return 0 if info.private else 1


# ------------------------------------------------------------------------------------------------ gguf header
def gguf_kv(path: str, key: str):
    SZ = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF")
        struct.unpack("<I", f.read(4))
        _, nkv = struct.unpack("<QQ", f.read(16))

        def rstr():
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                at, = struct.unpack("<I", f.read(4)); n, = struct.unpack("<Q", f.read(8))
                return [rval(at) for _ in range(n)]
            fmt = SZ[t]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        for _ in range(nkv):
            k = rstr(); t, = struct.unpack("<I", f.read(4))
            v = rval(t)
            if k == key:
                return v
    raise KeyError(key)


def cmd_gguf_kv(a) -> int:
    try:
        print(json.dumps(gguf_kv(a.file, a.key)))
    except KeyError:
        print("null")
        return 1
    return 0


def cmd_stub_src(a) -> int:
    src, out = Path(a.src), Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.name.endswith(".safetensors") or p.name == "model.safetensors.index.json" or p.name.startswith("."):
            continue
        (out / p.name).symlink_to(p.resolve())
    wm, total = {}, 0
    for x in a.shards:
        name, path = x.split("=", 1)
        path = Path(path).resolve()
        if not path.is_file():
            raise SystemExit(f"stub-src: {path} missing")
        (out / name).symlink_to(path)
        with open(path, "rb") as f:
            hn, = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hn))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if k in wm:
                raise SystemExit(f"stub-src: tensor {k} in {wm[k]} and {name}")
            wm[k] = name
            total += v["data_offsets"][1] - v["data_offsets"][0]
    write_json(out / "model.safetensors.index.json", {"metadata": {"total_size": total}, "weight_map": wm})
    log(f"stub {out}: {len(a.shards)} shards, {len(wm)} tensors, {total / 2**30:.2f} GiB")
    return 0


def cmd_gguf_compare(a) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "llamacpp" / "fork-pub" / "gguf-py"))
    from gguf import GGUFReader  # type: ignore
    x, y = GGUFReader(a.ours), GGUFReader(a.ref)
    tx = {t.name: (t.tensor_type.name, [int(d) for d in t.shape]) for t in x.tensors}
    ty = {t.name: (t.tensor_type.name, [int(d) for d in t.shape]) for t in y.tensors}
    diff = sorted(k for k in set(tx) | set(ty) if tx.get(k) != ty.get(k))
    kx, ky = set(x.fields), set(y.fields)
    rep = {"same_tensors": not diff, "n_ours": len(tx), "n_ref": len(ty), "tensor_diffs": diff[:20],
           "keys_only_ours": sorted(kx - ky), "keys_only_ref": sorted(ky - kx)}
    rep["verdict"] = "SAME" if not diff and kx == ky else "DIFFERENT"
    if a.out:
        write_json(Path(a.out), rep)
    print(json.dumps({k: rep[k] for k in ("verdict", "n_ours", "n_ref", "tensor_diffs", "keys_only_ours", "keys_only_ref")}))
    return 0 if rep["verdict"] == "SAME" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("stage-thor"); p.add_argument("--build", required=True); p.add_argument("--stage", required=True)
    p.add_argument("--gates", required=True)
    p = sp.add_parser("sanitize"); p.add_argument("inp"); p.add_argument("out")
    p = sp.add_parser("map"); p.add_argument("--out", required=True); p.add_argument("pairs", nargs="*")
    p.add_argument("--dir", action="append")
    p = sp.add_parser("upload"); p.add_argument("--repo", required=True); p.add_argument("--map", required=True)
    p.add_argument("--msg", required=True)
    p = sp.add_parser("verify"); p.add_argument("--repo", required=True); p.add_argument("--map", required=True)
    p.add_argument("--out", required=True); p.add_argument("--allow-extra", nargs="*")
    p = sp.add_parser("readme"); p.add_argument("--repo", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("public"); p.add_argument("--repo", required=True)
    p = sp.add_parser("private-check"); p.add_argument("--repo", required=True)
    p = sp.add_parser("gguf-kv"); p.add_argument("file"); p.add_argument("key")
    p = sp.add_parser("stub-src"); p.add_argument("--src", required=True); p.add_argument("--out", required=True)
    p.add_argument("shards", nargs="+")
    p = sp.add_parser("gguf-compare"); p.add_argument("ours"); p.add_argument("ref"); p.add_argument("--out")
    a = ap.parse_args()
    return {"stage-thor": cmd_stage_thor, "sanitize": cmd_sanitize, "map": cmd_map, "upload": cmd_upload,
            "verify": cmd_verify, "readme": cmd_readme, "public": cmd_public, "private-check": cmd_private_check,
            "gguf-kv": cmd_gguf_kv, "gguf-compare": cmd_gguf_compare, "stub-src": cmd_stub_src}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
