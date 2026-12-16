#!/usr/bin/env python3
"""Prefetch ring (1214 SHIP, generic): keep the source shards of the next AHEAD not-done layers on disk, sha256-verified
against the pinned HF tree listing, and delete the shard of every layer that is done. CPU + network only.

  ring.py --layers 0-39 --ahead 3 --done-dir DIR [--done-cmd 'CMD {L}'] [--no-delete]
          [--repo R --rev REV --tree TREE.json --dst DIR --ok-dir DIR] [--file 'model-{S:05d}-of-00048.safetensors']
          [--shard-offset 3] [--min-free-gib 60] [--poll 30] [--once]

A layer is done when DIR/L<L> exists (the build driver's marker) or, with --done-cmd, when that command exits 0.
Layer L's file is --file with S = L + --shard-offset. A file counts as present only with its ok marker
(--ok-dir/<file>, the convention of ops/r1214/fetch.sh); a download is verified (ops/r1214/shaverify.py) before the
marker is written, and a failed verify deletes the file and retries (3 tries, then the ring exits non-zero).
Downloads wait while free space minus the file size would fall below --min-free-gib. The ring never deletes a file
that is not the shard of a done layer in --layers, and with --no-delete it deletes nothing.
Exits 0 when every layer is done (or after one pass with --once).

Run it detached:
  systemd-run --user --unit=v41-1214-ring -p MemoryMax=6G -p Nice=19 -E CUDA_VISIBLE_DEVICES= \\
      .venv/bin/python -I ops/r1214/ring.py --layers 0-39 --done-dir $W/1214/thor/KU312.sweep/done
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HOME = Path.home()
GIB = 1 << 30


def log(m: str) -> None:
    print(f"[ring] {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {m}", flush=True)


def parse_layers(spec: str) -> list[int]:
    out = []
    for part in spec.replace(",", " ").split():
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


class Ring:
    def __init__(self, a):
        self.a = a
        self.dst, self.ok = Path(a.dst), Path(a.ok_dir)
        self.dst.mkdir(parents=True, exist_ok=True)
        self.ok.mkdir(parents=True, exist_ok=True)
        tree = json.load(open(a.tree))
        self.size = {x["path"]: (x.get("lfs") or {}).get("size", x.get("size")) for x in tree if x.get("type") == "file"}
        self.layers = parse_layers(a.layers)
        for L in self.layers:
            if self.file(L) not in self.size:
                raise SystemExit(f"{self.file(L)} (layer {L}) is not in {a.tree}")

    def file(self, L: int) -> str:
        return self.a.file.format(S=L + self.a.shard_offset, L=L)

    def done(self, L: int) -> bool:
        if self.a.done_dir and (Path(self.a.done_dir) / f"L{L}").exists():
            return True
        if self.a.done_cmd:
            return subprocess.run(self.a.done_cmd.format(L=L), shell=True).returncode == 0
        return False

    def present(self, f: str) -> bool:
        p = self.dst / f
        return (self.ok / f).exists() and p.exists() and p.stat().st_size == self.size[f]

    def free(self) -> int:
        return shutil.disk_usage(self.dst).free

    def fetch(self, f: str) -> None:
        need = self.size[f]
        while self.free() - need < self.a.min_free_gib * GIB:
            log(f"{f}: waiting for disk ({self.free() / GIB:.0f} GiB free, need {need / GIB:.1f} + floor {self.a.min_free_gib})")
            time.sleep(max(self.a.poll, 60))
        for t in (1, 2, 3):
            t0 = time.time()
            (self.ok / f).unlink(missing_ok=True)
            r = subprocess.run([str(REPO / ".venv" / "bin" / "hf"), "download", self.a.repo, f, "--revision", self.a.rev,
                                "--local-dir", str(self.dst)], env=dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1"),
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            dt = time.time() - t0
            v = subprocess.run([sys.executable, "-I", str(HERE / "shaverify.py"), self.a.tree, str(self.dst / f)],
                               capture_output=True, text=True) if r.returncode == 0 else None
            if v is not None and v.returncode == 0:
                (self.ok / f).touch()
                log(f"{f}: downloaded + verified in {time.time() - t0:.0f} s (download {dt:.0f} s, "
                    f"{self.size[f] / max(dt, 1e-9) / 1e6:.1f} MB/s); free {self.free() / GIB:.0f} GiB")
                return
            log(f"{f}: try {t} failed (rc {r.returncode}{'' if v is None else ', ' + v.stdout.strip()}) {r.stderr.strip()[-300:]}")
            (self.dst / f).unlink(missing_ok=True)
            time.sleep(60)
        raise SystemExit(f"{f}: 3 failed tries")

    def drop(self, f: str) -> None:
        if self.a.no_delete:
            return
        p = self.dst / f
        if p.exists() or p.is_symlink():
            p.unlink()
            (self.ok / f).unlink(missing_ok=True)
            log(f"{f}: layer done, deleted; free {self.free() / GIB:.0f} GiB")

    def run(self) -> int:
        while True:
            pend = []
            for L in self.layers:
                f = self.file(L)
                if self.done(L):
                    self.drop(f)
                else:
                    pend.append(L)
            if not pend:
                log(f"all {len(self.layers)} layers done")
                return 0
            want = pend[: self.a.ahead]
            miss = [L for L in want if not self.present(self.file(L))]
            if miss:
                self.fetch(self.file(miss[0]))           # one at a time, nearest first; re-check done after each
                continue
            if self.a.once:
                log(f"ring full: {[self.file(L) for L in want]}")
                return 0
            time.sleep(self.a.poll)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", required=True, help="e.g. 0-39 or '0 1 5-7'")
    ap.add_argument("--ahead", type=int, default=3)
    ap.add_argument("--done-dir")
    ap.add_argument("--done-cmd", help="shell command template with {L}; exit 0 = layer done")
    ap.add_argument("--no-delete", action="store_true")
    ap.add_argument("--repo", default=os.environ.get("V41_BASE_REPO", "deepseek-ai/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--rev", default=os.environ.get("V41_REV", "1589ebaad349c28fa53ee02584ff0b48c1728522"))
    ap.add_argument("--tree", default=str(HOME / "models" / os.environ.get("V41_TREE", "v41_1214_tree.json")))
    ap.add_argument("--dst", default=os.environ.get("V41_SRC", str(HOME / "models" / "DeepSeek-V4.1-Flash-1214")))
    ap.add_argument("--ok-dir", default=str(HOME / "models" / "v41_1214_ok"))
    ap.add_argument("--file", default="model-{S:05d}-of-00048.safetensors")
    ap.add_argument("--shard-offset", type=int, default=3)
    ap.add_argument("--min-free-gib", type=float, default=60.0)
    ap.add_argument("--poll", type=float, default=30.0)
    ap.add_argument("--once", action="store_true", help="one pass: fill the ring / drop done shards, then exit")
    a = ap.parse_args()
    if not a.done_dir and not a.done_cmd:
        ap.error("need --done-dir or --done-cmd")
    if "1017" in str(Path(a.dst).resolve()) or str(Path(a.dst).resolve()).startswith("/media/"):
        raise SystemExit(f"--dst {a.dst}: refusing (1017 master / removable media are read-only here)")
    sys.exit(Ring(a).run())


if __name__ == "__main__":
    main()
