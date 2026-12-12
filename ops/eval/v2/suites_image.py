#!/usr/bin/env python3
"""PROTOCOL_V2 image suites: MMMU-Pro (#8), DocVQA val and ChartQA test (#9). Run through staged.py.

    suites_image.py dryrun          # prompts, image formats, gold + wrong answers through the scorers; asserts

Registered (docs/eval/PROTOCOL_V2.md section 1):
  "MMMU-Pro, standard 10-option (`MMMU/MMMU_Pro`) | **100**, stratified by subject | T + image | regex, 10 options | 64k"
  "DocVQA val (`lmms-lab/DocVQA`) + ChartQA test (`HuggingFaceM4/ChartQA`) | **150 + 150**, seeded | C + image | ANLS;
   relaxed accuracy (5%) | 2k"

References: scorers = VLMEvalKit @ 279f879f vqa_eval.py (anls_compute, relaxed_correctness; verbatim), ANLS threshold
0.5; DocVQA/ChartQA prompt = its ImageVQADataset (image, then question + "\\nAnswer the question using a single word or
phrase."); MMMU-Pro = the GPQA/MMLU-Pro query of suites_mc.py, cut at each "<image N>" and the image put there (its
split_MMMU).

Choices where the registered text is silent (fixed before any eval data):
  * MMMU-Pro, 100 over 30 subjects: proportional to subject size, largest remainder, ties broken by seeded order;
    inside a subject random.Random(f"20261206/mmmu_pro/{subject}").sample(sorted ids, k). Items keep their own option
    count (2 to 12). The parser is the one of GPQA/MMLU-Pro.
  * DocVQA / ChartQA: random.Random(f"20261206/{suite}").sample(sorted ids, 150). ChartQA id = row number.
  * Images are sent as data: URLs with the dataset's own bytes. Anything but JPEG/PNG is re-encoded as PNG.
  * No continuation (amendment 2026-12-09b): these suites run with C_op = C_max.
"""
from __future__ import annotations

import ast
import base64
import io
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from ops.eval.v2 import suites_mc as M  # noqa: E402
from ops.eval.v2.suites_text import Suite  # noqa: E402

LETTERS = "ABCDEFGHIJKL"
VQA_SUFFIX = "\nAnswer the question using a single word or phrase."


def data_url(b: bytes) -> str:
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        kind = "png"
    elif b[:3] == b"\xff\xd8\xff":
        kind = "jpeg"
    else:
        from PIL import Image
        buf = io.BytesIO()
        Image.open(io.BytesIO(b)).convert("RGB").save(buf, "PNG")
        b, kind = buf.getvalue(), "png"
    return f"data:image/{kind};base64," + base64.b64encode(b).decode()


def image_part(b):
    return {"type": "image_url", "image_url": {"url": data_url(b)}}


class ImageSuite(Suite):
    manifest = "fetch_large_manifest.json"
    no_continue = True
    _rows = None

    def rows(self, columns, keep):
        """id -> row for the sampled ids only (the images stay on disk until then)."""
        import pyarrow.parquet as pq
        out = {}
        for k, f in enumerate(self.data_files):
            p, n = M.DATA / self.name / "hf" / f, 0
            for b in pq.ParquetFile(p).iter_batches(batch_size=32, columns=columns):
                for r in b.to_pylist():
                    i = self.rid(r, k, n)
                    n += 1
                    if keep is None or i in keep:
                        out[i] = r
        return out

    def rid(self, r, file_no, row_no):
        raise NotImplementedError

    def items(self):
        if self._rows is None:
            self._rows = self.load()
        return self._rows


class MMMUPro(ImageSuite):
    name = "mmmu_pro"
    data_files = [f"standard (10 options)/test-0000{i}-of-00002.parquet" for i in (0, 1)]
    n = 100

    def rid(self, r, file_no, row_no):
        return r["id"]

    def load(self):
        subj: dict[str, list[str]] = {}
        meta = self.rows(["id", "subject"], None)
        for i, r in meta.items():
            subj.setdefault(r["subject"], []).append(i)
        total = len(meta)
        take = {s: self.n * len(v) // total for s, v in subj.items()}
        rank = {s: i for i, s in enumerate(M.seeded_order(list(subj)))}
        spare = sorted(subj, key=lambda s: (-(self.n * len(subj[s]) % total), rank[s]))
        for s in spare[:self.n - sum(take.values())]:
            take[s] += 1
        ids = {i for s, v in subj.items() for i in random.Random(f"{M.SEED}/{self.name}/{s}").sample(sorted(v), take[s])}
        cols = ["id", "question", "options", "answer", "subject"] + [f"image_{j}" for j in range(1, 8)]
        out = []
        for i, r in sorted(self.rows(cols, ids).items()):
            opts = ast.literal_eval(r["options"])
            out.append({"id": i, "question": r["question"], "options": opts, "gold": r["answer"], "subject": r["subject"],
                        "images": {j: r[f"image_{j}"]["bytes"] for j in range(1, 8) if r[f"image_{j}"]}})
        return out

    def messages(self, it):
        letters = LETTERS[:len(it["options"])]
        text = ("Answer the following multiple choice question. The last line of your response should be of the following "
                f"format: 'Answer: $LETTER' (without quotes) where LETTER is one of {letters}. Think step by step before "
                f"answering.\n\n{it['question']}\n\n" + "\n".join(f"{a}) {o}" for a, o in zip(letters, it["options"])))
        parts = []
        for k, seg in enumerate(re.split(r"<image (\d)>", text)):
            if k % 2:
                parts.append(image_part(it["images"][int(seg)]))
            elif seg.strip():
                parts.append({"type": "text", "text": seg.strip()})
        return [{"role": "user", "content": parts}]

    def score(self, it, content):
        got, tier = M.extract(content)
        valid = got is not None and got in LETTERS[:len(it["options"])]
        return {"pass": bool(valid and got == it["gold"]), "extracted": got, "tier": tier, "parsed": got is not None,
                "in_range": valid, "gold": it["gold"], "subject": it["subject"]}


def levenshtein(s1, s2):
    if len(s1) > len(s2):
        s1, s2 = s2, s1
    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        distances_ = [i2 + 1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                distances_.append(distances[i1])
            else:
                distances_.append(1 + min((distances[i1], distances[i1 + 1], distances_[-1])))
        distances = distances_
    return distances[-1]


def anls(gold: str, pred: str) -> float:
    """VLMEvalKit anls_compute (a distance), turned into its thresholded score."""
    dist = levenshtein(" ".join(gold.strip().lower().split()), " ".join(pred.strip().lower().split()))
    length = max(len(gold.upper()), len(pred.upper()))
    v = 1 - (0.0 if length == 0 else dist / length)
    return 0.0 if v < 0.5 else v


def relaxed(target: str, pred: str, tol: float = 0.05) -> bool:
    """VLMEvalKit relaxed_correctness (from pix2struct)."""
    def f(t):
        try:
            return float(t.rstrip("%")) / 100.0 if t.endswith("%") else float(t)
        except ValueError:
            return None
    p, t = f(pred), f(target)
    if p is not None and t is not None:
        return p == 0 if t == 0 else abs(p - t) / abs(t) <= tol
    return pred.lower() == target.lower()


class VQA(ImageSuite):
    mode, c_max, n = "C", 2048, 150

    def messages(self, it):
        return [{"role": "user", "content": [image_part(it["image"]), {"type": "text", "text": it["question"] + VQA_SUFFIX}]}]

    def sample(self, ids):
        return set(random.Random(f"{M.SEED}/{self.name}").sample(sorted(ids), self.n))


class DocVQA(VQA):
    name = "docvqa"
    data_files = [f"DocVQA/validation-0000{i}-of-00006.parquet" for i in range(6)]

    def rid(self, r, file_no, row_no):
        return r["questionId"]

    def load(self):
        keep = self.sample(self.rows(["questionId"], None))
        return [{"id": i, "question": r["question"], "golds": r["answers"], "image": r["image"]["bytes"],
                 "types": r["question_types"]}
                for i, r in sorted(self.rows(["questionId", "question", "answers", "image", "question_types"], keep).items())]

    def score(self, it, content):
        t = M.strip_think(content)
        return {"pass": None, "score": max(anls(g, t) for g in it["golds"]), "extracted": t.strip(), "golds": it["golds"],
                "parsed": bool(t.strip())}


class ChartQA(VQA):
    name = "chartqa"
    data_files = ["data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet"]

    def rid(self, r, file_no, row_no):
        return f"{row_no:04d}"

    def load(self):
        keep = self.sample(self.rows(["human_or_machine"], None))
        return [{"id": i, "question": r["query"], "golds": r["label"], "image": r["image"]["bytes"],
                 "human_or_machine": r["human_or_machine"]}
                for i, r in sorted(self.rows(["query", "label", "image", "human_or_machine"], keep).items())]

    def score(self, it, content):
        t = M.strip_think(content).strip()
        return {"pass": any(relaxed(g, t) for g in it["golds"]), "extracted": t, "golds": it["golds"], "parsed": bool(t),
                "human_or_machine": it["human_or_machine"]}


SUITES = {s.name: s for s in (MMMUPro(), DocVQA(), ChartQA())}


def cmd_dryrun():
    for s in SUITES.values():
        its, kinds, big = s.ordered(), {}, 0
        assert len(its) == len({i["id"] for i in its}) == s.n and s.data_meta()["files"]
        for it in its:
            c = s.messages(it)[0]["content"]
            imgs = [p["image_url"]["url"] for p in c if p["type"] == "image_url"]
            txt = " ".join(p["text"] for p in c if p["type"] == "text")
            assert imgs and "<image" not in txt, it["id"]
            for u in imgs:
                kinds[u[:15]] = kinds.get(u[:15], 0) + 1
                big = max(big, len(u))
            if s.name == "mmmu_pro":
                g = it["gold"]
                w = next(a for a in "ABC" if a != g)
                assert g in LETTERS[:len(it["options"])], it["id"]
                assert s.score(it, f"<think>Answer: {w}</think>x\n\n**Answer: {g}**")["pass"], it["id"]
                assert not s.score(it, f"Answer: {w}")["pass"] and not s.score(it, "")["pass"], it["id"]
            else:
                key = "score" if s.name == "docvqa" else "pass"
                assert all(s.score(it, f"\n\n{g}" if s.name == "chartqa" else g)[key] == 1 for g in it["golds"] if g.strip()), it["id"]
                assert not s.score(it, "zzzzqqqq zzzzqqqq zzzzqqqq")[key] and not s.score(it, "")[key], it["id"]
        extra = len({i["subject"] for i in its}) if s.name == "mmmu_pro" else ""
        print(s.name, "PASS", len(its), kinds, f"largest image {big / 1e6:.1f} MB base64", extra)
    assert relaxed("100", "104.9") and not relaxed("100", "105.1") and relaxed("0.5", "50%") and relaxed("Yes", "yes")
    assert anls("hello", "hello") == 1 and anls("hello", "hallo") == 0.8 and anls("hello", "hxxxx") == 0


if __name__ == "__main__":
    cmd_dryrun()
