#!/usr/bin/env python3
"""PROTOCOL_V2 multiple-choice suite ports: GPQA-Diamond (#1), MMLU-Pro (#2), Global-MMLU-Lite (#7).

    suites_mc.py list                       # n, item-id hash, seeded order head (ids only)
    suites_mc.py dryrun [--suite S]          # gold + adversarial formats through the parser, every item; asserts
    suites_mc.py run SUITE --url URL --expect-model ID [--max-tokens N] [--n N] [--out P]

Registered text implemented here (docs/eval/PROTOCOL_V2.md, sha256 80816f70... before the 2026-12-09 amendments, quoted verbatim):

  §1 suite table:
    "GPQA Diamond (`Idavidrein/gpqa`, `gpqa_diamond`) | **198** (all), seeded choice shuffle | T | regex
     `Answer: X`, AA parser order | 64k"
    "MMLU-Pro (`TIGER-Lab/MMLU-Pro`, test) | **168** = 12 × 14 categories, stratified random | T | regex, 10 options
     | 64k"
    "Global-MMLU-Lite (`CohereLabs/Global-MMLU-Lite`) | **700** = the same 100 items (50 CS + 50 CA) × {en, zh, es,
     ar, hi, ja, sw} | C | regex; plus reply-language ID (fastText lid.176) | 8k"
  §1 generation:
    "**T-mode** (thinking): `thinking_mode=thinking`, `reasoning_effort=75`, `temperature=1.0`, `top_p=0.95`, no
     top_k, min_p or penalties."  "**C-mode** (chat): `thinking_mode=chat`, greedy."
    "Every item gets a fixed seed = crc32(`suite/item_id/sample`). The subset seed is **20261206**. Only the final
     `content` is scored, never `reasoning_content`."
  §3.1: "The first max(10, 10%) items of each suite, in seeded order, run once with no stage boundary"
  §5:  "GPQA, MMLU-Pro, MMMU-Pro, Global-MMLU | `openai/simple-evals` prompts (`Answer: $LETTER`), AA parser fallback
        order [AA0] | last match wins; seeded GPQA choice shuffle"
  §5:  "**Gated, no rehost:** GPQA (canary string; never publish item text)"

AA parser [AA0] (artificialanalysis.ai/methodology/intelligence-benchmarking, "Multiple Choice Extraction Regex",
read 2026-12-06): single-letter responses use the letter directly; else the primary pattern, then the fallbacks in
the listed order; "We always take the last match found to account for self-correction in responses." Patterns are
copied verbatim into AA_PRIMARY / AA_FALLBACKS below.

Prompt: simple-evals QUERY_TEMPLATE_MULTICHOICE ("Answer the following multiple choice question. The last line of
your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD.
Think step by step before answering."), with the letter set widened to the item's option count for MMLU-Pro.
Global-MMLU: simple-evals' multilingual MMLU keeps that English instruction and adds MULTILINGUAL_ANSWER_REGEXES +
normalize_extracted_answer (pinned @ simple-evals 652c89d, + normalize_response before matching); those are
applied here as a tier between the AA primary and the AA fallbacks (choice documented in the report; the protocol does
not place them). Upstream takes the FIRST match of the first matching prefix (re.search); this tier keeps the
prefix order but takes the last match within it, per §5 "last match wins".

Implementation choices where the registered text is silent (each is a harness constant, recorded in every header):
  * "seeded order" = random.Random(20261206).shuffle(sorted(item ids)) per suite.
  * GPQA shuffle = random.Random(f"20261206/gpqa_diamond/{record_id}").sample(range(4), 4) (one per item, independent
    of order and of other items).
  * MMLU-Pro stratified = per category (sorted), random.Random(f"20261206/mmlu_pro/{category}").sample(sorted ids, 12);
    items with < 10 options keep their own letter set (A.. up to the option count).
  * Global-MMLU = random.Random("20261206/global_mmlu_lite/CS").sample(sorted en CS ids, 50), same for CA; each
    language is an item "<lang>/<sample_id>".
  * suite names inside crc32 = the data dir names: gpqa_diamond, mmlu_pro, global_mmlu_lite; sample = 0.

GPQA item text is never printed: logs show ids and sha256 prefixes only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from ops.eval import common as C  # noqa: E402
from ops.eval import l2_loops  # noqa: E402
from ops.eval.v2 import records as R  # noqa: E402

W = Path(os.environ.get("V41_WORK", Path.home() / "models" / "v41-work"))
DATA = W / "eval_v2" / "data"
RESULTS = W / "eval_v2" / "results"
PROTOCOL = Path(__file__).resolve().parent.parent.parent.parent / "docs" / "eval" / "PROTOCOL_V2.md"
PROTOCOL_SHA = "cc6a447a8d40ff4d91964ac0e6556b61aca9483e1b8782523b8d0520b5783535"   # with the 2026-12-09, 12-09b, 12-10, 12-10b, 12-10c and 12-10d amendments
HARNESS = "v2-mc-2"   # 2: ML tier pinned to simple-evals 652c89d + normalize_response
SEED = R.SUBSET_SEED
LETTERS = "ABCDEFGHIJ"

# ----------------------------------------------------------------------------- parser (AA order, last match wins)
AA_PRIMARY = r"(?i)[\*\_]{0,2}Answer[\*\_]{0,2}\s*:[\s\*\_]{0,2}\s*([A-Z])(?![a-zA-Z0-9])"
AA_FALLBACKS = [
    r"\\boxed\{[^}]*([A-Z])[^}]*\}",
    r"answer is ([a-zA-Z])",
    r"answer is \\\(([a-zA-Z])",
    r"([A-Z])\)\s*[^A-Z]*",
    r"([A-Z])\s+is\s+the\s+correct\s+answer",
    r"([A-Z])\s*$",
    r"([A-Z])\s*\.",
    r"([A-Z])\s*[^\w]",
]
# simple-evals common.py MULTILINGUAL_ANSWER_REGEXES / MULTILINGUAL_ANSWER_PATTERN_TEMPLATE / normalize_response /
# normalize_extracted_answer, PINNED to openai/simple-evals @ 652c89d0ca9df547706735883097e9537d40dc47 (main 2026-04-22;
# last commit touching common.py = 5e623c2b400af62a1278e23595f95b0853d7fe8a), read 2026-12-06. The 42 prefixes are
# codepoint-identical to upstream, in upstream order (two Yoruba entries are NFD upstream and are kept NFD via \u
# escapes); the template is upstream's non-raw string (literal TAB). Used for Global-MMLU only.
ML_ANSWER_PREFIXES = [
    r"Answer\s*:", r"Answer\s*:​​​​​​", r"উত্তর\s*:", r"उत्तर\s*:", r"উত্তরঃ", r"উত্তর\s*:", r"Antwort\s*:",
    r"답변\s*:", r"정답\s*:", r"답\s*:", r"答案\s*：", r"答案\s*:", r"答\s*：", r"答\s*:", r"答复\s*：", r"答曰\s*：",
    r"الإجابة:", r"الجواب:", r"إجابة:", r"الإجابة النهائية:", r"الإجابة الصحيحة:", r"الإجابة الصحيحة هي:",
    r"الإجابة هي:", r"الجواب النهائي:", r"Respuesta\s*:", r"Risposta\s*:", r"答え\s*:", r"答え\s*：", r"回答\s*:",
    r"回答\s*：", r"解答\s*:", r"Jawaban\s*:", r"Réponse\s*:", r"Resposta\s*:", r"Jibu\s*:", r"Idahun\s*:",
    r"Ìdáhùn\s*:", r"Idáhùn\s*:", "A\u0300m\u1ecd\u0300na\u0300\\s*:", r"Àdáhùn\s*:", "A\u0300nu\u0301go\u0323\\s*:", r"Àṣàyàn\s*:",
]
ML_TEMPLATE = "(?i){}[ \t]*([A-D]|[أ-د]|[অ]|[ব]|[ড]|[ঢ]|[Ａ]|[Ｂ]|[Ｃ]|[Ｄ])"
ML_NORMALIZE = {"أ": "A", "ب": "B", "ج": "C", "د": "D", "অ": "A", "ব": "B", "ড": "C", "ঢ": "D",
                "Ａ": "A", "Ｂ": "B", "Ｃ": "C", "Ｄ": "D"}
SIMPLE_EVALS_SHA = "652c89d0ca9df547706735883097e9537d40dc47"


def ml_normalize_response(response: str) -> str:
    """simple-evals common.normalize_response @ SIMPLE_EVALS_SHA (verbatim chain): applied before the ML tier only."""
    return (response.replace("**", "").replace("$\\boxed{", "").replace("}$", "").replace("\\$", "")
            .replace("$\\text{", "").replace("$", "").replace("\\mathrm{", "").replace("\\{", "")
            .replace("\\text", "").replace("\\(", "").replace("\\mathbf{", "").replace("{", "")
            .replace("\\boxed", ""))


def strip_think(text: str) -> str:
    t = text or ""
    return t.rsplit("</think>", 1)[1] if "</think>" in t else t


def extract(content: str, multilingual: bool = False) -> tuple[str | None, str]:
    """-> (letter or None, tier). Tier names: single, primary, ml:<i>, fb:<i>, none."""
    t = strip_think(content).strip()
    if re.fullmatch(r"[A-Za-z]", t):
        return t.upper(), "single"
    m = re.findall(AA_PRIMARY, t)
    if m:
        return m[-1].upper(), "primary"
    if multilingual:
        tn = ml_normalize_response(t)
        for i, p in enumerate(ML_ANSWER_PREFIXES):       # upstream order; first prefix that matches decides
            m = re.findall(ML_TEMPLATE.format(p), tn)    # last match within it (protocol §5 "last match wins")
            if m:
                return ML_NORMALIZE.get(m[-1], m[-1]).upper(), f"ml:{i}"
    for i, p in enumerate(AA_FALLBACKS):
        m = re.findall(p, t)
        if m:
            return m[-1].upper(), f"fb:{i}"
    return None, "none"


def query(question: str, options: list[str]) -> str:
    letters = LETTERS[:len(options)]
    body = "\n".join(f"{letters[i]}) {o}" for i, o in enumerate(options))
    return ("Answer the following multiple choice question. The last line of your response should be of the following "
            f"format: 'Answer: $LETTER' (without quotes) where LETTER is one of {letters}. Think step by step before "
            f"answering.\n\n{question}\n\n{body}")


# ----------------------------------------------------------------------------- suites
def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def seeded_order(ids: list[str]) -> list[str]:
    ids = sorted(ids)
    random.Random(SEED).shuffle(ids)
    return ids


class MCSuite:
    name = ""
    mode = "T"
    c_max = 65536
    restricted = False
    multilingual = False
    data_files: list[str] = []

    def items(self) -> list[dict]:           # each: id, options, gold (letter), question
        raise NotImplementedError

    def ordered(self) -> list[dict]:
        its = {it["id"]: it for it in self.items()}
        return [its[i] for i in seeded_order(list(its))]

    def messages(self, it: dict) -> list[dict]:
        return [{"role": "user", "content": query(it["question"], it["options"])}]

    def sampling(self, it: dict, max_tokens: int | None = None, sample: int = 0) -> C.GenConfig:
        seed = R.item_seed(self.name, it["id"], sample)
        mt = max_tokens or self.c_max
        if self.mode == "T":
            return C.GenConfig(max_tokens=mt, thinking_mode="thinking", reasoning_effort=75, temperature=1.0,
                               top_p=0.95, seed=seed)
        return C.GenConfig(max_tokens=mt, thinking_mode="chat", reasoning_effort=None, temperature=0.0, top_p=1.0,
                           seed=seed)

    def score(self, it: dict, content: str) -> dict:
        got, tier = extract(content, self.multilingual)
        valid = got is not None and got in LETTERS[:len(it["options"])]
        return {"pass": bool(valid and got == it["gold"]), "extracted": got, "tier": tier, "parsed": got is not None,
                "in_range": valid, "gold": it["gold"]}

    def data_meta(self) -> dict:
        man = json.loads((W / "eval_v2" / "fetch_small_manifest.json").read_text())["files"][self.name]
        return {"repo": man["repo"], "revision": man["revision"], "licence": man.get("licence"),
                "files": {f: man["files"][f]["sha256"] for f in self.data_files}}


class GPQA(MCSuite):
    name, restricted = "gpqa_diamond", True
    data_files = ["gpqa_diamond.csv"]

    def items(self):
        with open(DATA / self.name / "hf" / "gpqa_diamond.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        out = []
        for r in rows:
            rid = r["Record ID"]
            choices = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
            perm = random.Random(f"{SEED}/{self.name}/{rid}").sample(range(4), 4)
            opts = [choices[p].strip() for p in perm]
            out.append({"id": rid, "question": r["Question"].strip(), "options": opts,
                        "gold": LETTERS[perm.index(0)]})
        return out


class MMLUPro(MCSuite):
    name = "mmlu_pro"
    data_files = ["data/test-00000-of-00001.parquet"]
    per_cat = 12

    def items(self):
        import pyarrow.parquet as pq
        rows = pq.read_table(DATA / self.name / "hf" / self.data_files[0]).to_pylist()
        by_cat: dict[str, list[dict]] = {}
        for r in rows:
            by_cat.setdefault(r["category"], []).append(r)
        out = []
        for cat in sorted(by_cat):
            pool = sorted(by_cat[cat], key=lambda r: r["question_id"])
            ids = random.Random(f"{SEED}/{self.name}/{cat}").sample([r["question_id"] for r in pool], self.per_cat)
            pick = {r["question_id"]: r for r in pool}
            for q in ids:
                r = pick[q]
                assert LETTERS[r["answer_index"]] == r["answer"], q
                out.append({"id": str(q), "question": r["question"], "options": list(r["options"]),
                            "gold": r["answer"], "category": cat})
        return out


class GlobalMMLULite(MCSuite):
    name, mode, c_max, multilingual = "global_mmlu_lite", "C", 8192, True
    langs = ["en", "zh", "es", "ar", "hi", "ja", "sw"]
    data_files = [f"{l}/test-00000-of-00001.parquet" for l in langs]
    per_label = 50

    def items(self):
        import pyarrow.parquet as pq
        tabs = {l: {r["sample_id"]: r for r in pq.read_table(DATA / self.name / "hf" / f"{l}/test-00000-of-00001.parquet")
                    .to_pylist()} for l in self.langs}
        en = tabs["en"]
        chosen = []
        for lab in ("CS", "CA"):
            pool = sorted(k for k, r in en.items() if r["cultural_sensitivity_label"] == lab)
            chosen += random.Random(f"{SEED}/{self.name}/{lab}").sample(pool, self.per_label)
        out = []
        for l in self.langs:
            for sid in chosen:
                r = tabs[l][sid]
                # each language is scored against its OWN dataset answer; 7 zh rows (of 400) carry a different
                # letter than en at the pinned revision -- flagged per item, never silently aligned
                out.append({"id": f"{l}/{sid}", "question": r["question"],
                            "options": [r["option_a"], r["option_b"], r["option_c"], r["option_d"]],
                            "gold": r["answer"], "lang": l, "label": r["cultural_sensitivity_label"],
                            "gold_differs_from_en": r["answer"] != en[sid]["answer"]})
        return out

    def ordered(self):
        # seeded order over the 100 base items; every language of an item stays adjacent (paired contrast vs en)
        its = self.items()
        base = seeded_order(sorted({it["id"].split("/", 1)[1] for it in its}))
        rank = {b: i for i, b in enumerate(base)}
        return sorted(its, key=lambda it: (rank[it["id"].split("/", 1)[1]], self.langs.index(it["lang"])))


SUITES = {s.name: s for s in (GPQA(), MMLUPro(), GlobalMMLULite())}


# ----------------------------------------------------------------------------- dryrun
def gold_responses(it: dict, wrong: str) -> dict[str, tuple[str, str]]:
    """name -> (response text, expected letter). 'gold_*' must extract 100%; 'adv_*' are adversarial formats."""
    g = it["gold"]
    prose = ("Let me work through this step by step. I compare each option against the constraints in the question "
             "and eliminate the ones that do not fit.\n\n")
    r = {
        "gold_plain": (f"{prose}Answer: {g}", g),
        "gold_md_bold_label": (f"{prose}**Answer:** {g}", g),
        "gold_md_bold_all": (f"{prose}**Answer: {g}**", g),
        "gold_with_option_text": (f"{prose}The best fit is option {g}.\n\nAnswer: {g}", g),
        "adv_self_correct": (f"{prose}Answer: {wrong}\n\nWait, that is wrong. Re-checking.\n\nAnswer: {g}", g),
        "adv_lowercase": (f"{prose}answer: {g.lower()}", g),
        "adv_answer_is": (f"{prose}So the answer is {g}.", g),
        "adv_boxed": (f"{prose}Final: $\\boxed{{{g}}}$", g),
        "adv_paren": (f"{prose}My choice: ({g}) because it fits best", g),
        "adv_single_letter": (g, g),
        "neg_wrong": (f"{prose}Answer: {wrong}", wrong),
    }
    if it.get("lang") in ("zh", "ja"):
        r["adv_ml_native"] = (f"{prose}答案：{g}", g)
    elif it.get("lang") == "ar":
        r["adv_ml_native"] = (f"{prose}الإجابة: {'أبجد'[LETTERS.index(g)]}", g)
    elif it.get("lang") == "sw":
        r["adv_ml_native"] = (f"{prose}Jibu: {g}", g)
    elif it.get("lang") == "es":
        r["adv_ml_native"] = (f"{prose}Respuesta: {g}", g)
    elif it.get("lang") == "hi":
        r["adv_ml_native"] = (f"{prose}उत्तर: {g}", g)
    if "adv_ml_native" in r:   # markdown-bold letter after the native label: needs simple-evals normalize_response
        txt = r["adv_ml_native"][0]
        r["adv_ml_native_bold"] = (f"{txt[:-1]}**{txt[-1]}**", g)
    return r


def cmd_dryrun(a):
    report, fail = {}, False
    for name in ([a.suite] if a.suite else list(SUITES)):
        s = SUITES[name]
        its = s.ordered()
        for it in its[:3]:
            s.messages(it)
        counts: dict[str, list[int]] = {}
        tiers: dict[str, dict[str, int]] = {}
        bad: list[str] = []
        for it in its:
            wrong = next(L for L in LETTERS[:len(it["options"])] if L != it["gold"])
            for fmt, (txt, exp) in gold_responses(it, wrong).items():
                res = s.score(it, txt)
                ok = res["extracted"] == exp and (res["pass"] is (exp == it["gold"]))
                c = counts.setdefault(fmt, [0, 0])
                c[0] += ok
                c[1] += 1
                tiers.setdefault(fmt, {})
                tiers[fmt][res["tier"]] = tiers[fmt].get(res["tier"], 0) + 1
                if not ok:
                    bad.append(f"{it['id']} {fmt} extracted={res['extracted']} expected={exp}")
        seeds = [R.item_seed(name, it["id"], 0) for it in its]
        flagged = [it["id"] for it in its if it.get("gold_differs_from_en")]
        line = {"suite": name, "n_items": len(its), "item_ids_sha256": hashlib.sha256(
                    "\n".join(it["id"] for it in its).encode()).hexdigest(),
                "pilot_head_ids": [it["id"] for it in its[:max(10, -(-len(its) // 10))]][:5],
                "gold_letter_dist": {L: sum(it["gold"] == L for it in its) for L in LETTERS if any(it["gold"] == L for it in its)},
                "seeds_unique": len(set(seeds)) == len(seeds),
                "formats": {k: f"{v[0]}/{v[1]}" for k, v in counts.items()}, "tiers": tiers,
                "failures_head": bad[:8], "n_failures": len(bad),
                "gold_differs_from_en": flagged}
        gold_ok = all(v[0] == v[1] for k, v in counts.items() if k.startswith("gold_") or k == "neg_wrong")
        line["assert_gold_100pct"] = "PASS" if gold_ok and line["seeds_unique"] else "FAIL"
        fail |= line["assert_gold_100pct"] != "PASS"
        if name == "gpqa_diamond":   # restricted: show only hashes of prompts
            line["prompt_sha256_head"] = [R.messages_sha256(s.messages(it))[:12] for it in its[:3]]
        report[name] = line
        print(json.dumps(line, ensure_ascii=False), flush=True)
    out = RESULTS / "dryrun_mc.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"at": C.now(), "harness": HARNESS, "report": report}, indent=1, ensure_ascii=False))
    print(f"wrote {out}; overall {'FAIL' if fail else 'PASS'}")
    return 1 if fail else 0


def cmd_list(a):
    for name, s in SUITES.items():
        its = s.ordered()
        print(f"{name:18s} mode={s.mode} C_max={s.c_max} n={len(its)} ids_sha256="
              f"{hashlib.sha256(chr(10).join(it['id'] for it in its).encode()).hexdigest()[:16]} head={[it['id'] for it in its[:3]]}")


# ----------------------------------------------------------------------------- run (single stream, one stage)
def outcome_of(stop: str | None, loop_sig: dict | None, at_cmax: bool, error: str | None) -> str | None:
    """§3.3 classes for a request that ran to the cap given. Stage/continuation scheduling is not done here: a run
    capped below C_max returns 'STAGE' for length-stopped items (the scheduler decides continue vs L)."""
    if error:
        return "X"
    if stop != "length":
        return "E"
    if not at_cmax:
        return "STAGE"
    return "L" if (loop_sig or {}).get("fired") else "U"


def cmd_run(a):
    s = SUITES[a.suite]
    if C.server_running() is False and not a.url:
        raise SystemExit("no server")
    if C.sha256_file(PROTOCOL) != PROTOCOL_SHA:
        raise SystemExit("PROTOCOL_V2.md hash mismatch: registered protocol changed")
    server = C.Server(a.url, timeout=a.timeout, return_token_ids=a.return_token_ids)   # E2 ids (v41_server only)
    ident = server.assert_identity(a.expect_model)
    its = s.ordered()
    if a.n:
        its = its[:a.n]
    mt = a.max_tokens or s.c_max
    out = Path(a.out) if a.out else RESULTS / (a.tag or "untagged") / f"{s.name}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; resume is the scheduler's job, use a new --out")
    w = C.ResultWriter(out)
    ident_ref = R.sha256_text(json.dumps(ident, sort_keys=True))
    w.write(R.header_record(
        suite=s.name, protocol_sha256=PROTOCOL_SHA, harness=HARNESS, identity_start=ident,
        expected_model=a.expect_model, seqmax=(ident.get("health") or {}).get("seqmax"), data=s.data_meta(),
        item_ids_sha256=hashlib.sha256("\n".join(it["id"] for it in its).encode()).hexdigest(), n_items=len(its),
        subset_seed=SEED, sampling_base=s.sampling(its[0], mt).asdict() | {"seed": "crc32(suite/item_id/sample)"},
        argv=sys.argv, started=C.now(), return_token_ids=a.return_token_ids, mode=s.mode, c_max=s.c_max, max_tokens=mt, mem_state=C.mem_state()))
    for k, it in enumerate(its):
        gen = s.sampling(it, mt)
        msgs = s.messages(it)
        resp, err = None, None
        for attempt in range(1, 4):                       # §3.3 X = "error after 3 retries"
            try:
                resp = server.chat(msgs, gen)
                err = None
                break
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:300]}"
                time.sleep(5)
        if resp is not None and resp.get("model") != a.expect_model:
            w.write({"type": "abort", "why": f"response model {resp.get('model')!r}", "at": C.now()})
            raise C.IdentityError(f"response model {resp.get('model')!r} != {a.expect_model!r} at {it['id']}")
        msg = ((resp or {}).get("choices") or [{}])[0].get("message") or {}
        gen_text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
        rec = R.item_record(suite=s.name, item_id=it["id"], sample=0, seed=gen.seed, messages=msgs,
                            sampling=gen.asdict(), response=resp, identity_ref=ident_ref, at=C.now(), attempt=attempt,
                            error=err)
        sig = l2_loops.v2_loop_signals(gen_text, rec["generated_token_ids"]) if resp else None
        rec["loop"] = sig
        rec["outcome"] = outcome_of(rec["stop_reason"], sig, mt >= s.c_max, err)
        rec["result"] = s.score(it, msg.get("content") or "") if resp else None
        w.write(rec)
        p = (rec["result"] or {}).get("pass")
        print(f"[{s.name}] {k + 1}/{len(its)} {it['id']} {rec['outcome']} {'PASS' if p else 'fail'} "
              f"{rec['n_generated_tokens']} tok", flush=True)          # ids only, never item text
    ident_end = server.identity()
    if ident_end["model_ids"] != ident["model_ids"]:
        w.write({"type": "abort", "why": f"identity changed: {ident_end}", "at": C.now()})
        raise C.IdentityError("identity changed during run")
    w.write({"type": "summary", "identity_end": ident_end, "at": C.now()})
    w.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("list")
    p = sp.add_parser("dryrun")
    p.add_argument("--suite", choices=list(SUITES))
    p = sp.add_parser("run")
    p.add_argument("suite", choices=list(SUITES))
    p.add_argument("--url", required=True)
    p.add_argument("--expect-model", required=True)
    p.add_argument("--max-tokens", type=int, default=None, help="stage cap (default C_max)")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--timeout", type=float, default=7200)
    p.add_argument("--no-return-token-ids", dest="return_token_ids", action="store_false",
                   help="omit \"return_token_ids\": true (default sends it: v2 runs target v41_server with the E2 patch)")
    a = ap.parse_args()
    return {"list": cmd_list, "dryrun": cmd_dryrun, "run": cmd_run}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
