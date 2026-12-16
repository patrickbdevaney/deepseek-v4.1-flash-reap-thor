#!/usr/bin/env python3
"""1214 SHIP model cards: README.md for patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-312E-Thor and -1214-U312-GGUF.

Templates adapted from the 1017 cards (ops/release/cards/u312_README.md, u312_gguf_README.md). Every number comes from
a gate JSON or the build/release metadata at generation time; a missing gate JSON, a gate that must have passed and did
not, or a placeholder left unfilled is an error (exit 2). The text says what was gated and with which numbers, that
comparative evaluations against the 1017 release are pending (post-ship L2, informational), and what differs from the
1017 recipe. No local paths, no e-mail, nothing about refusal removal (release_audit.py checks the output too).

  make_cards.py thor --gates G --stage S --corpus-summary C.json --out README.md
  make_cards.py gguf --gates G --release REL.json --mmproj F [--drafter F] --out README.md
  make_cards.py selftest      (fills both templates from synthetic gate JSONs in a temp dir; CPU only)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

REV = os.environ.get("V41_REV", "1589ebaad349c28fa53ee02584ff0b48c1728522")
BASE = os.environ.get("V41_BASE_REPO", "deepseek-ai/DeepSeek-V4.1-Flash-1214")
GH = "https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor"
HF = "https://huggingface.co"
R17_THOR = "patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor"
R17_GGUF = "patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF"
R14_THOR = "patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-312E-Thor"
R14_GGUF = "patrickbdevaney/DeepSeek-V4.1-Flash-1214-128GB-312E-IQ1M-GGUF"
FORK = "https://github.com/patrickbdevaney/llama.cpp/tree/deepseek-v4.1-reap-thor"


class CardError(SystemExit):
    def __init__(self, msg):
        super().__init__(2)
        print(f"make_cards: {msg}", file=sys.stderr)


def need(path: Path, verdict: str | None = "PASS") -> dict:
    if not path.exists():
        raise CardError(f"missing gate file {path.name}")
    d = json.load(open(path))
    if verdict and d.get("verdict") != verdict:
        raise CardError(f"{path.name}: verdict {d.get('verdict')} (card needs {verdict})")
    return d


def n(x, nd=0) -> str:
    return f"{x:,.{nd}f}"


def fill(tpl: str, v: dict) -> str:
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: str(v[m.group(1)]) if m.group(1) in v else m.group(0), tpl)
    left = sorted(set(re.findall(r"\{\{(\w+)\}\}", out)))
    if left:
        raise CardError(f"unfilled placeholders: {left}")
    for rx in (r"/home/[a-z_][a-z0-9_-]*/", r"/media/", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
               r"(?i)abliterat|uncensor|refusal[- ]removed"):
        if re.search(rx, out):
            raise CardError(f"card text matches a forbidden pattern {rx!r}")
    return out


RECIPE = """\
## Recipe: the 1017 U312g recipe on the 1214 checkpoint

The pipeline is the one that produced
[DeepSeek-V4.1-Flash-1017-U312-Thor]({HF}/{R17_THOR}) (U312 + GPTQ NVFP4 overlay, "U312g") and its
[GGUF]({HF}/{R17_GGUF}): one S1 teacher + saliency pass, the K=312 expert solver (keep-set + per-expert precision at a
fixed byte budget), super-experts kept bit-exact in MXFP4, the base model's DSpark/MTP layers and vision tower carried
unchanged, an RTN NVFP4 dense overlay, then the GPTQ-rounded NVFP4 overlay (lever 1). Differences for 1214:

- **Calibration:** one S1 pass over {{CORPUS_TOKENS}} tokens in {{CORPUS_ROWS}} rows and {{CORPUS_BUCKETS}} buckets,
  rendered with 1214's own `encoding/encoding.py`. It includes a deterministic slice of {{PAR_DOCS}} documents
  ({{PAR_TOKENS}} tokens) in which independent multi-step tool traces were restructured into 1214 parallel-call
  blocks. The held-out rows ({{HELD_ROWS}} rows, {{HELD_TOKENS}} tokens) never calibrate.
- **Solver:** super-experts are pinned from 1214's own expert banks (same drift rule as 1017). The 1017 A192 keep-set
  is not forced and the A192-derived bucket caps are dropped. The quant-error proxy constants (per-level allocation
  errors, iso-byte constants) are carried over from 1017, not re-measured on 1214.
- **Encoding:** 1214 renders prompts with the same text as 1017 (byte-identical on 40 test renders) but tokenizes
  span-aware: special-token spellings become control tokens only inside the encoder's own spans.
"""

THOR = """\
---
license: mit
base_model: {BASE}
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - deepseek
  - deepseek-v4.1-flash
  - moe
  - expert-pruning
  - iq1_m
  - nvfp4
  - engram
  - jetson-thor
  - cuda
---

# DeepSeek-V4.1-Flash-1214-128GB-312E-Thor

This is [DeepSeek-V4.1-Flash-1214]({HF}/{BASE}) cut to **312 of 384 routed experts per layer**. The kept experts are
quantized to about {{BPW}} bits per weight, and the dense weights are served from a GPTQ-rounded NVFP4 overlay. It is
stored in the `thor-v1` layout for one 128 GB NVIDIA Jetson AGX Thor, with the Engram tables read per token from NVMe.

> **Porting to other hardware:** researched (not yet tested) recipes for DGX Spark, RTX 50/40/30-series and multi-GPU rigs, H100/H200/B200, Apple Silicon, AMD Strix Halo/Radeon/Instinct, Intel Arc and CPU hosts, with a brief for coding agents and a verification contract: [PORTING/](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor/tree/main/PORTING).

It is the 1214 rebuild of [DeepSeek-V4.1-Flash-1017-U312-Thor]({HF}/{R17_THOR}), made with the same recipe (see
[Recipe](#recipe-the-1017-u312g-recipe-on-the-1214-checkpoint)). A
[GGUF version for llama.cpp]({HF}/{R14_GGUF}) is published separately.

**Status.** This build passed the correctness gates below, which were registered before any data. They check that
the build is not broken; they do not compare it with the 1017 build. **Comparative evaluations against the 1017 U312g
release (the 21-suite L2 task set and the other S10 measures) have not run yet.** They are scheduled after release and
are informational. Until then, the 1017 card's quality and speed results should not be assumed to carry over to this
build.

## Model overview

| | |
|---|---|
| Base model | [`{BASE}`]({HF}/{BASE}) at `{REV}` |
| Routed experts | **312 of 384 per layer**, 6 active, plus 1 shared expert. Keep-set fingerprint `{{KEEP8}}…` (`keepset.json`) |
| Routed experts, precision | {{SLOTS}} kept expert slots: {{LEVELS}}. {{EXPERT_BYTES}} bytes ({{EXPERT_GIB}} GiB), **{{BPW}} bpw** on average. The per-layer allocation is in `thor.json` |
| Dense path | the base checkpoint's FP8/BF16 tensors in `layer-NN.safetensors`, served from an **NVFP4 overlay** (40 layer files per set): `overlay_nvfp4_gptq/` (GPTQ-rounded, **recommended**, the gated configuration) or `overlay_nvfp4/` (RTN, kept for reference; not gated) |
| Speculative-decoding layers | the base model's 3 DSpark/MTP layers, unchanged (`mtp-0..2.safetensors`) |
| Vision | the base model's ViT and aligner, BF16, unchanged (`vision.safetensors`); not separately evaluated on this build |
| Size on disk | build {{BUILD_BYTES}} bytes ({{BUILD_GIB}} GiB), plus {{OV_GIB}} GiB per overlay (only one is loaded) |
| Healing | none |
| Licence | MIT, inherited from the base model |

`thor.json` is the layout manifest (per-file bytes and sha256, per-tensor types, per-layer pools).
`overlay_nvfp4/MANIFEST.json` and `overlay_nvfp4_gptq/MANIFEST.json` list each overlay's files, bytes and sha256.
`reap_keepset.json` is a byte-identical copy of `keepset.json` under the name the start script expects. `gates/`
holds the gate results below as JSON.

## Release gates (measured on a Jetson AGX Thor)

| gate | rule (registered before data) | measured | verdict |
|---|---|---|---|
| G-ENC | prompt renderer and tool-call parser ported to 1214 `encoding.py`: its 5 golden tests pass, and a parallel-tool-call render → parse round trip is exact | goldens {{ENC_GOLD}}, parallel round trips {{ENC_PAR}} | {{ENC_V}} |
| G-KL | {{KL_ROWS}} held-out rows ({{KL_TOKENS}} scored tokens: {{KL_MIX}}), teacher-forced, scored against the 1214 teacher's logits from the same S1 pass: top-32 KL ≤ 0.60 and top-1 agreement ≥ 0.75{{KL_AMEND_RULE}} | top-32 KL **{{KL}}**, top-1 agreement **{{TOP1}}**{{KL_AMEND_MEAS}} | {{KL_V}} |
| G-SMOKE | the engine loads; 8K-context plain decode ≥ 24.0 tok/s; 200K-context plain decode ≥ 22.0 tok/s; at least 3.0 GiB of host memory left free in every run; 20 fixed prompts (chat, code, a tool call, parallel tool calls) all parse, with no greedy loop | 8K decode **{{AR8K}} tok/s**; 200K decode **{{AR200K}} tok/s**; lowest free memory {{MINMEM}} GiB; {{SM_OK}}/{{SM_N}} prompts ok, {{SM_LOOPS}} loops, up to {{SM_PAR}} tool calls in one turn | {{SM_V}} |

What these numbers are not:

- G-KL is a broken-build detector. Its rows are 1214 held-out rows ({{KL_MIX}}; no general-text or math row), so its
  values are not comparable with the 1017 card's 69-row L1 numbers (kl32 0.473 for U312g).
{{KL_AMEND_NOTE}}- Also measured on this build (reported, not gated): speculative decoding with the DSpark layers at 8K context
  {{SPEC8K}} tok/s ({{SPEC_TPV}} tokens per verify step); prefill {{PF8K}} tok/s at 8K context.

**Pending (post-release, informational, never un-ships the build):** the 21-suite L2 task set replayed with the exact
settings of the stored 1017 U312g run, reported as paired differences against it.

{{RECIPE}}
## Quickstart

The server and its start script are in [`cuda/`]({GH}/tree/main/cuda) of the pipeline repository. The engine targets
`sm_110a` (Jetson AGX Thor) only and needs CUDA 13 and liburing.

```bash
# 1. this repository (weights, NVFP4 overlays, tokenizer)
hf download {R14_THOR} --local-dir ~/models/DeepSeek-V4.1-Flash-1214-128GB-312E-Thor

# 2. Engram row files on local NVMe, built from the 1214 base checkpoint (see below), at $CKPT/engram_rows or ENGRAM_DIR

# 3. build and start
git clone {GH} && cd deepseek-v4.1-flash-reap-thor/cuda
scripts/build_v41.sh v41_server
CKPT=~/models/DeepSeek-V4.1-Flash-1214-128GB-312E-Thor ./start.sh   # GPTQ NVFP4 overlay, DSpark K=3, 32K context
```

The gates launched `v41_server` (the v1.1 engine, unchanged) directly with `--ckpt`, `--keepset`, `--engram`,
`--spec 3` and `DSV4_NVFP4_OVERLAY` pointing at `overlay_nvfp4_gptq/`. The server provides an OpenAI-style
`/v1/chat/completions` endpoint with streaming, tool calls and image input. Don't start it beside another
model-loading process: on Thor's unified memory that can hard-reboot the board.

### Engram row files (required, not included)

The two Engram tables are not pruned and are not in this repository. **Build them from the 1214 checkpoint:** 1214's
Engram shards differ from 1017's, so row files made for the 1017 builds do not fit this model. Download shards 47 and
48 of [`{BASE}`]({HF}/{BASE}) at `{REV}` and run
[`ops/s09_engram_rowfile.py`]({GH}/blob/main/ops/s09_engram_rowfile.py) `build` and then `verify --full`, with
`V41_SRC` set to that checkpoint directory and `V41_REV={REV}`. The result is two `.v41rows` files of about 101 GB
each, which must sit on a local NVMe drive (they are read per token with `O_DIRECT`).

## Limitations

- **Not yet compared with 1017.** Only the correctness gates above have run. Task-level results, the loop rate on
  long code generation (a known U312 weakness on 1017: 16.3% of L2 answers truncated, mostly code loops), knowledge
  coverage and tool-call decision fidelity have not been measured on this build.
- **Literal special-token spellings in user text.** The v1.1 CUDA server tokenizes special-token spellings anywhere
  in a prompt as control tokens, while 1214's encoder does so only inside its own spans. Prompt text renders
  byte-exact; token ids differ from 1214's reference only when user or tool text contains such literal spellings or
  grounding markers (2 of the 20 smoke prompts test this; both passed the smoke rule).
- **Context.** G-KL scored rows of up to 16,384 tokens; G-SMOKE decoded at 8K and 200K context. Quality at contexts
  beyond 16,384 tokens was not evaluated.
- **Runtime lock-in.** Only the CUDA server above reads the `thor-v1` layout with IQ1_M/IQ2 expert pools, and it
  targets Jetson AGX Thor (sm_110a). For llama.cpp, use the [GGUF version]({HF}/{R14_GGUF}).
- No `config.json`; the architecture lives in `thor.json`.

## License & attribution

MIT, the same as the base model. The weights are derived from [DeepSeek-V4.1-Flash-1214]({HF}/{BASE}) by
[DeepSeek-AI]({HF}/deepseek-ai). Its licence is copied unchanged in [`LICENSE`](LICENSE).

## Citation

```bibtex
@misc{devaney2026dsv41u312thor1214,
  title        = {DeepSeek-V4.1-Flash-1214-128GB-312E-Thor: a 312-of-384 expert DeepSeek-V4.1-Flash-1214 for one Jetson AGX Thor},
  author       = {Patrick Devaney},
  year         = {2026},
  howpublished = {\\url{https://huggingface.co/{R14_THOR}}}
}
```
"""

GGUF = """\
---
license: mit
base_model: {BASE}
base_model_relation: quantized
tags:
  - gguf
  - llama.cpp
  - deepseek
  - deepseek-v4.1-flash
  - moe
  - expert-pruning
  - iq1_m
  - nvfp4
  - engram
  - jetson-thor
---

# DeepSeek-V4.1-Flash-1214-128GB-312E-IQ1M-GGUF

This is the GGUF version of [DeepSeek-V4.1-Flash-1214-128GB-312E-Thor]({HF}/{R14_THOR}), for llama.cpp. It holds the same
weights as that build: **312 of 384 routed experts per layer** of [DeepSeek-V4.1-Flash-1214]({HF}/{BASE}) at about
{{BPW}} bits per weight, and the dense path from the **GPTQ NVFP4 overlay**. The tensors were written straight from the
`thor-v1` layout by the same converter as the [1017 U312 GGUF]({HF}/{R17_GGUF}). Nothing was requantized from another
GGUF.

> **Porting to other hardware:** researched (not yet tested) recipes for DGX Spark, RTX 50/40/30-series and multi-GPU rigs, H100/H200/B200, Apple Silicon, AMD Strix Halo/Radeon/Instinct, Intel Arc and CPU hosts, with a brief for coding agents and a verification contract: [PORTING/](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor/tree/main/PORTING).

**It needs our llama.cpp fork.** Upstream llama.cpp cannot load it: it uses per-pool expert tensors, NVFP4 with a
per-tensor scale, and the Engram row store. The fork is
[`patrickbdevaney/llama.cpp`]({FORK}), tag **`{{FORK_TAG}}`** (commit `{{FORK_TAG_COMMIT}}`). {{FORK_NOTE}} Its code
is identical to `9d19db67f`, the commit the 1017 GGUF was validated on.

**Status.** The GGUF passed the gates below. **Comparative evaluations against the 1017 release have not run yet**;
see the [Thor card]({HF}/{R14_THOR}) for what was measured on the build itself.

## Files

| | |
|---|---|
| GGUF | {{N_SHARDS}} shards of at most 20 GB (`llama-gguf-split`), {{GGUF_BYTES}} bytes in total. Load the first shard; llama.cpp finds the rest |
| Unsplit source | one file of {{GGUF_BYTES}} bytes, sha256 `{{GGUF_SHA}}` (validated as one file; see Limitations) |
| Vision projector | `{{MMPROJ_NAME}}`, {{MMPROJ_BYTES}} bytes, sha256 `{{MMPROJ_SHA}}` (the base model's ViT and aligner, BF16) |
| DSpark drafter (optional) | {{DRAFTER_ROW}} |

{{SHARD_TABLE}}

## What is in the GGUF

| part | type |
|---|---|
| routed experts | per-layer pools, as in the Thor build: {{LEVELS_SHORT}}. {{BPW}} bpw on average |
| router | BF16, 312 rows per layer (the kept experts only) |
| attention, indexer, shared expert | NVFP4 (GPTQ overlay, bit-exact repack) plus an F32 per-tensor scale |
| embedding, output, norms, compressor | BF16 |
| hyper-connections, sinks | F32 |
| Engram `wkv` | BF16 (exact decode of the FP8 source) |
| Engram tables | **not in the GGUF**: build the row files locally from the 1214 checkpoint (below) |
| chat template | 1214's own `chat_template.jinja`, embedded |
| vision tower | separate file (above) |
| DSpark/MTP layers | separate, optional file (above) |

## Running it

```bash
git clone -b {{FORK_TAG}} https://github.com/patrickbdevaney/llama.cpp && cd llama.cpp
thor/build.sh                                  # CUDA, sm_110
hf download {R14_GGUF} --local-dir ~/models/DeepSeek-V4.1-Flash-1214-128GB-312E-IQ1M-GGUF

LLAMA_ENGRAM_ROWFILE_DIR=<dir with the two .v41rows files> \\
build/bin/llama-server -m ~/models/DeepSeek-V4.1-Flash-1214-128GB-312E-IQ1M-GGUF/{{SHARD1}} \\
  -ngl 999 -c 16384 -np 1 --jinja --no-prefill-assistant \\
  --mmproj ~/models/DeepSeek-V4.1-Flash-1214-128GB-312E-IQ1M-GGUF/{{MMPROJ_NAME}}
```

**Use `--jinja`.** It selects the chat template embedded in the GGUF, which is 1214's own `chat_template.jinja`
byte for byte (checked under Validation). These are the arguments the checks below used. `--no-prefill-assistant`
only changes requests whose last message is from the assistant. The fork's `thor/start.sh` defaults to the 1017
GGUF file names, so pass the arguments above directly.

{{DRAFTER_RUN}}

**Engram row files.** Build them with
[`ops/s09_engram_rowfile.py`]({GH}/blob/main/ops/s09_engram_rowfile.py) from shards 47 and 48 of
[`{BASE}`]({HF}/{BASE}) at `{REV}` (set `V41_SRC` to that directory and `V41_REV={REV}`); the format is in
[`ENGRAM_ROWFILE.md`]({GH}/blob/main/llamacpp/ENGRAM_ROWFILE.md). 1214's Engram tables differ from 1017's, so row
files built for the 1017 GGUFs do not fit this model. The rows are read per token with `O_DIRECT`, so they need a
fast NVMe drive, not RAM.

## Validation

**G-GGUF (registered before data).** Four parts, all required:

1. The `gguf_validate` gate against our CUDA engine running the same U312 + GPTQ weights. Both were scored against
   the unpruned 1214 teacher, teacher-forced, on the same {{VAL_ROWS}} held-out rows ({{VAL_TOKENS}} tokens); the
   engine's scores are the ones from the Thor build's G-KL gate. Rule: GGUF KL minus engine KL ≤ +0.03, and top-1
   agreement no more than 0.01 below the engine's.

| | GGUF (llama.cpp fork) | CUDA engine (U312, GPTQ overlay) |
|---|---|---|
| top-32 KL to the teacher (nats), lower is better | **{{VAL_KL_G}}** | {{VAL_KL_C}} |
| top-1 agreement with the teacher | **{{VAL_T1_G}}** | {{VAL_T1_C}} |

   GGUF minus engine KL: {{VAL_DIFF}} (row-cluster 95% CI [{{VAL_LO}}, {{VAL_HI}}]). {{VAL_V}}.

2. The same 20 fixed prompts as the Thor build's smoke gate (chat, code, a tool call, parallel tool calls), greedy,
   on `llama-server` with the arguments above: {{GS_OK}}/{{GS_N}} ok, {{GS_LOOPS}} loops, up to {{GS_PAR}} tool calls in
   one turn. {{GS_V}}.

3. **Chat template.** The template embedded in the GGUF, as `llama-server` applies it (`/apply-template`, then
   `/tokenize`), was compared token for token with 1214's own `encoding.py` (`encode_messages` + `tokenize_prompt`).
   The comparison covered its 5 golden tests and a multi-turn conversation with parallel tool calls, in thinking and
   chat mode: {{TPL_OK}} of {{TPL_N}} identical. {{TPL_V}}.

4. **End of turn.** The GGUF header's end-of-sequence id is {{EOS_ID}} (`{{EOS_TOK}}`), the token 1214 ends every
   assistant turn with. Header `eot`/`eom` ids: {{EOT_EOM}}. Real generations stopped there and did not run on into a
   new user turn: {{STOP_TXT}}. {{STOP_V}}.

**Image input (sanity check, reported, not gated).** On the same server with the mmproj: {{IMG_OK}} of {{IMG_N}}
generated-image questions answered exactly; the newspaper photo's headline {{IMG_NEWS}}.

{{DRAFT_VALIDATION}}

## Limitations

- **Not yet compared with 1017.** The task-level results on the 1017 cards were not re-measured on 1214. The known
  1017 U312 weakness, looping on long code generation, has not been re-checked here; for long code output, use a
  repetition stop or a lower token limit.
- **Literal special-token spellings in user text** are tokenized as control tokens by llama.cpp's server, as by our
  CUDA server; 1214's own encoder does so only inside its spans. Prompts without such literal spellings are
  unaffected.
- **Context.** Validation and serving checks ran at `-c 16384`. Quality past 16K was not measured with this GGUF.
- **Hardware.** Only run on CUDA, on a Jetson AGX Thor. Other backends are untested.
- **Validation was on the unsplit file.** The shards were not loaded and run. Their tensor names, types, shapes and
  sizes match the unsplit file, as do random content samples, and each shard's sha256 matches the Hub's.

## Provenance

- **Teacher:** `{BASE}` @ `{REV}`.
- **Weights:** U312 keep-set `{{KEEP8}}…`, GPTQ NVFP4 overlay; same recipe as the
  [1017 U312 GGUF]({HF}/{R17_GGUF}), with the differences listed on the [Thor card]({HF}/{R14_THOR}).
- **Fork:** `patrickbdevaney/llama.cpp` tag `{{FORK_TAG}}` @ `{{FORK_TAG_COMMIT}}`.
- **Licence:** MIT, inherited from the base model.
"""


def statics(t: str) -> str:
    for k, v in {"BASE": BASE, "REV": REV, "HF": HF, "GH": GH, "R17_THOR": R17_THOR, "R17_GGUF": R17_GGUF,
                 "R14_THOR": R14_THOR, "R14_GGUF": R14_GGUF, "FORK": FORK}.items():
        t = t.replace("{" + k + "}", v)
    return t


LEVEL_ORDER = ["IQ1_M", "MXFP4", "IQ2_XXS", "IQ2_XS", "Q3_K"]


def level_text(tj: dict) -> tuple[str, str, int]:
    c = collections.Counter()
    for v in tj["pools"].values():
        for p in v["pools"]:
            c[p["level"]] += p["hi"] - p["lo"]
    names = sorted(c, key=lambda k: (LEVEL_ORDER.index(k) if k in LEVEL_ORDER else 99, k))
    long = ", ".join(f"{n(c[k])} {k}" + (" (bit-exact from the source)" if k == "MXFP4" else "") for k in names)
    short = "mostly IQ1_M, with " + ", ".join(k + (" (bit-exact from the source)" if k == "MXFP4" else "")
                                              for k in names if k != "IQ1_M") + " slots"
    return long, short, sum(c.values())


def corpus_vals(cs: dict) -> dict:
    par = cs.get("parallel", {})
    docs = sum(par.get(k, {}).get("docs", 0) for k in ("slice", "main"))
    toks = sum(par.get(k, {}).get("tokens", 0) for k in ("slice", "main"))
    return {"CORPUS_TOKENS": n(cs["tokens_total"]), "CORPUS_ROWS": cs["rows"], "CORPUS_BUCKETS": len(cs["per_bucket"]),
            "PAR_DOCS": docs, "PAR_TOKENS": n(toks), "HELD_ROWS": cs["heldout"]["rows"],
            "HELD_TOKENS": n(cs["heldout"]["tokens"])}


def thor_card(a) -> str:
    G, S = Path(a.gates), Path(a.stage)
    enc, kl, sm = need(G / "g_enc.json"), need(G / "g_kl.json"), need(G / "g_smoke.json")
    rows = need(G / "gkl_rows.json", None)
    tj = json.load(open(S / "thor.json"))
    if not tj.get("complete") or tj.get("n_routed_experts") != 312 or tj.get("source_revision") != REV:
        raise CardError("thor.json is not a complete 312-expert build of the pinned 1214 revision")
    long, _, slots = level_text(tj)
    build = sum(p.stat().st_size for p in S.iterdir() if p.is_file() and p.name != "README.md")
    ov = sum(p.stat().st_size for p in (S / "overlay_nvfp4_gptq").glob("L*.safetensors"))
    mix = collections.Counter(r["bucket"].removeprefix("s1_") for r in rows["rows"])
    v = {"BPW": f"{tj['expert_bpw']:.3f}", "KEEP8": tj["keepset_sha256"][:8], "SLOTS": n(slots), "LEVELS": long,
         "EXPERT_BYTES": n(tj["expert_bytes"]), "EXPERT_GIB": f"{tj['expert_bytes'] / 2**30:.1f}",
         "BUILD_BYTES": n(build), "BUILD_GIB": f"{build / 2**30:.1f}", "OV_GIB": f"{ov / 2**30:.2f}",
         "ENC_GOLD": enc["counts"]["golden_ours"], "ENC_PAR": enc["counts"]["parallel_rt_cases"], "ENC_V": enc["verdict"],
         "KL_ROWS": kl["rows"], "KL_TOKENS": n(kl["tokens"]),
         "KL_MIX": ", ".join(f"{c} {b}" for b, c in mix.most_common()),
         "KL": f"{kl['kl32']:.4f}", "TOP1": f"{kl['top1']:.4f}", "KL_V": kl["verdict"],
         "AR200K": f"{sm['ar200k_tok_s']:.2f}", "MINMEM": f"{min(sm['min_memavail_gib'].values()):.2f}",
         "SPEC8K": f"{sm['reported']['spec8k_tok_s']:.2f}", "SPEC_TPV": f"{sm['reported']['spec8k_tok_per_verify']:.2f}",
         "PF8K": f"{sm['reported']['prefill8k_tok_s']:.0f}",
         "AR8K": f"{sm['ar8k_tok_s']:.2f}", "SM_OK": sm["smoke"]["n_ok"], "SM_N": sm["smoke"]["n"],
         "SM_LOOPS": sm["smoke"]["loops"], "SM_PAR": sm["smoke"]["parallel_max_calls"], "SM_V": sm["verdict"]}
    am = kl.get("amendment")
    if am:
        if kl.get("verdict_as_registered") is None:
            raise CardError("g_kl.json has an amendment but no verdict_as_registered")
        v["KL_V"] = f"{kl['verdict']} under the amended rule ({kl['verdict_as_registered']} as registered)"
        v["KL_AMEND_RULE"] = ("; amended by the owner on 2026-12-15, after the result and before any re-scoring: top-32 KL no higher than "
                              "the shipped 1017 U312g's per-category KL re-weighted to these rows' mix, and KL ≤ 0.10 on tool-call "
                              "name/parameter tokens")
        v["KL_AMEND_MEAS"] = (f"; 1017 U312g re-weighted to this mix: {am['ref_1017_equiv_kl32']:.4f}; tool-call name/parameter "
                              f"tokens: KL {kl['reported_dsml_decision']['kl32']:.4f}, top-1 {kl['reported_dsml_decision']['top1']:.4f}")
        v["KL_AMEND_NOTE"] = ("- G-KL failed its registered limits (KL ≤ 0.60, top-1 ≥ 0.75). The 0.60 limit came from the 1017 card's\n"
                              "  mixed 69-row panel; these rows are mostly tool-call rows, which were the highest-KL category for 1017 too\n"
                              f"  (0.899). The owner accepted the build on a comparison with 1017 on the same mix ({kl['kl32']:.4f} vs\n"
                              f"  {am['ref_1017_equiv_kl32']:.4f}). That 1017 figure is an estimate: per-category values from other rows and\n"
                              "  another teacher. Top-1 agreement stays below the registered 0.75.\n")
    else:
        v["KL_AMEND_RULE"] = v["KL_AMEND_MEAS"] = v["KL_AMEND_NOTE"] = ""
    v.update(corpus_vals(json.load(open(a.corpus_summary))))
    v["RECIPE"] = fill(statics(RECIPE), v)
    return fill(statics(THOR), v)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def template_fields(gg: dict) -> dict:
    t, e = gg["template"], gg["eos_ids"]
    stops = gg.get("stop") or []
    desc = {"completion_ids_chat": "a raw completion on 1214-tokenized ids", "chat_chat": "a chat-mode chat completion",
            "chat_thinking": "a thinking-mode chat completion"}
    st = "; ".join(f"{desc.get(c['test'], c['test'])}: "
                   + (f"stop type `{c['stop_type']}`" if c.get("stop_type") else f"finish reason `{c.get('finish_reason')}`")
                   + (f" after {c['completion_tokens']} of {c['max_tokens']} tokens" if c.get("completion_tokens") is not None else "")
                   for c in stops)
    eot = ", ".join(f"{k} {e.get(k + '_token_id') if e.get(k + '_token_id') is not None else 'unset'}" for k in ("eot", "eom"))
    tv = "PASS" if gg["template_match"] else "FAIL"
    if gg.get("template_rule") == "b":
        pp = t.get("parallel_plain") or []
        tv = (f"{tv} under the amended rule: the embedded template renders all {t['n']} byte for byte when applied "
              f"directly ({t.get('offline_exact')}), and `llama-server` matches token for token on every case its chat "
              f"API can express (goldens 1, 2, 5, and the parallel-call conversation without tool namespaces: "
              f"{sum(bool(c.get('ok')) for c in pp)} of {len(pp)}). The other cases differ because `llama-server` drops "
              "message fields 1214 uses: tools attached to a later system message, the `task` and `mask` fields, and "
              "tool namespaces (`clock::get_time` reaches the template as `get_time`). Requests that use those "
              "features are rendered without them")
    return {"TPL_OK": t["n_ok"], "TPL_N": t["n"], "TPL_V": tv,
            "EOS_ID": e["eos_token_id"], "EOS_TOK": e["terminator"], "EOT_EOM": eot + " (one end-of-sequence id is enough "
            "here: it is the turn terminator)" if e["eos_token_id"] == e["terminator_id"] else eot,
            "STOP_TXT": st, "STOP_V": "PASS" if gg["stop_ok"] else "FAIL"}


def gguf_card(a) -> str:
    G = Path(a.gates)
    gg = need(G / "g_gguf.json")
    ft = need(G / "fork_tag.json", None)
    if not (gg.get("template_match") and gg.get("stop_ok") and (gg.get("eos_ids") or {}).get("terminator_ok")):
        raise CardError("g_gguf.json lacks template_match / stop_ok / eos terminator_ok (amendment dca4fa0)")
    dr = need(G / "g_draft.json", None)
    rel = json.load(open(a.release))
    if rel.get("verdict") != "PASS":
        raise CardError(f"release.json verdict {rel.get('verdict')}: shards not verified")
    sh = rel["shards"]
    tot = sum(x["bytes"] for x in sh.values())
    table = ["| shard | bytes | sha256 |", "|---|---:|---|"] + [f"| `{k}` | {n(x['bytes'])} | `{x['sha256']}` |"
                                                               for k, x in sorted(sh.items())]
    val, smk, img = gg["validate"], gg["smoke"], gg.get("vision") or {}
    mm = Path(a.mmproj)
    v = {"BPW": f"{gg['build']['expert_bpw']:.3f}", "KEEP8": gg["build"]["keepset_sha256"][:8],
         "LEVELS_SHORT": gg["build"]["levels_short"], "FORK_TAG": ft["tag"], "FORK_TAG_COMMIT": ft["commit"][:12],
         "FORK_NOTE": ("The checks below ran on a build of exactly that commit." if ft["commit"].startswith(ft["gated_commit"])
                       else f"The checks below ran on a build of `{ft['gated_commit']}`, which differs from it only in "
                            "`thor/` launcher scripts, not in any code the server runs."),
         "N_SHARDS": len(sh), "GGUF_BYTES": n(tot), "GGUF_SHA": rel["src_sha256"], "SHARD_TABLE": "\n".join(table),
         "SHARD1": sorted(sh)[0], "MMPROJ_NAME": mm.name, "MMPROJ_BYTES": n(mm.stat().st_size), "MMPROJ_SHA": sha256(mm),
         "VAL_ROWS": val["n_rows"], "VAL_TOKENS": n(val["n_tokens"]),
         "VAL_KL_G": f"{val['G1']['kl32_gguf']:.4f}", "VAL_KL_C": f"{val['G1']['kl32_ctrl']:.4f}",
         "VAL_T1_G": f"{val['G2']['top1_gguf']:.4f}", "VAL_T1_C": f"{val['G2']['top1_ctrl']:.4f}",
         "VAL_DIFF": f"{val['G1']['diff']:+.4f}", "VAL_LO": f"{val['reported']['diff_ci']['lo']:+.4f}",
         "VAL_HI": f"{val['reported']['diff_ci']['hi']:+.4f}", "VAL_V": val["verdict"],
         "GS_OK": smk["n_ok"], "GS_N": smk["n"], "GS_LOOPS": smk["loops"], "GS_PAR": smk["parallel_max_calls"],
         "GS_V": smk["verdict"], "IMG_OK": img.get("correct", "n/a"), "IMG_N": img.get("n", "n/a"),
         **template_fields(gg),
         "IMG_NEWS": ("was quoted correctly (\"MEN WALK ON MOON\")" if img.get("newspaper") else
                      "was not quoted correctly")}
    if dr["verdict"] == "PASS":
        if not a.drafter:
            raise CardError("g_draft PASS but no --drafter file given")
        d = Path(a.drafter)
        v["DRAFTER_ROW"] = (f"`{d.name}`, {n(d.stat().st_size)} bytes, sha256 `{sha256(d)}`. The 1214 base model's own "
                            "DSpark drafter (`mtp.0-2`), not pruned, converted with the fork's `--dspark` export "
                            f"(target layers {dr['target_layers']})")
        v["DRAFTER_RUN"] = (f"**Optional DSpark drafter.** Add `-md {d.name} -ngld 999 --spec-type draft-dspark "
                            "--spec-draft-n-max 3 --spec-draft-p-min 0.5`. It is not on by default: on 1017 the drafter "
                            "and the mmproj together left under 3 GiB of free memory at 16K context, so leave out "
                            "`--mmproj` when you use it.")
        v["DRAFT_VALIDATION"] = (
            "**G-DRAFT (registered before data).** 12 fixed text prompts, up to 256 tokens, greedy, 3 drafts per step, "
            "`p-min` 0.5, the method of the 1017 parity check. Rule: acceptance ≥ 0.369 (half the 1017 drafter's "
            f"0.738). Measured: **{dr['accept_rate']:.3f}** ({n(dr['draft_accepted'])} of {n(dr['draft_n'])} drafted "
            f"tokens accepted). PASS. Reported, not gated: median decode speed with vs without the drafter "
            f"{dr['median_ratio']:.2f}× over the 12 prompts, {dr['identical_text']} of 12 answers byte-identical to plain "
            "decoding (a near-tie can flip in the batched verify pass). The drafter arm ran without the mmproj.")
    else:
        why = (f"its acceptance was {dr['accept_rate']:.3f}, under the registered minimum of 0.369"
               if dr.get("accept_rate") is not None else f"its check did not complete ({dr.get('why', 'see gates')})")
        v["DRAFTER_ROW"] = f"**not included**: {why}"
        v["DRAFTER_RUN"] = ("**No DSpark drafter.** The 1214 drafter did not pass its registered check (see Validation), "
                            "so it is not in this repository. The CUDA engine build keeps its native DSpark/MTP layers.")
        v["DRAFT_VALIDATION"] = (f"**G-DRAFT (registered before data): FAIL.** The 1214 DSpark drafter was converted and "
                                 f"measured with the 1017 parity method (12 prompts, 3 drafts, `p-min` 0.5); {why}. "
                                 "As registered, the GGUF ships without it.")
    return fill(statics(GGUF), v)


def selftest() -> int:
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); G = t / "gates"; S = t / "stage"; G.mkdir(); S.mkdir()
        for ov in ("overlay_nvfp4", "overlay_nvfp4_gptq"):
            (S / ov).mkdir()
            for L in range(40):
                (S / ov / f"L{L:02d}.safetensors").write_bytes(b"x" * 100)
        pools = {str(L): {"pools": [{"lo": 0, "hi": 2, "level": "MXFP4"}, {"lo": 2, "hi": 312, "level": "IQ1_M"}]}
                 for L in range(40)}
        (S / "thor.json").write_text(json.dumps({"complete": True, "n_routed_experts": 312, "source_revision": REV,
                                                 "pools": pools, "expert_bpw": 1.7671, "expert_bytes": 97564262400,
                                                 "keepset_sha256": "ab" * 32}))
        (S / "layer-00.safetensors").write_bytes(b"y" * 1000)
        J = lambda p, d: (G / p).write_text(json.dumps(d))  # noqa: E731
        J("g_enc.json", {"verdict": "PASS", "counts": {"golden_ours": "5/5", "parallel_rt_cases": "2/2"}})
        J("g_kl.json", {"verdict": "PASS", "kl32": 0.41, "top1": 0.8, "tokens": 104000, "rows": 16})
        J("gkl_rows.json", {"rows": [{"bucket": "s1_toolcall"}] * 11 + [{"bucket": "s1_multilingual"}] * 3})
        J("g_smoke.json", {"verdict": "PASS", "ar8k_tok_s": 25.1, "ar200k_tok_s": 22.4,
                           "min_memavail_gib": {"c8k_ar": 10.1, "c8k_spec": 4.6, "c200k_ar": 9.9},
                           "reported": {"spec8k_tok_s": 32.1, "spec8k_tok_per_verify": 2.71, "prefill8k_tok_s": 311},
                           "smoke": {"n_ok": 20, "n": 20, "loops": 0, "parallel_max_calls": 3}})
        cs = t / "cs.json"
        cs.write_text(json.dumps({"tokens_total": 1520890, "rows": 174, "per_bucket": dict.fromkeys(range(14)),
                                  "parallel": {"slice": {"docs": 3, "tokens": 14057}, "main": {"docs": 9, "tokens": 28761}},
                                  "heldout": {"rows": 19, "tokens": 157883}}))
        A = argparse.Namespace(gates=str(G), stage=str(S), corpus_summary=str(cs))
        card = thor_card(A)
        dump = os.environ.get("MAKE_CARDS_DUMP")   # selftest: write the synthetic cards there for reading
        if dump:
            Path(dump, "thor_selftest.md").write_text(card)
        assert "1,520,890 tokens" in card and "**0.4100**" in card and "80 MXFP4 (bit-exact" in card and "12,400 IQ1_M" in card, card[:400]
        assert "{{" not in card and "/home/" not in card
        mm = t / "mmproj-DeepSeek-V4.1-Flash-1214-bf16.gguf"; mm.write_bytes(b"m" * 10)
        dr = t / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"; dr.write_bytes(b"d" * 10)
        rel = t / "release.json"
        rel.write_text(json.dumps({"verdict": "PASS", "src_sha256": "cd" * 32, "shards": {
            "X-00001-of-00002.gguf": {"bytes": 5, "sha256": "e" * 64}, "X-00002-of-00002.gguf": {"bytes": 6, "sha256": "f" * 64}}}))
        J("g_gguf.json", {"verdict": "PASS", "build": {"expert_bpw": 1.767, "keepset_sha256": "ab" * 32,
                                                       "levels_short": "mostly IQ1_M, with MXFP4 slots"},
                          "fork": {"commit": "b95cc20c8"},
                          "template_match": True, "stop_ok": True,
                          "template": {"n": 7, "n_ok": 7, "served_template_equal": True, "diff": []},
                          "eos_ids": {"eos_token_id": 1, "eot_token_id": None, "eom_token_id": None,
                                      "terminator": "<｜end▁of▁sentence｜>", "terminator_id": 1, "terminator_ok": True},
                          "stop": [{"test": "completion_ids_chat", "ok": True, "stop_type": "eos"},
                                   {"test": "chat_chat", "ok": True, "finish_reason": "stop", "completion_tokens": 12,
                                    "max_tokens": 1024},
                                   {"test": "chat_thinking", "ok": True, "finish_reason": "stop", "completion_tokens": 300,
                                    "max_tokens": 8192}],
                          "validate": {"verdict": "PASS", "n_rows": 15, "n_tokens": 104000,
                                       "G1": {"kl32_gguf": 0.40, "kl32_ctrl": 0.41, "diff": -0.01},
                                       "G2": {"top1_gguf": 0.8, "top1_ctrl": 0.8},
                                       "reported": {"diff_ci": {"lo": -0.02, "hi": 0.0}}},
                          "smoke": {"verdict": "PASS", "n_ok": 20, "n": 20, "loops": 0, "parallel_max_calls": 2},
                          "vision": {"correct": 12, "n": 12, "newspaper": True}})
        J("fork_tag.json", {"tag": "v41-1214-u312", "commit": "bc4eaf039030aabbff88982fdaf07e210453997c",
                            "gated_commit": "b95cc20c8"})
        for verdict in ("PASS", "FAIL"):
            J("g_draft.json", {"verdict": verdict, "accept_rate": 0.70 if verdict == "PASS" else 0.2, "draft_n": 2000,
                               "draft_accepted": 1400, "median_ratio": 1.3, "identical_text": 7, "target_layers": [37, 38, 39]})
            B = argparse.Namespace(gates=str(G), release=str(rel), mmproj=str(mm), drafter=str(dr))
            g = gguf_card(B)
            if dump:
                Path(dump, f"gguf_selftest_draft{verdict}.md").write_text(g)
            assert "{{" not in g and ("**0.700**" in g if verdict == "PASS" else "not included" in g), verdict
            assert "--chat-template-file" not in g and "X-00001-of-00002.gguf" in g and "v41-1214-u312" in g
            assert "7 of 7 identical" in g and "`bc4eaf039030`" in g and "stop type `eos`" in g, g[:300]
        J("g_kl.json", {"verdict": "FAIL", "kl32": 0.9, "top1": 0.6, "tokens": 1, "rows": 16})
        try:
            thor_card(A)
            raise AssertionError("a FAIL gate must stop the card")
        except CardError:
            pass
        (G / "g_gguf.json").unlink()
        try:
            gguf_card(B)
            raise AssertionError("a missing gate must stop the card")
        except CardError:
            pass
    print("make_cards selftest PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("thor"); p.add_argument("--gates", required=True); p.add_argument("--stage", required=True)
    p.add_argument("--corpus-summary", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("gguf"); p.add_argument("--gates", required=True); p.add_argument("--release", required=True)
    p.add_argument("--mmproj", required=True); p.add_argument("--drafter"); p.add_argument("--out", required=True)
    sp.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    card = thor_card(a) if a.cmd == "thor" else gguf_card(a)
    tmp = Path(a.out + ".tmp")
    tmp.write_text(card)
    os.replace(tmp, a.out)
    print(f"make_cards: wrote {a.out} ({len(card):,} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
