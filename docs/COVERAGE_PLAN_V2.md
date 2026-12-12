# Coverage panel v2: toward breadth saturation (owner question 12-07)

Owner question (12-07): "are we sufficiently probing for all or as much of the subdomains of humanity as possible?"
Short answer for panel v1: **no**. v1 (docs/COVERAGE_PLAN.md, docs/COVERAGE_RESULT.md) has 135 populated subdomains
(160 listed; 25 FDC divisions had no docs), 320k tokens. It is missing whole FDC divisions, lumps each field into one
two-digit class, has 30 code languages and 36 natural languages, and has no capability or format strata. v2 adds
breadth on every axis below, keeps v1's per-subdomain design so the two panels merge, and gives a measured GPU budget.

Written 2026-12-07 by the coverage-v2 builder. Registration: docs/SPRINT_LOG.md "Coverage panel v2", entered before
any v2 teacher data. Code: ops/coverage/v2_fetch.py, v2_build.py, v2_report.py, v2_teacher.sh, v2_pass_gpu.sh,
v2_score.sh. [X] marks an estimate; every other number is measured, and its source is cited.

**Built 2026-12-07 16:25 (measured):** 765 subdomains listed, **764 with docs** (code:coq has 0: no permissive Coq row
in either commitpack sample), **3,714 docs, 246 rows, 1,901,089 tokens**, 8 chunks cov_2a..cov_2h (cov_2a + cov_2b
= the core pair, one doc per subdomain, 409,672 tokens). 10 subdomains are `thin` (< 4 docs or < target):
doctype:22, doctype:25, fdc3:051, fdc3:383, fdc3:755, code:apl, code:coq, code:matlab, code:octave, fmt:graphql.
**Frozen manifest** $W/coverage/v2/panel_manifest.json, sha256
`8114b7aa0726b3011dc574adccb79fd1ccca4be985408957c99b344eec78f55c`. Fetch manifest (all source revisions + file
sha256s) on the Seagate: v41_cov2/dl/fetch_manifest.json, sha256 27db5b07bd335aa3.... v1 + v2 together:
**899 populated subdomains, 2.22M tokens.**

## Taxonomy (what v2 adds, counts per family)

| family | subdomains (populated) | docs | tokens | source |
|---|---:|---:|---:|---|
| essential_web_fdc3 (FDC level 3, >= 20 scanned docs) | 498 (498) | 2,378 | 1,155,499 | essential-web v1.0 |
| essential_web_fdc (v1-missing division with no qualifying 3-digit class: fdc:11) | 1 (1) | 6 | 2,425 | essential-web |
| essential_web_doctype (document_type_v2, >= 20 docs) | 25 (25) | 113 | 55,778 | essential-web |
| commitpack_code (programming languages) | 76 (75) | 457 | 168,985 | commitpackft / commitpack |
| format (data / markup formats) | 16 (16) | 115 | 34,701 | commitpackft |
| hdl (SystemVerilog, Bluespec) | 2 (2) | 8 | 4,545 | commitpack(ft) |
| fw2 (natural languages) | 116 (116) | 489 | 279,472 | fineweb-2 |
| pile (genres) | 18 (18) | 73 | 45,020 | common-pile v0.1 |
| long (books, papers; 8k-token docs) | 2 (2) | 8 | 64,512 | common-pile gutenberg / arxiv |
| proof (natural-language proofs) | 1 (1) | 4 | 4,096 | common-pile arxiv |
| instruct (task prompts, DPI) | 1 (1) | 9 | 4,102 | common-pile DPI |
| dialog (oasst2 en, oasst2 non-en, aya) | 3 (3) | 30 | 12,985 | OASST2, aya (stratum 0) |
| tool (DSML chat, DSML thinking, SWE agent) | 3 (3) | 12 | 58,217 | S1 sources, stratum 0 |
| music (ABC, LilyPond) | 2 (2) | 8 | 6,656 | irishman, commitpack |
| chem (SMILES) | 1 (1) | 4 | 4,096 | PubChem |
| **total v2** | **765 (764)** | **3,714** | **1,901,089** | |
| v1 (for comparison) | 160 (135) | 618 | 320,410 | |

Build notes (all measured): code languages thin in commitpackft were topped up from bigcode/commitpack (4 files x 6
windows, permissive rows only, de-duplicated against commitpackft by commit, repo and whitespace-stripped text; 66
duplicates refused). The common-pile DPI rows carry an empty `response` in every sampled doc, so `instruct:dpi` is the
task prompt as plain text, not an instruction/response pair. One doc belongs to one subdomain: document types pick
first, then FDC-3, then the rest (a doctype class holds ~1M docs, so the FDC-3 class loses at most a few of its 12
candidates). The USPTO parquet holds one 11 GB row group; it is read page by page (123 MB RSS measured).

**How the families were chosen (deterministic, written before the build):**

- **FDC level 3 (essential-web, ODC-By).** Pass 1 scanned 100 parquet files from 39 Common Crawl snapshots, all
  row groups of each: **8,344,509 docs**. They span CC-MAIN-2013-20..2017-43 only: the file pick did not reach later crawls, so web text after 2017 is under-sampled (a known limit, listed below). For each doc it read the id, the FDC primary code and the document-type code
  (column projection; ~26 KB per row group). Per class, the 12 smallest sha1("essential_web:"+id) docs were kept as
  candidates. Pass 2 read text only for the 869 row groups holding candidates. **Enumeration (measured):** 620
  three-digit FDC codes occur at all. Of those, 550 have >= 4 docs, 529 >= 8, 498 >= 20, 464 >= 50, 421 >= 100, 258
  >= 1,000 and 103 >= 10,000. Divisions 04, 08, 09 and 14 have 0 docs at any depth in 8.3M docs. These are
  unassigned or near-unused in the scheme, so they are reported as **absent from the source, not skipped**. v2 uses
  every 3-digit class with >= 20 scanned docs (498 classes; v1's FDC_MIN_DOCS threshold). A v1-missing division gets a
  two-digit `fdc:NN` subdomain only if none of its three-digit classes qualifies (so no doc counts twice). The FDC
  division view (v1 fdc:NN + every v2 fdc3 under it) is a roll-up in the report.
- **Document types (essential-web document_type_v2).** These are format and genre strata from the same scan: product
  page, Q&A forum, legal notice, audio transcript, structured data, tutorial, creative writing, and others. Every type
  with >= 20 docs is included (25 of 27).
- **Code.** bigcode/commitpackft (277 languages), plus bigcode/commitpack for COBOL, Prolog, MATLAB, Octave and Coq,
  which exist only there. Only rows whose per-row `license` is permissive are used (MIT, Apache-2.0, BSD-2/3, ISC,
  Unlicense, CC0, 0BSD, zlib, BSL-1.0; rows under AGPL, GPL and others were seen and are refused). At most 1 doc per
  repo; 6 byte-range windows per file, so the files are spread. The selection is the owner-named gaps plus the
  major paradigms. Proof assistants (Coq, Lean, Isabelle, Agda, Idris), functional (OCaml, F#, Elixir, Erlang,
  Clojure, Racket, ...), scientific (R, MATLAB, Octave, Mathematica, Julia is in v1, Stata, SAS, ...), GPU (CUDA,
  OpenCL, GLSL, HLSL, Metal), smart contracts (Solidity), legacy (COBOL, Ada, Pascal, Forth, APL), games (GDScript,
  UnrealScript), CAD/CNC (OpenSCAD, G-code). v1's 30 github-code languages are not repeated.
- **Formats (`fmt:`).** JSON, YAML, TOML, XML, CSV, INI, GraphQL, protobuf, Thrift, Turtle, reStructuredText,
  AsciiDoc, Org, groff, Graphviz, SVG.
- **HDL.** SystemVerilog and Bluespec (commitpack, per-row permissive licence: publishable, unlike v1's local-only
  Verilog/VHDL).
- **Natural languages (fineweb-2, ODC-By): 116 new, 152 in total with v1's 36.** Rules: (1) every non-`und` script
  with a fineweb-2 language gets at least one language. That adds Malayalam, Kannada, Gurmukhi, Odia, Lao, Tibetan,
  Thaana, Canadian syllabics (Inuktitut), Syriac, Coptic, Tifinagh, Ol Chiki (Santali), N'Ko and Cherokee. (2) A
  second language in scripts shared by distinct languages: Cantonese, Yiddish, Ancient Greek, Western Armenian,
  Tigrinya, Dzongkha, Shan, Assamese, Marathi, Sanskrit, Maithili, Urdu, Pashto, Moroccan and Egyptian Arabic,
  Sorani, Sindhi, Uyghur, South Azerbaijani. (3) Cyrillic and Latin by family coverage: Slavic, Germanic, Romance,
  Celtic, Baltic, Uralic, Turkic, Mongolic, Iranian, Basque, Albanian, Maltese, Latin, Esperanto. (4) Niger-Congo,
  Afro-Asiatic and Nilo-Saharan-region languages (Hausa, Igbo, Somali, Kinyarwanda, Lingala, Wolof, Oromo, Tswana,
  Xhosa, Sotho, Chichewa, Malagasy, Bambara, Ewe, Twi, Luganda, Kirundi, Fulfulde). (5) Austronesian and Pacific
  (Filipino, Cebuano, Javanese, Sundanese, Malay, Ilocano, Waray, Samoan, Maori, Hawaiian, Fijian, Tongan). (6)
  Indigenous American (Quechua, Guarani, Aymara, Haitian Creole, K'iche', Yucatec Maya, Nahuatl). The first test-split
  file of each is used (train if there is none); row group 0, 192 rows, id + text only.
- **Common Pile genres (`pile:`; common-pile v0.1, per-doc licence).** US case law, federal regulations, patents,
  PubMed Central full text, arXiv papers, YouTube CC-BY speech transcripts, Ubuntu IRC chat, UK Hansard (parliament),
  US GPO publications, Project Gutenberg, pre-1929 books, Library of Congress books, open-access books (DOAB), OER
  textbooks, recipes, CC-BY news, the Biodiversity Heritage Library, and Python PEPs.
- **Capability strata (4,096 tokens target, docs up to 1,024 or 2,048 tokens):**
  - `dialog:oasst2_en` and `dialog:oasst2_xx`: multi-turn human dialog, >= 2 assistant turns, rank-0 path, rendered
    in the V4.1 chat format.
  - `instruct:dpi`: task prompts (instructions + input) from the Data Provenance Initiative subset, licence per
    doc, max 2 per source dataset. common-pile ships no response.
  - `tool:dsml` / `tool:dsml_think`: DSML tool-call transcripts in chat mode and in thinking mode. The second holds
    the reasoning traces of DeepSeek-V3.2-class generators in this model's format.
  - `agent:swe`: OpenHands SWE sessions.
  - `multi:aya`: human-written non-English instruction pairs.
  - `proof:nl`: arXiv text from the first proof onward.
  - `chem:smiles`: PubChem name: SMILES lists, CC0. The rendering is stated: lists of real records, not prose.
  - `music:abc` (ABC tunes) and `music:lilypond`.
  - `long:books` and `long:papers`: 4 docs of up to 8,064 tokens each, one doc per row. This is the long-context
    stratum; v1 had no doc past 640 tokens.
  - The S1-source strata (tool, agent, aya) use only hash stratum 0 (`build_corpus.h10 == 0`), which S1 calibration
    never draws from. This is asserted per doc.

## Held-out guarantee and determinism

- Exclusion set: every (source, id) in **any** rows.jsonl under $W. That covers S1 calibration and held-out panels,
  the A192/domain corpora, lever-3 `l3op`, gate-0 `g0old` and the v1 coverage panel. After selection the build
  asserts that no v2 doc is in that set, that no v2 doc text sha1 equals a v1 panel doc, and that no doc is in two
  subdomains.
- Tool and agent docs from S1 sources must have `h10(source, id) == 0` (asserted per doc).
- Order: candidates per subdomain in sha1(source:id) order. Docs start with their own BOS (asserted), are cut to the
  family cap, and are taken until >= target tokens AND >= 4 docs (else marked `thin`).
- **Core-first packing:** the rank-0 doc of every subdomain is packed first and a chunk boundary is forced after it.
  The core chunks therefore hold one doc per subdomain: a cheap subset for any arm that cannot afford the full
  panel. Ranks 1+ follow. Rows are <= 8,192 tokens, long docs included (one 8,064-token doc per row).
- Every source is pinned by revision (v2_fetch.SOURCES; the full sha is in dl/fetch_manifest.json). All are
  ungated (asserted). Downloads were read with `python -I` under MemoryMax=6G with CUDA_VISIBLE_DEVICES=. Each source
  is in its own directory on the **Seagate** (`v41_cov2/dl`), because the NVMe was at its 60 GiB floor (58 GiB free
  after the GGUF convert). The chunk corpora (tens of MB) live in $W/coverage/corpus_cov_2*.
- Frozen manifest: $W/coverage/v2/panel_manifest.json = chunk tags + token sha256 + every doc's (chunk, row,
  subdomain, source, id, text sha1, tokens). Its sha256 is registered, and v2_teacher.sh refuses any other.

## Licence decisions (HF API, 2026-12-07)

| source | decision | why |
|---|---|---|
| bigcode/the-stack, the-stack-dedup, the-stack-v2(-dedup), starcoderdata, the-stack-smol | **excluded** | gated (`auto`) behind the BigCode terms of use (deletion-request and per-file licence obligations we cannot track for a panel); v2 content sits on Software Heritage S3, not HF |
| bigcode/the-stack-smol-xl | **excluded** | ungated, no card licence, but derived from The Stack: using it would bypass the gate's terms |
| codeparrot/github-code (non-clean) | not used | licence `other`, same 30 languages as v1's github-code-clean |
| bigcode/commitpackft @fc56fe33c0, bigcode/commitpack @5eee2c845b | **used** | MIT dataset, ungated; per-row `license` field; permissive rows only (AGPL/GPL rows seen and refused) |
| HuggingFaceFW/fineweb-2 @af9c13333e, EssentialAI/essential-web-v1.0 @ce4eccc7e9 | used | ODC-By (as v1) |
| common-pile/* (18 genre sets + DPI) | **used, per doc** | allowlist: public domain, CC0, CC-BY (any version), MIT, Apache, BSD, Open Parliament / Open Government Licence; anything share-alike, non-commercial or no-derivatives is refused per doc |
| common-pile/wikimedia, stackexchange, public_domain_review | **excluded** | CC-BY-SA (share-alike) |
| common-pile/cccc, peS2o, github_archive | **excluded** | per-doc licence null or empty in the sampled docs |
| OpenAssistant/oasst2 @179dd21fc5 | used | Apache-2.0 (validation split) |
| databricks-dolly (CC-BY-SA), HuggingFaceH4/no_robots (CC-BY-NC), lmsys-chat-1m (gated) | excluded | share-alike / non-commercial / gated |
| sander-wood/irishman @30902e69ca | used | MIT (traditional tunes) |
| barkingpuppy/pubchem-cid-smiles-title-inchikey-28M @70450b8b52 | used | CC0 (PubChem is public domain) |
| ChEMBL-derived SMILES sets | excluded | CC-BY-SA |
| S1 sources (nemo*, swe_rebench, aya) | used at stratum 0 | licences as S1 (CC-BY-4.0 / Apache-2.0), generators as recorded in S1 |

Publication: per-doc licences allow publishing the subdomain table. A published table gives source + id + sha1, never
text. The S1 tool rows were generated by third-party models, and the card says so.

## Budget (measured basis, formula, proposal)

**Teacher pass (the s03 layer-streamed pass, per chunk).** Measured: 22 gpuq receipts of s1 passes
(ops/logs/gpuq/receipts.tsv) with their corpus token counts. Least squares over the 19 comparable recent passes
(cov_a..d, l1b_a..k, full_b..e):

  **T_teacher(N tokens, n chunks) = F * n + b * N, with F = 4,716 s per chunk and b = 21.9 ms per token**
  (max |residual| 395 s).

Other subsets: cov + l1b only gives F 5,474 s, b 12.9 ms; all 22 passes (incl. the older full_a, dsml50k, l3op) give
F 4,481 s, b 24.6 ms. The fixed term is real and large. In v1 cov_a, layer 0 took 167 s, of which the rows took
about 35 s. The rest is process start + the layer shard load, about 115 s/layer x 40 (log ops/logs/s1/pass_cov_a.log).
v1's 87k-token chunks therefore spent about 65% of their time on overhead: v1 cost 27,119 gpuq s (7.5 h) for 320k
tokens. **Bigger chunks are the main lever.** They are bounded by NVMe: 62 KB/token of working set must leave
>= 60 GiB free. v2 uses 270k-token chunks (~15.5 GiB working set each). From the 12-07 incident rule, the Engram hash
and gather units now run inside the same gpuq job. In v1 they took ~3.5 min per chunk outside the lane, so v2 adds
~5 min per chunk [X].

**k scoring (engine kl32 of U312g, s5_g3).** Measured on v1 (SPRINT_LOG 12-06 03:50): cov_a 5,121 s / 87,283 tokens,
cov_b 5,176 / 86,258, cov_c 5,104 / 86,202, cov_d 3,568 / 60,667, i.e. **S(N) = 0.059 s x N**. There is no chunk
term, because the engine loads once per row. Every v2 row is <= 8,192 tokens, the same regime as v1.

**v2 numbers.** N = 1,901,089 tokens in n = 8 chunks.

| item | formula | estimate [X] |
|---|---|---|
| teacher, central fit | 8 x 4,716 + 0.0219 x 1,901,089 = 79,362 s | **22.0 GPU-h** |
| teacher, band (cov+l1b fit .. all-22 fit) | 68,316 .. 82,615 s | 19.0 .. 22.9 GPU-h |
| + Engram hash/gather now inside the lane | ~5 min x 8 | +0.7 GPU-h |
| **teacher total** | | **19.6 .. 23.6 GPU-h (cap 24)** |
| pilot (cov_2a, 265,540 tokens) | 4,716 + 0.0219 x 265,540 | 2.9 GPU-h |
| k scoring, all chunks (U312g) | 0.059 x 1,901,089 | **31.2 GPU-h** (separate job, not queued) |
| k scoring, core pair only (cov_2a + cov_2b) | 0.059 x 409,672 | 6.7 GPU-h |
| disk per chunk (s03 working set) | 62 KB x ~268k tokens | ~15.5 GiB: NVMe must have **>= 76 GiB free** at each chunk start (63 GiB at build time) |

The teacher runs inside the brief's 12-24 GPU-h window. Sizing used to get there: long docs are capped at 8,064
tokens (one row of <= 8,192, the measured scoring regime; 16k rows are unmeasured), and chunks are 270k tokens (8
chunks instead of 9: about -1.3 h of fixed cost). Scoring every chunk costs more than the teacher. The cheap
registered option is the core pair (6.7 h: one doc for each of the 764 subdomains). That gives no per-subdomain CI,
but a full map at the family level.

**Pilot first (inside the queued driver, ops/coverage/v2_teacher.sh):** the first chunk (cov_2a, core) is run and
timed. Its gpuq seconds calibrate the fixed term (F_pilot = t - b x tokens). The driver writes
$W/coverage/v2/pilot.json with the extrapolation for the remaining chunks. If pilot + extrapolation exceeds 24 GPU-h,
it STOPs (rc 3) for a decision; nothing is dropped. Relaunch with `V2_TEACHER_CAP_H=<h>` to continue.

## Metrics and role (registered in SPRINT_LOG before data)

- m_s per subdomain for the U312 keep-set (sha 3c866f2d...; registered metric) and for the ISTA Coder keep-set
  (reported). v1's definition exactly (report.py dropped_mass): CPU only, right after the teacher pass.
- k_s for U312g (v1 definition: s5_g3 kl, doc bootstrap 10,000 draws, seed 0). This needs the scoring pass
  (v2_score.sh). It is queued separately, because it costs more GPU than the teacher.
- Flags: v1's fence rule verbatim, with quartiles pooled over the MERGED v1+v2 scored subdomains (primary); v2-only
  fences are reported.
- Role: (a) the coverage map on the v1.1 release card; (b) an additional panel for Gate 0 and H2H-COV, only for runs
  that have not started when v2 is ready, under the amendment's rules (their registered decision panels are
  unchanged).

## What is still NOT covered, and why

- **Vision.** DeepSeek-V4.1-Flash-1017 has a vision tower (config `vision_config`, deepseek_v41_vision; ViT +
  aligner, BF16). U312 keeps it unchanged (docs/U312_ARCHITECTURE.md: "Vision | ViT + aligner, BF16 | RAM,
  unchanged"). But image tokens are routed through the **pruned** MoE experts. Neither panel has an image row, so
  the dropped-expert mass on image tokens is unmeasured. s03 has a vision path ("embed (+ ViT/aligner for vision
  rows)"). Three things are missing: a licence-clean image+text set (e.g. public-domain images with captions), a
  check that s5_g3's engine scoring takes image rows, and the GLM lesson that media sources silently yield zero
  images (probe the yield at runtime). This is a v3 stratum; it is not in v2.
- **Speech / audio.** The model has no audio tower. Speech is probed only as text (pile:speech_transcripts, YouTube
  CC-BY), which says nothing about acoustics.
- **The model's own reasoning traces.** v2 has thinking-mode DSML traces from third-party generators, not U312g's or
  the teacher's own outputs. The on-policy U312g generations ($W/lever3/onpolicy) trained lever 3, so they are not
  held out. The S10 eval outputs are eval items: using them as a coverage stratum would put eval prompts into a set
  that later levers target. A clean on-policy stratum needs a generation job on fresh prompts (~25 tok/s, so ~1 h
  per 90k tokens [X]) before its teacher pass. The teacher's own traces would need generation with the unpruned
  model, which is not practical layer-streamed on Thor.
- **Proprietary or closed domains.** Commercial codebases, internal enterprise docs, paywalled journals and
  medical/legal records under privacy law have no licence-clean source.
- **Languages.** 152 of fineweb-2's ~1,900 languages. Scripts with only `und` (unidentified) text (Mongolian script,
  Braille, Newa, Balinese, ...) are not covered. Several included low-resource languages (Cherokee 0.1 MB, N'Ko,
  Santali, Coptic, Tifinagh) may come out `thin` (< 4 docs >= 600 chars); the report marks them, never drops them.
- **Code.** Chisel and SpinalHDL (Scala-embedded HDLs: no language label in any clean source), Mojo, Carbon, and
  languages that exist only in The Stack. Kotlin, Swift and others come from commit snapshots, not repo-random
  files.
- **Recent web.** The essential-web scan covers crawls 2013-20..2017-43 only, so topics that are new since 2018 (e.g. LLM
  tooling, recent events) are reached only through fineweb-2, code and common-pile.
- **FDC classes below 20 scanned docs** (122 of 620 occur, but too rarely in 8.3M docs) and the absent divisions
  04/08/09/14.
- **Thin samples remain.** v2 keeps v1's ~2k tokens and >= 4 docs per subdomain (4k for the capability strata).
  Per-subdomain k CIs stay wide; family and division roll-ups carry the weight. A v1 top-up (4 more docs for each
  of the 135 v1 subdomains, ~270k tokens, ~3.3 GPU-h teacher + 4.4 h scoring [X]) is a separate option, not built.
- **Mixed or code-switched text, long contexts (> 8k: v2's long stratum stops at one 8k row), multi-image, and adversarial / jailbreak text** are not
  probed.
