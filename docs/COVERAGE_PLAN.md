# Queue item a: knowledge-coverage check (DRAFT, not a gate)

Written 2026-12-03 22:40 by the headless supervisor (tick 123), as CPU-free prep while lever 2's A/B holds the GPU.
**No gate is registered here.** The thresholds below are proposals. They are registered in SPRINT_LOG before the
teacher pass that produces the data. This check is section 3 of `docs/EVAL_PROTOCOL.md` for U312.

## Question

Did the 72 experts per layer that U312 drops (312 of 384 kept) carry a subject that the kept experts do not cover?
Owner priority (12-03 13:45): a slightly fuzzier answer beats a model that has lost a subject.

## Method (owner method note 12-03 13:59)

1. **Router mass from the base model itself.** A teacher pass of the unpruned base over a subdomain panel. Per token
   and per layer, record the share of the base's top-k routing weight that lands on U312's dropped set (keep-set from
   the build's `keepset.json`: n_keep 312 per layer, sha256 prefix 3c866f2d71b5af76 for KU312 and 2a alike; assert at
   run time). Aggregate **online** into
   per-row sums per layer. The full router logits are not stored, so disk stays small.
2. **Teacher logits for kl32.** The same pass banks teacher top-32 logprobs (the s5_g3 format, ~256 B/token *(est.)*).
   U312 then scores the panel with `s5_g3.py kl` (engine, GPTQ overlay), as in S10 L1.
3. **Answer-keyed anchor (EVAL_PROTOCOL 3.3):** MMLU-Pro and a Global-MMLU subset, paired against the base. This
   belongs to the protocol's frontier block, not this teacher pass.

## Panel sources (live card licences checked 2026-12-03 via the HF API; pin these revisions at fetch)

| source | revision | licence | gives |
|---|---|---|---|
| EssentialAI/essential-web-v1.0 | ce4eccc7e9 | ODC-By | web text with Free Decimal Correspondence (Dewey-like) topic labels: sciences, law, medicine, humanities, arts, trades |
| codeparrot/github-code-clean | c48d40f9e7 | Apache-2.0 (dataset); per-file `license` field, keep MIT/Apache/BSD only | ~30 programming languages incl. Rust, Haskell, Verilog, VHDL, Julia, Fortran, assembly |
| HuggingFaceFW/fineweb-2 | as S1 (af9c13333e) | ODC-By | languages beyond S1's 20 (low-resource scripts) |
| TIGER-Lab/MMLU-Pro | b189ec765a | MIT | anchor only (eval set; never calibration) |
| CohereLabs/Global-MMLU | 0e619dbeb3 | Apache-2.0 | anchor only |

**Probe (tick 124, 2026-12-03 23:45, measured, metadata only: `ops/coverage/probe_sources.py`, out
`$W/coverage/probe.json`):** all 5 pinned revisions resolve, none gated, live licences as tabled. essential-web:
99,998 parquet under 40 `data/crawl=CC-MAIN-*` dirs, ~230-260 MiB/file, 8-9 row groups of ~45 MiB uncompressed;
topic label = `eai_taxonomy.free_decimal_correspondence.primary.code` (+ labels). github-code-clean: 880 files
~340 MiB, 13 row groups of ~85 MiB, columns `code, repo_name, path, language, license, size` (languages are mixed
within files, so rare languages need many row groups, filtered by column projection). fineweb-2: 5,103 dirs
(`data/<lang_Script>/{train,test}`). MMLU-Pro test 12,032 rows (`category`); Global-MMLU 42 language dirs.
Fetch sizing therefore: read single row groups with column projection (text + label only), not whole files.

Still to do at fetch time: confirm the FDC label values and the per-file licence values in the downloaded parquet
(run python `-I` over the downloads, each source in its own directory), and drop any row whose text overlaps an S10
L1/L1b/L2 row or the S1 calibration corpus (hash stratum assert, as in `ops/s1/build_corpus.py`).

## Panel shape *(proposal)*

- **~200 subdomains:** ~120 FDC level-2/3 classes with at least 20 documents, ~35 programming languages, ~30
  natural languages (the S1 20 plus ~10 lower-resource), and ~15 named owner subjects (Rust, Verilog, Haskell, law,
  medicine, chemistry, ...) that must appear even if FDC under-samples them.
- **~2,000 tokens per subdomain, at least 4 documents** (so a per-subdomain CI exists): ~0.4M tokens in total.
- Build with `ops/s1/build_corpus.py`-style determinism; every row held out.

## Cost and disk *(estimates)*

- Teacher pass: ~0.4M tokens. The L1b teacher pass took ~11 chunks for its panel; this is a few teacher passes,
  ~10 h of GPU *(est.)*. Only after lever 2's report and only in a GPU gap (one GPU job at a time).
- Disk: top-32 logprobs ~0.1 GB, router-mass sums < 0.1 GB. The cost is the teacher's working stream: size the chunks
  to the 60 GiB floor (NVMe is ~61 GiB free), or first free consumer-checked project scratch.
- U312 scoring: ~0.4M tokens at L1 speed (~480 s per ~7k-token row) ≈ 8 h *(est.)*.

## Draft gate *(to be fixed at registration, before data)*

A subdomain is **flagged** if either holds:
1. **Router dependence:** its pooled dropped-set mass is above Q3 + 3·IQR of the subdomain distribution, **and**
   above 2× the panel median (so a tight distribution does not flag noise);
2. **Fidelity:** its U312 kl32 is above Q3 + 3·IQR of the subdomain kl32 distribution, with the row-bootstrap 95% CI
   lower bound also above Q3 + 1.5·IQR.

**Outcome rule:** no flagged subdomain → card states "no subdomain is an outlier" with the table. Any flagged
subdomain → named on the card; it becomes the target set for queue item b (cold tier: which dropped experts to pull
from NVMe first) and for an expert-upgrade arm. The result is reported either way.

## Open design points

- Hash-based held-out rule vs the S1 strata: reuse `sha1(source:id) % 10 == 0` so no panel row can be in calibration.
- Whether to record the router-mass share for the *2a* keep-set too: same keep-set as KU312 (2a changes quant levels,
  not which experts are kept), so one measurement serves both.

## Fetch result (tick 125, 2026-12-04 10:25, measured; `ops/coverage/fetch.py`, manifest `$W/coverage/dl/fetch_manifest.json`, 193 MB)

- essential_web: 12 row groups from 12 crawl dirs (CC-MAIN-2013-20 .. 2017-22), 116,227 docs; FDC level-1 has 10
  classes (+8 empty); 465 three-digit codes, **234 with >= 20 docs** (enough for the ~120-class panel). Skew: Arts
  and Technology dominate; Philosophy (703) and Philology (1,024) are the thin level-1 classes.
- github-code-clean: **30 languages, and Verilog/VHDL are NOT among them** (Assembly, FORTRAN, Haskell, Julia, Rust
  are). 40 permissive-licence files per language (MIT/Apache/BSD/ISC, asserted per row), but all 1,200 picks came
  from the first 2 parquet files scanned, so repo diversity is low: the panel builder must cap rows per repo_name,
  and re-picking with a per-file cap is cheap (pass 1 is ~36 s per file). HDL needs a separate permissive source
  (open item; the owner named Verilog).
- fineweb-2: 16 extra languages, 200 docs each (swh, amh, tam, tel, mya, khm, kat, hye, sin, yor, npi, ell, guj, zul,
  uzn, kaz).

## HDL source (tick 126, 2026-12-04 11:11, measured; `ops/coverage/fetch_hdl.py`, `$W/coverage/dl/hdl/`)

- Verilog: `shailja/Verilog_GitHub` @ 15420106f9 (card licence MIT, raw BigQuery-GitHub files, no per-file licence
  field). Ranged read of the first 48 MiB of the 1.9 GB CSV only. 200 candidates (1.5k-40k chars, whitespace-normalised
  sha1 dedupe), median 5,162 chars.
- VHDL: `rtl-llm/vhdl_github_deduplicated` @ fb00f50689 (card licence MIT; VHDL->Verilog pairs, VHDL taken from the
  prompt body, rows containing `entity`). 200 candidates, median 3,724 chars.
- **Licence handling:** no per-file licence, so HDL panel text is LOCAL-ONLY (measurement). Any published coverage
  table gives the source + row id + sha1 for these rows, never the text.
- Panel builder must still cap per source repo where a repo id exists (github-code) and sample from these candidates.

## Panel build (tick 127, 2026-12-04 12:15, measured; `ops/coverage/build_panel.py`, report `$W/coverage/panel_report.json`)

- **135 subdomains, 618 docs, 41 rows, 320,410 tokens**, 0 thin (every subdomain >= 2,048 tokens and >= 4 docs):
  67 FDC divisions (two-digit; the 25 divisions with < 20 candidate docs are skipped and listed in the report), 30
  github-code languages, 2 HDL (Verilog, VHDL), 36 fineweb-2 languages (16 coverage + 20 S1). Smaller than the ~200
  / ~0.4M proposal: FDC divisions instead of three-digit codes, so every class keeps >= 20 candidates.
- Owner-named subjects present: Rust, Haskell, Verilog, VHDL (code/hdl), Law fdc:34, Medicine fdc:61, Chemistry fdc:54
  (+ chemical engineering fdc:66).
- Docs: sha1(source:id) order, cut to <= 640 tokens (BOS included), >= 128 tokens; github-code <= 1 doc per repo.
- Exclusion: 3,008 (source, id) pairs from all 35 existing corpus rows.jsonl under $W (S1 calibration + held-out
  panels, the A192 corpus, the domain corpora); 270 fineweb-2 S1-language docs skipped as already used.
- Packing: whole docs, interleaved by hash, rows <= 8,192 tokens; chunks `$W/coverage/corpus_cov_{a,b,c,d}` (87,283 /
  86,258 / 86,202 / 60,667 tokens; s03 format, every row held out, bucket "general"; per-doc `subdomain`, `family`,
  `label`, text sha1). Per-token subdomain = doc order inside a row.
- HDL rows are LOCAL-ONLY (see above); essential-web and fineweb-2 ODC-By; github-code per-file permissive.
- Still to do before data: the teacher-pass script that keeps the full routing (per-subdomain mass on the dropped set)
  and the flag-rule registration in SPRINT_LOG. GPU only after the lever 2 report.

## Gate (REGISTERED 2026-12-04 12:18 in SPRINT_LOG, before any data)

The draft gate above is superseded by the registered rule in SPRINT_LOG 2026-12-04 12:18 (definitions of m_s and k_s,
doc-level bootstrap, pooled quartiles, VOID handling).
