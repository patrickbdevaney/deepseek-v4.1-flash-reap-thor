# ops/eval: E-phase evaluation harness for the domain-REAP masks

This harness implements phases **E / E3** of `docs/domain/PLAN.md` and the "mask-optimality gates" (item 4: rank
candidates on function, not proxies; the winner has the best domain task score subject to general kl32
≤ A192 + 0.10 and no regression on IFEval or tool-call parse rate).

The harness is CPU code. It never starts a model server or a GPU job. You start the server, then point the
driver at its URL.

```
ops/eval/
  run.py           driver: list | fetch | dry-run | run | rescore | compare
  common.py        server client, identity assertions, pinned GenConfig, memory guard, results writer
  verify.py        answer extraction, Math-Verify/SymPy, sandboxed exec, CVSS 3.1, stdout matching
  suites/          one class per suite: qa.py, mathsci.py, code.py, hw.py, structured.py, guards.py
  agent_loop.py    minimal bash/read/edit agent over OpenAI tool calls (LeverReplay)
  leverreplay.py   private repo-replay benchmark: extract | run | verify | similarity
```

Data goes to `$V41_WORK/eval_data/<suite>/` and results to `$V41_WORK/eval_results/<tag>/<suite>.jsonl`. Neither
path is referenced by any corpus spec.

## Running it

```bash
cd ~/deepseek-v4.1-flash-reap-thor
.venv/bin/python ops/eval/run.py list                      # table + what is missing on this host
.venv/bin/python ops/eval/run.py fetch all                 # small downloads; idempotent
.venv/bin/python ops/eval/run.py dry-run all               # CPU: stub model, gold + wrong answers, 3 items
.venv/bin/python ops/eval/run.py dry-run all --items 0     # every item's gold; writes <suite>/gold_exclude.json

# GPU (server up, started by the operator with --model <mask>@<keepset sha8>); always detached:
setsid nohup .venv/bin/python ops/eval/run.py run bucket:gamedev,guard.ifeval,guard.mmlu_pro,guard.toolcall_parse,guard.toolfmt \
    --url http://127.0.0.1:8000 --expect-model gamedev-c07@3f2a91bc --tag gamedev-c07 \
    > ops/logs/eval_gamedev-c07.log 2>&1 < /dev/null &

.venv/bin/python ops/eval/run.py rescore $V41_WORK/eval_results/<tag>/<suite>.jsonl   # pending items, server DOWN
.venv/bin/python ops/eval/run.py compare <A192.jsonl> <mask.jsonl>                    # paired McNemar
```

`<suite>` accepts a suite name, a comma list, `bucket:<b>` or `all`. Use `--n` to override the default subset
size (`--n 0` runs every item).

### Served identity: asserted three times

This follows memory note *eval-orphaned-server-trap*.
1. At start, `/v1/models` must be exactly `[--expect-model]`. `/health` (`model`, `seqmax`, `context_len`) is
   recorded in the header.
2. Every response's `model` field must equal `--expect-model`. The server echoes `g_model_name`, so a
   different process answering aborts the run.
3. At the end, `/v1/models` and `seqmax` must be unchanged.

The server's `--model` name is the only identity the API exposes. **Launch each mask's server with
`--model <mask-name>@<keepset-sha8>`** and pass the same string here; otherwise two masks are
indistinguishable.

### Pinned generation config

This follows memory notes *eval-pin-generation-config* and *eval-seqmax-perturbs-greedy-output*. Each suite
fixes `temperature 0, top_p 1, seed 0, max_tokens, thinking_mode` and, in thinking mode, an explicit
`reasoning_effort` (the server default "high" is never left implicit). The header records the config, the
harness version, the data revision (HF sha or git commit), the sha256 of the item-id list and the memory state.

`compare` refuses to pair files that differ in suite, harness version, generation config, item ids or server
`seqmax`, so pin `--seqmax` across compared servers. Per item, the file records `finish_reason` and completion
tokens, and the summary counts truncations. Read the memory note *eval-fixed-budget-measures-economy* before
treating a truncation-heavy suite as a capability score.

### Results format (JSONL)

- **`header`**: card, generation config, identity, data revision, item-id hash.
- **`item`**: per item. Holds `served_model`, `finish_reason`, usage, `content`, `tool_calls`, the head of the
  reasoning, and `result`:
  - pass: `{pass, score, …}`;
  - not scorable now: `{pass: null, pending: why}`.
- **`summary`**: pass rate with Wilson 95% CI, mean score, pending count and reasons, truncations, mean
  completion tokens, end-of-run identity.

Runs resume: rerunning into the same file skips items already done, but only if the header matches.

### Heavy verifiers and deferred scoring (the Thor memory rule)

A verifier step that may use more than 2 GiB runs only when all three hold: `GPU_WINDOW.lock` is absent,
`pgrep -x v41_server` is empty, and MemAvailable ≥ 40 GiB (`common.heavy_ok()`). While the server is up it never
can, because the server leaves about 5 GiB. Heavy suites (KernelBench GPU timing, Lean/Mathlib, forge) therefore
run their cheap pre-checks at generation time and store `pending`. Run `rescore` after the server stops.

Light verifiers (a Python subprocess, rustc on one file, iverilog) run inline:
- each is capped at 1-3 GiB of address space with `-j1`;
- each is refused below 2.5 GiB of MemAvailable;
- `CUDA_VISIBLE_DEVICES` is cleared for model-written code.

`unshare` is not permitted here, so the sandbox has no network isolation. It is a resource fence (rlimits, temp
cwd, scrubbed env, timeouts), not a security boundary.

## Tier 1: teacher agreement (D2s ranking metric; general kl32 gate)

This tier is **not implemented in ops/eval**. It is a teacher-replay metric, not a served suite. The machinery
already exists:

| piece | where |
|---|---|
| replay of a set of arms (keep-sets, optional `thor` quantized experts) over chosen rows, layer-streamed, crash-safe | `ops/lib/replay.py` (`prepare`, `unit_embed`, `unit_layer`, `unit_head`) |
| per-token kl32 (teacher top-32 support), top-1 agreement, dNLL; per-bucket summaries with row-cluster bootstrap CIs; paired `compare` (d_kl32 CI, McNemar on top-1) | `ops/lib/metrics.py` (`load_arm`, `summarize`, `compare`) |
| reference driver (screen subset → arms → batched GPU units → decide) | `ops/s04_select_arbitrate.py` `arbitrate`/`decide`; `ops/s10_eval.py` adds the `thor` arm (quantized build) |
| A192's general numbers (the +0.10 gate anchor) | `$V41_WORK/s10/.../results.json` (`by_bucket.general.kl32`), `ops/s10_gates.json` |

How E and D2s call it (one GPU process at a time, server DOWN, `orchestrate.run_unit(..., gpu=True, min_avail_gib=100)`):
1. **Rows.** Use the domain corpus `$V41_WORK/dom/corpus*/rows.jsonl` rows with `heldout: true`, grouped by
   `subarea`. Run with `V41_DOM=1 V41_DOM_PASS=<p>` so `replay.s03mod()` resolves that pass's corpus, teacher
   cache and Engram rows.
2. **Arms.** `{"name": "A192", "keep": A192}`, plus one arm per candidate keep-set. For assembled pool masks,
   add `"thor": <POOL384 build>, "keep_sha256": …` (the s10 `thor` arm path).
3. **Per sub-area.** `metrics.summarize` groups by `bucket`. Relabel the bucket column with
   `rows[r]["subarea"]` (about 5 lines in the D2s tool) to get per-sub-area kl32 and top-1.
4. **General gate.** Replay the original corpus's `general` held-out rows (`$V41_WORK/corpus`, s03 teacher)
   for the winner and A192. Pass if the mask's general kl32 ≤ A192 + 0.10.

**BLOCKER found while wiring this.** `ops/dom/run_d1.sh` calls `passes.py retire <p>` straight after each pass,
and `RETIRE` deletes `<pass>/engram`. But `replay.run_engram` reads per-token Engram rows from
`<s03 dir>/engram/L{1,14}_*.npy` at global offsets. So once D1 retires a pass, no teacher replay (D2s ranking,
D2 gate, tier 1 here) can run on that pass's held-out rows. There are two fixes, both cheap:
- (a) keep the Engram rows of the held-out rows (≈10% of tokens, ~2 GB per pass at 12,864 B/token) before
  `retire`;
- (b) rerun the s03 engram unit for held-out rows only, from the Seagate shards.

Decide this before D1 starts.

## Tier 2: per-bucket executable suites

The table shows the default subset `n`, scorable item count, licence, verifier, aarch64 status, `needs`, and
expected GPU minutes. Minutes are estimated at 26 tok/s AR decode × the suite's expected completion tokens per
item, prefill ignored. Every bucket is sized to about 1 GPU-hour or less.

The dry-run column is the 3-item stub run. Every suite also had its full gold set verified (`--items 0`):
reference answers that cannot pass in this environment are listed in `<suite>/gold_exclude.json` and left out
of the subsets.

Config shorthand: T = thinking mode, C = chat mode; the effort is low or high and the number is max_tokens.

| bucket | suite | n / scorable | licence | verifier | config | aarch64 | needs | est. min | dry-run |
|---|---|---|---|---|---|---|---|---|---|
| gamedev | `gamedev.humanevalpack_rust` | 60 / 163 | MIT | `cargo test` of the dataset's test module (rand 0.7 / regex / md5 prebuilt, -j1) | T-high 8k | native | none | 58 | PASS |
| gamedev | LeverReplay (below) | designed | owner, private | repo tests + diff similarity | T-high 8k, 40 steps | native | heavy window for tests | not in the hour | n/a |
| mlsys | `mlsys.kernelbench_l1` | 12 / 100 | MIT | static anti-hack check + compile now; deferred `eval_kernel_against_ref` (5 trials, speedup) | T-high 16k | native | GPU window for scoring (tensors up to GiBs) | 54 | PASS (static path; GPU stage pending by design) |
| chain | `chain.smartbugs_curated` | 50 / 143 | Apache-2.0 | DASP category ∈ annotated set | T-low 3k | native | none | 29 | PASS |
| chain | `chain.soleval` | 18 / 1,113 | MIT | splice function, `forge test` in its repo | T-high 8k | arm64 forge build unverified | **forge 0.2.0 (2024-12-08)**; `fetch chain.soleval --full` (repository.zip 1,012 MiB); solc cache | 29 | BLOCKED (forge) |
| quant | `quant.financereasoning_pot` | 45 / 237 | CC-BY-4.0 data (repo unlicensed) | executes the model's Python, numeric within 1% | T-high 8k | native | none | 58 | PASS |
| cyberdef | `cyberdef.cybermetric` | 60 / 500 | Apache-2.0 (HF) | exact letter | T-low 3k | native | none | 23 | PASS |
| cyberdef | `cyberdef.ctibench_rcm` | 45 / 1,000 | **CC-BY-NC-SA-4.0, eval only** | exact CWE id | T-low 3k | native | none | 20 | PASS |
| cyberdef | `cyberdef.ctibench_vsp` | 30 / 1,000 | **CC-BY-NC-SA-4.0, eval only** | CVSS 3.1 base-score deviation ≤ 0.5 (own calculator) | T-low 3k | native | none | 17 | PASS |
| rtl | `rtl.verilogeval_v2` | 20 / 156 | MIT | iverilog + vvp: 0 mismatches vs RefModule | T-high 8k | native | **apt: iverilog** | 32 | BLOCKED (iverilog) |
| rtl | `rtl.rtllm` | 14 / 50 | MIT | iverilog testbench prints "Your Design Passed" | T-high 8k | native | **apt: iverilog** | 31 | BLOCKED (iverilog) |
| engineering | `engineering.thermoqa` | 20 / 293 | CC-BY-4.0 | per-key numeric vs CoolProp 7.2 (tolerance_pct), categorical keys exact | T-high 8k | native | none | 32 | PASS |
| engineering | `engineering.analogcoder` | 12 / 24 | MIT | PySpice/ngspice: simulate + problem_check for 4 types; other types simulate + I/O nodes | T-high 12k | native | **apt: ngspice libngspice0-dev; pip: PySpice** | 23 | BLOCKED (ngspice, PySpice) |
| quantum | `quantum.qiskit_he_hard` | 36 / 138 | Apache-2.0 (harness) | Python unit test `check(entry_point)` | T-high 8k | native | qiskit, qiskit-aer, qiskit-ibm-runtime, matplotlib (installed in .venv) | 58 | PASS |
| sciences | `sciences.chembench` | 50 / 1,110 | MIT (canary: eval only) | exact letter set / numeric within 1%; no toxicity or preference subsets | T-low 3k | native | none | 29 | PASS |
| sciences | `sciences.ether0` | 20 / 240 | CC-BY-4.0 | RDKit: canonical SMILES / formula / valid completion; no oracle-model or safety items | T-high 8k | native | rdkit (installed) | 32 | PASS |
| browser | `browser.html5lib_tree` | 40 / 1,752 | BSD-3 (WPT) / MIT | exact DOM tree of the WHATWG parse (WPT `html/syntax/parsing/resources/*.dat`, sparse checkout) | T-high 8k | native | none | 39 | PASS |
| browser | LeverReplay manuk (below) | designed | owner, private | repo tests + diff similarity | | native | heavy window | not in the hour | n/a |
| formal | `formal.verina` | 12 / 189 | Apache-2.0 | Lean: code + `#guard` tests compile (pass); spec proof without sorry/axiom (reported) | T-high 16k | Lean aarch64 untested on Thor | **elan + verina's pinned Lean + Mathlib cache (5-8 GB, >1 GiB)**; heavy RAM | 54 | BLOCKED (lean, lake) |
| quanttheory | `quanttheory.financereasoning` | 30 / 1,000 | CC-BY-4.0 data | numeric within 1% (boolean golds by word) | T-low 3k | native | none | 29 | PASS |
| quanttheory | `quanttheory.theoremqa_fin` | 24 / 51 | MIT | numeric within 1% (integer exact); finance-keyword subset | T-low 3k | native | none | 31 | PASS |
| lifesci | `lifesci.medcalc` | 36 / 1,100 | **CC-BY-SA-4.0, eval only** | value inside the dataset's [Lower, Upper]; dates exact | T-low 3k | native | none | 35 | PASS |
| lifesci | `lifesci.medxpertqa` | 40 / 2,450 | MIT | exact letter (10 options) | T-low 3k | native | none | 23 | PASS |
| robotics | `robotics.eai_goal` | 50 / 338 | Apache-2.0 / MIT | goal-atom set exact (pass), atom F1 (score); approximates eai-eval goal interpretation | T-low 4k | native | full 4-module simulator: `pip install eai-eval` (not wired) | 48 | PASS |
| frontier | `frontier.phybench` | 14 / 98 | MIT | Math-Verify symbolic equivalence of the right-hand side | T-low 12k | native | math-verify (installed) | 31 | PASS |
| frontier | `frontier.scienceolympiad` | 14 / 56 | CC0 | Math-Verify; only items whose gold self-verifies (no free text) | T-low 12k | native | math-verify | 27 | PASS |
| math | `math.amo` | 10 / 39 | MIT | Math-Verify (+ normalised string identity) | T-low 12k | native | math-verify | 26 | PASS |
| math | `math.imo_answerbench` | 18 / 400 | CC-BY-4.0 | Math-Verify | T-low 12k | native | math-verify | 35 | PASS |
| swe | `swe.livecodebench_v6` | 12 / 175 | card "cc" (version unspecified): eval only | stdin/stdout + LeetCode functional tests, public + private (safe unpickler), 6 s per test | T-high 16k | native | none | 54 | PASS (synthetic positives; LCB ships no gold) |
| systems | `systems.cirbench_analysis` | 36 / 100 | MIT | CIRBench's own JSON exact match vs golden.json (no LLVM needed) | T-high 8k | native | transform/repair tracks: LLVM 19.1 + Alive2 (~10 GB), not included | 58 | PASS |

Notes on choices (from table C of each `docs/domain/sources/<bucket>.md`):
- **Docker-x86 benchmarks** are out (Rust-SWE-bench, Multi-SWE-bench, EVMbench, SEC-bench, CVDP `cvdp-sim`,
  BixBench, WebArena…).
- **Judge-scored benchmarks** are out (HLE, proof sets, QCoder, ChemArgus).
- **Data-lake / oracle-model items** are out (Biomni, ether0 `sol_eval`/`rxn_forward`).
- **Hazard screen.** ChemBench `toxicity_and_safety` and ether0 `property-cat-safety/*` are excluded.
- **Olympiad maths and physics run at low effort** so 10-18 items fit the hour. Masks are ranked against
  each other at an identical config, so this is fair; use `--n` or a high-effort rerun for absolute numbers.
- **Saturated sets** (HumanEvalPack Rust, VerilogEval v2) are continuity and regression floors, as the
  catalogues say.

## Tier 3: general guards (every mask)

| suite | n | licence | measures | config | est. min |
|---|---|---|---|---|---|
| `guard.ifeval` | 120 / 541 | Apache-2.0 (data + google-research checker, file sha256 recorded) | prompt-level strict (pass); instruction strict/loose recorded | C 4k | 54 |
| `guard.mmlu_pro` | 98 (7 × 14 categories) | MIT | general knowledge, exact letter | T-low 3k | 57 |
| `guard.toolcall_parse` | 24 (12 tasks × chat/thinking) | own | OpenAI tool-call parse rate (`parse_ok`), right tool and args, no DSML leak | C/T-low | 8 |
| `guard.toolfmt` | 8 checks | own | wraps `cuda/tests/anthropic_api_test.py --only toolfmt` (both endpoints × both modes) | | 3 |
| general kl32 | n/a | n/a | tier 1: `general` held-out kl32 ≤ A192 + 0.10 | replay | GPU, server down |

**Winner rule (E3).** Per domain, rank the top 3 assembled candidates by domain-suite score (pass rate, paired
against A192). Then run the guards **in that order and stop at the first candidate that passes** (about 2 GPU-h
of guards per tested mask, so this sequential order saves most of the 54 × 2 h).

A guard counts as not worse when either the pass rate is ≥ A192's, or exact McNemar p ≥ 0.05 with a point
deficit ≤ 2 pp. On the parse rate, the toolfmt checks must all pass.

## LeverReplay (designed, not run)

Repos and tasks:
- **Repos:** `~/repos/other-repo-a`, `~/repos/other-repo-b` (refs/heads/main) and `~/repos/manuk`
  (refs/remotes/origin/main), from `OWNER_HOLDOUT` in `ops/dom/corpus_spec_dom.py`.
- **Tasks:** first-parent, non-merge commits whose author OR committer date is on or after 2026-10-15. That
  is exactly the set `prep.py localrepos` never reads.
- **Task statement:** the commit message, with session/co-author trailers stripped.
- **Start state:** a checkout of the parent commit. This is a `git clone --shared` in
  `$V41_WORK/eval_scratch`, which writes nothing to the owner repos; episodes use a sparse checkout without
  `assets/` and `artifacts/` (the full archipelago tree is 885 MiB).
- **Gold diff:** code files only. `docs/` (journals, ledgers, generated site pages up to 20 MB) is excluded,
  and a diff is capped at 512 KB.

Output is `$V41_WORK/eval_data/leverreplay/<repo>/tasks.jsonl`, plus `gold/<sha>.diff` and `summary.json`
(15 MB, PRIVATE: never published, never calibration or training).

| repo | held-out commits | code / docs / other | touch .rs in a cargo package | **runnable test cmd** (`cargo test -p <crate>` with tests) | runnable and ≤ 2,000 code lines | fail-to-pass capable |
|---|---|---|---|---|---|---|
| archipelago | 1,125 | 457 / 450 / 218 | 441 | **441** | 440 | 284 |
| duckworld | 150 | 135 / 10 / 5 | 114 | **114** | 107 | 82 |
| manuk | 100 | 73 / 1 / 26 | 35 | **35** | 35 | 23 |

The most frequent test crates are arch-bevy (265), arch-forge (127), xtask (89), arch-sim (65), duckworld (107),
manuk-agent (18), manuk-page (15) and manuk-mcp (13). Two manuk tasks touch `tests/wpt` (the browser eval-only
path); they are flagged `touches_eval_exclude`.

**Fail-to-pass capable** means the commit changes test files, or adds `#[test]` items inline. Most owner
commits are tuning changes, after which "tests still pass" mostly means "nothing broke". For tasks that change
test files, `verify` overlays the commit's own test-file edits on top of the model's patch (SWE-bench style).
Inline `#[test]` additions cannot be separated from the fix.

**Agent loop** (`agent_loop.py`, about 200 lines):
- **Messages:** system prompt + task, then the model with OpenAI tools `bash`, `read_file`, `write_file`,
  `edit_file` (exact single replacement) and `finish`.
- **Limits:** step cap 40, 200k completion-token cap, tool output truncated head and tail at 12k chars
  (history is never rewritten).
- **Paths:** confined to the workspace; `.git` is off limits.
- **Builds disabled.** While the server is up, bash refuses build, test and install commands (cargo, rustc,
  make, npm, pip install, docker…), and the model is told so. Tests run afterwards.
- **Result:** the workspace `git diff` against the parent, plus the transcript and stop reason.
- **Measured:** tool calls whose arguments were invalid JSON.
- **Tested** on CPU with a scripted stub on a real sparse duckworld task: build refused, path escape refused,
  bad JSON counted, new file captured in the diff, gold-vs-gold similarity 1.0.

**Scoring:**
- `run`: GPU, server up. Episodes go to a private results file. `diff_similarity` = 0.3 × touched-file F1 +
  0.7 × changed-line SequenceMatcher ratio, weighted by the gold's changed lines.
- `verify`: HEAVY, refuses unless `heavy_ok()`. Per task:
  1. Run `test_cmd` on the real commit once, cached in `gold_tests.json`. If the real commit fails its own
     tests, the task is invalid and marked pending.
  2. Clone the parent, `git apply` the model diff, and run `test_cmd`.
  3. If the commit changed test files, overlay them and rerun.
  4. pass = all ran green.

**Never run** `cargo test -p arch-bevy` (Bevy) with the server up: it is multi-GiB.

Suggested first run: 20 tasks per repo from the runnable, not-too-large pool in stable order, 40 steps,
T-high 8k per step.

## Licence handling

- **NC / ND / SA and canaried sets are eval only** (`eval_only: true` on the card): CTIBench (NC-SA),
  MedCalc-Bench-Verified (SA), ChemBench and LiveCodeBench (canary / unclear "cc").
- `$V41_WORK/eval_data` and `eval_results` are referenced by no corpus spec. Every dataset and repo used here
  appears in `EXCLUDED` of `ops/dom/corpus_spec_dom.py` or is absent from it; this was checked mechanically on
  2026-11-01.
- LeverReplay tasks, diffs and transcripts are owner code: private, and only aggregate scores may appear in a
  card.

## Installed / needed (2026-11-01)

- **Installed** into `.venv` with `uv pip`, all small: math-verify[antlr4_13_2], langdetect, immutabledict,
  nltk, absl-py, rdkit, qiskit, qiskit-aer, qiskit-ibm-runtime, matplotlib (scipy and pydantic came as
  dependencies).
- **Data:** nltk `punkt_tab` lives under `eval_data/guard.ifeval/nltk_data`.
- **Not installed** (system packages, per the no-apt rule):
  - `iverilog` (rtl × 2);
  - `ngspice` + `libngspice0-dev` and pip `PySpice` (engineering.analogcoder);
  - Foundry `forge` 0.2.0 (chain.soleval);
  - elan / Lean + Mathlib (formal.verina, >1 GiB, heavy).

  Each suite's code path is written; each was dry-run as BLOCKED, with gold positives pending on the tool.
