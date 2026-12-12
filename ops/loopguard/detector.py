#!/usr/bin/env python3
"""Lever A1: streaming repetition-loop detector (CPU, stdlib only).

The detector watches generated text as it arrives and says when the tail has become a loop, plus where the loop
began (so a proxy can cut back to that point and redraw). It is a pure function of the text PREFIX evaluated at
fixed checkpoints, so the verdict does not depend on how the text was chunked (live stream, replay, tests):

  checkpoint = every '\\n' (the prefix up to and including it), and every `stride` chars inside a long line.

Two rules, each on the last `window` chars at a checkpoint:

  R1 (repeated line): a stripped line with >= `line_minlen` chars and >= `line_min_alnum` alphanumerics occurs
     >= `line_rep` times in the window. Short structural lines ("}", "```rust", "end") never qualify, which is
     what keeps ordinary code from firing.
  R2 (repeated span): over the last `ngram_window` word/punct tokens (regex split, not model tokens), the share of
     distinct `ngram_n`-grams is < `ngram_max_distinct`. Catches loops without newlines and paraphrase-free
     block repeats whose lines are individually short.

Legit-repetition guards (measured on the S10 L2 outputs, see replay.py):
  - a line that is mostly digits/punctuation (array literals, tables of numbers) does not count for R1
    (`line_min_alpha_frac`);
  - R1 needs the repeats to be dense: some run of `line_rep` consecutive counted occurrences has a mean gap of
    <= `line_max_gap` chars;
  - inside a ``` fenced block a line counts once per block (`once_per_fence`), so the same statement repeated in
    one code block ("return false;" x6) is not a loop for R1; a block rewritten again and again still is;
  - nothing is checked inside a DSML tool envelope or a ```grammar``` span the caller marks via `pause()`.

Loop start (`cut`): the start of the SECOND repetition. If the tail is exactly periodic with period p (= distance
between the last two occurrences of the repeated line), we walk back to the earliest offset from which the text is
p-periodic and cut one period after it (snapped forward to the next line start); otherwise we cut at the line start of the second counted occurrence. The
first copy is kept (it is usually legitimate content); everything from the second copy on is dropped.

Thresholds live in `Config`; `FROZEN` is the registered A1 configuration (tuned on U312 S10 L2 outputs only,
frozen by git commit before any U312g replay; docs/SPRINT_LOG.md).
"""
from __future__ import annotations

import collections
import dataclasses
import re

_WORD = re.compile(r"\w+|[^\w\s]")
_FENCE = re.compile(r"(?m)^[ \t]*```")


@dataclasses.dataclass(frozen=True)
class Config:
    window: int = 5000            # chars of tail examined at a checkpoint
    stride: int = 256             # checkpoint every `stride` chars inside a line with no newline
    min_chars: int = 400          # no verdict before this many generated chars
    # R1
    line_minlen: int = 20
    line_min_alnum: int = 6
    line_min_alpha_frac: float = 0.35   # letters / non-space chars; below = numeric/table line, ignored
    line_rep: int = 5
    line_max_gap: int = 1200      # mean chars between consecutive counted occurrences must be <= this
    once_per_fence: bool = True   # inside a ``` block a line counts once per block (statement repeats are code)
    # R2
    ngram_n: int = 16
    ngram_window: int = 600       # word/punct tokens (at most; the char window bounds it too)
    ngram_min_tokens: int = 200   # R2 needs at least this many tokens in the window
    ngram_max_distinct: float = 0.35
    enable_r2: bool = True

    def asdict(self):
        return dataclasses.asdict(self)


DEFAULT = Config()
# Registered A1 configuration. Changing it after registration is a dated amendment, never an edit in place.
FROZEN = Config()


@dataclasses.dataclass
class Fire:
    rule: str            # "R1" | "R2"
    at: int              # absolute char offset of the checkpoint where it fired (text[:at] was examined)
    cut: int             # absolute char offset of the loop start (start of the 2nd repetition)
    period: int | None   # detected period in chars, if the tail is exactly periodic
    unit: str            # the repeated line (R1) or n-gram text (R2), truncated to 200 chars
    count: int           # occurrences (R1) or distinct ratio * 1000 (R2)

    def asdict(self):
        return dataclasses.asdict(self)


def _line_ok(s: str, c: Config) -> bool:
    if len(s) < c.line_minlen:
        return False
    alnum = sum(ch.isalnum() for ch in s)
    if alnum < c.line_min_alnum:
        return False
    nonspace = sum(not ch.isspace() for ch in s)
    alpha = sum(ch.isalpha() for ch in s)
    return nonspace > 0 and alpha / nonspace >= c.line_min_alpha_frac


def _periodic_start(text: str, p: int, end: int, lo: int) -> int:
    """Earliest i >= lo such that text[i:end] is p-periodic (text[k] == text[k+p] for i <= k < end-p)."""
    k = end - p - 1
    while k >= lo and text[k] == text[k + p]:
        k -= 1
    return k + 1


def check(text: str, upto: int, c: Config = DEFAULT, base: int = 0) -> Fire | None:
    """Evaluate both rules on text[:upto] (relative to `text`); `base` = absolute offset of text[0]."""
    if base + upto < c.min_chars:
        return None
    w0 = max(0, upto - c.window)
    tail = text[w0:upto]
    # ---- R1
    # complete lines only: drop the partial first line of the window (it starts mid-line) unless w0 == 0
    starts, pos = [], 0
    lines = tail.split("\n")
    offs = []
    for ln in lines:
        offs.append(pos)
        pos += len(ln) + 1
    first = 0 if w0 == 0 or text[w0 - 1] == "\n" else 1
    occ = collections.defaultdict(list)
    # fence state at the window start: parity of ``` lines before it (a line counts once per fenced block, so
    # the same statement repeated inside one code block -- "return false;" x6 -- is not a loop for R1)
    fence = len(_FENCE.findall(text, 0, w0 + offs[first] if first < len(offs) else w0)) % 2 if c.once_per_fence else 0
    block = 0
    seen_in_block = set()
    for i in range(first, len(lines)):
        s = lines[i].strip()
        if s.startswith("```"):
            fence ^= 1
            block += 1
            seen_in_block = set()
            continue
        if s and _line_ok(s, c):
            if fence and c.once_per_fence:
                if s in seen_in_block:
                    continue
                seen_in_block.add(s)
            occ[s].append(offs[i])
    best = None
    for s, o in occ.items():
        if len(o) >= c.line_rep:
            # densest run of line_rep consecutive occurrences
            k = c.line_rep
            gaps = [(o[j + k - 1] - o[j]) / (k - 1) for j in range(len(o) - k + 1)]
            j = min(range(len(gaps)), key=gaps.__getitem__)
            if gaps[j] <= c.line_max_gap and (best is None or len(o) > best[1]):
                best = (s, len(o), o, j)
    if best is not None:
        s, n, o, j = best
        p = o[-1] - o[-2]
        a_last = w0 + o[-1]
        st = _periodic_start(text, p, upto, max(0, w0 - c.window)) if p > 0 else a_last
        if p > 0 and st <= w0 + o[j]:                 # whole repeated run is exactly periodic
            cut = st + p
            if cut > 0 and text[cut - 1] != "\n":      # snap forward to a line start inside the 2nd period
                nl = text.find("\n", cut, cut + p)
                if nl >= 0:
                    cut = nl + 1
            per = p
        else:
            cut = w0 + o[j + 1]                       # line start of the 2nd occurrence in the dense run
            per = None
        return Fire("R1", base + upto, base + cut, per, s[:200], n)
    # ---- R2
    if c.enable_r2:
        toks = [(m.group(), m.start()) for m in _WORD.finditer(tail)]
        toks = toks[-c.ngram_window:]
        n = c.ngram_n
        if len(toks) >= c.ngram_min_tokens:
            grams = [tuple(t for t, _ in toks[i:i + n]) for i in range(len(toks) - n + 1)]
            ratio = len(set(grams)) / len(grams)
            if ratio < c.ngram_max_distinct:
                # cut: first n-gram whose previous occurrence exists -> the 2nd repetition of something
                seen = {}
                cut_rel = None
                for i, g in enumerate(grams):
                    if g in seen:
                        # the 2nd copy of the run starting at seen[g]
                        cut_rel = toks[i][1]
                        break
                    seen[g] = i
                cut_rel = cut_rel if cut_rel is not None else toks[0][1]
                return Fire("R2", base + upto, base + w0 + cut_rel, None,
                            " ".join(grams[-1])[:200], int(ratio * 1000))
    return None


class Detector:
    """Incremental: feed() text as it arrives; returns a Fire at the first checkpoint where a rule holds.

    Keeps the whole text (generations are <= a few 100 k chars). After truncate(n) the detector state is exactly
    that of a fresh detector fed text[:n] (checkpoints are a function of the prefix only)."""

    def __init__(self, cfg: Config = DEFAULT):
        self.cfg = cfg
        self.text = ""
        self.checked = 0        # text[:checked] has had its checkpoints evaluated
        self.paused = False     # True inside a tool envelope: checkpoints are skipped
        self.fired: Fire | None = None

    def _checkpoints(self, start: int, end: int):
        """Checkpoint offsets k (prefix text[:k]) with start < k <= end."""
        c = self.cfg
        t = self.text
        last_nl = t.rfind("\n", 0, start)          # -1 if none
        for i in range(start, end):
            if t[i] == "\n":
                last_nl = i
                yield i + 1
            elif (i - last_nl) % c.stride == 0:
                yield i + 1

    def feed(self, chunk: str) -> Fire | None:
        if self.fired is not None:
            return self.fired
        self.text += chunk
        if self.paused:
            self.checked = len(self.text)
            return None
        for k in self._checkpoints(self.checked, len(self.text)):
            f = check(self.text, k, self.cfg)
            if f is not None:
                self.fired = f
                self.checked = k
                return f
        self.checked = len(self.text)
        return None

    def truncate(self, n: int):
        self.text = self.text[:n]
        self.checked = min(self.checked, n)
        self.fired = None


def first_fire(text: str, cfg: Config = DEFAULT) -> Fire | None:
    """Offline: the first Fire a streaming Detector would raise on `text` (identical for any chunking)."""
    d = Detector(cfg)
    return d.feed(text)


def tool_envelope_start(text: str) -> int:
    """Offset of a DSML tool envelope in raw model text (-1 if none). Checking stops there (A1: off in tool spans)."""
    return text.find("｜DSML｜")
