"""Read the s03 teacher bank as F-phase distillation targets (numpy only, memory-mapped, CPU-safe).

What s03 banked, per corpus token (4,975,198 tokens, 552 rows of 8k, the ORIGINAL 9-bucket corpus):
  teacher/top32_ids.npy, top32_logprob.npy   next-token top-32 of the unpruned teacher (log-probs)
  teacher/lse.npy, nll_next.npy              teacher log-sum-exp and NLL of the true next token
  routing/L<l>_idx.npy (uint16 [T, 6])       teacher's top-6 expert ids in the 384 space, layer l
  routing/L<l>_w.npy   (fp16  [T, 6])        teacher's routing weights (normalised over the 6, x1.5)

Caveat that decides what this bank can and cannot teach: the original corpus was rendered by
corpus_spec._messages, which DROPS tool_calls / tools / reasoning_content (a192-toolcall-calibration-gap).
So these 4.98 M targets contain zero DSML tool-call tokens. They can heal general/agentic-prose
quality lost to pruning; they cannot teach tool calling. Tool-call targets must come from D1-style
teacher passes over the tool-preserving domain corpora (corpus_spec_dom._chat), banked the same way.

    .venv/bin/python -m ops.ft.bank stats [--rows N]     # pruned-routing and tail-mass statistics
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("V41_WORK", Path.home() / "models/v41-work"))
S03 = WORK / "s03"
CORPUS = WORK / "corpus"
KEEPSET = WORK / "s04/keepset.json"
N_LAYERS, N_EXPERTS, TOPK, ROUTE_SCALE = 40, 384, 6, 1.5


class Bank:
    def __init__(self, s03: Path = S03, corpus: Path = CORPUS, keepset: Path = KEEPSET):
        self.s03, self.corpus = Path(s03), Path(corpus)
        t = self.s03 / "teacher"
        self.top_ids = np.load(t / "top32_ids.npy", mmap_mode="r")
        self.top_lp = np.load(t / "top32_logprob.npy", mmap_mode="r")
        self.nll = np.load(t / "nll_next.npy", mmap_mode="r")
        self.rows = [json.loads(l) for l in open(self.corpus / "rows.jsonl")]
        self.tokens = np.load(self.corpus / "tokens.npy", mmap_mode="r")
        ks = json.load(open(keepset))
        self.keep_sha = ks["sha256"]
        self.keep = {int(L): sorted(v) for L, v in ks["keep"].items()}
        # global (384) -> local (0..191) id, -1 for pruned; surgery numbers kept experts in ascending order
        self.g2l = np.full((N_LAYERS, N_EXPERTS), -1, np.int32)
        for L, ids in self.keep.items():
            self.g2l[L, ids] = np.arange(len(ids), dtype=np.int32)

    def routing(self, L: int):
        r = self.s03 / "routing"
        return np.load(r / f"L{L}_idx.npy", mmap_mode="r"), np.load(r / f"L{L}_w.npy", mmap_mode="r")

    def row_slice(self, r: int) -> slice:
        row = self.rows[r]
        return slice(row["offset"], row["offset"] + row["length"])

    def route_target(self, L: int, sl: slice) -> dict:
        """Teacher routing restricted to the keep-set, as a sparse target over LOCAL ids.

        Returns local ids [T, 6] (-1 where the teacher picked a pruned expert), the teacher weights
        renormalised over the surviving slots (rows sum to 1 where any survives), and kept_mass = the
        fraction of the teacher's routed weight that landed on kept experts."""
        idx, w = self.routing(L)
        gi = np.asarray(idx[sl]).astype(np.int64)
        tw = np.asarray(w[sl]).astype(np.float32) / ROUTE_SCALE
        li = self.g2l[L][gi]
        kw = np.where(li >= 0, tw, 0.0)
        mass = kw.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.where(mass[:, None] > 0, kw / mass[:, None], 0.0)
        return {"local_ids": li, "q": q.astype(np.float32), "kept_mass": mass.astype(np.float32)}

    def kd_target(self, sl: slice) -> dict:
        """Next-token targets for the global KD loss: teacher top-32 ids/log-probs and its tail mass."""
        ids = np.asarray(self.top_ids[sl]).astype(np.int64)
        lp = np.asarray(self.top_lp[sl]).astype(np.float32)
        tail = np.clip(1.0 - np.exp(lp.astype(np.float64)).sum(1), 0.0, 1.0).astype(np.float32)
        return {"ids": ids, "lp": lp, "tail": tail}


def stats(n_rows: int | None) -> dict:
    """CPU-cheap facts that size the router objectives (no weights, ~200 MB of mmap reads per layer)."""
    B = Bank()
    rows = list(range(len(B.rows)))[: n_rows or None]
    buckets = sorted({B.rows[r]["bucket"] for r in rows})
    by_b = {b: [r for r in rows if B.rows[r]["bucket"] == b] for b in buckets}

    def gather(sl_list, f):
        return np.concatenate([f(s) for s in sl_list]) if sl_list else np.zeros(0)

    out = {"keepset_sha256": B.keep_sha, "rows": len(rows), "tokens": int(sum(B.rows[r]["length"] for r in rows)),
           "per_layer": {}, "per_bucket": {}}
    slot_hit = {b: [] for b in buckets}
    tok_hit = {b: [] for b in buckets}
    mass_lost = {b: [] for b in buckets}
    for L in range(N_LAYERS):
        idx, w = B.routing(L)
        pr_slots = pr_tok = pr_mass = n = 0
        for b in buckets:
            sh = th = ml = nb = 0
            for r in by_b[b]:
                sl = B.row_slice(r)
                li = B.g2l[L][np.asarray(idx[sl]).astype(np.int64)]
                tw = np.asarray(w[sl]).astype(np.float32) / ROUTE_SCALE
                pr = li < 0
                sh += int(pr.sum()); th += int(pr.any(1).sum()); ml += float((tw * pr).sum()); nb += li.shape[0]
            slot_hit[b].append(sh / (6 * nb)); tok_hit[b].append(th / nb); mass_lost[b].append(ml / nb)
            pr_slots += sh; pr_tok += th; pr_mass += ml; n += nb
        out["per_layer"][L] = {"pruned_slot_rate": pr_slots / (6 * n), "tokens_touching_pruned": pr_tok / n,
                               "routed_mass_on_pruned": pr_mass / n}
    for b in buckets:
        sls = [B.row_slice(r) for r in by_b[b]]
        tail = gather(sls, lambda s: B.kd_target(s)["tail"])
        top1 = gather(sls, lambda s: np.exp(np.asarray(B.top_lp[s][:, 0], np.float64)))
        out["per_bucket"][b] = {
            "rows": len(by_b[b]),
            "pruned_slot_rate_mean_over_layers": float(np.mean(slot_hit[b])),
            "pruned_slot_rate_max_layer": float(np.max(slot_hit[b])),
            "tokens_touching_pruned_mean": float(np.mean(tok_hit[b])),
            "routed_mass_on_pruned_mean": float(np.mean(mass_lost[b])),
            "teacher_tail_mass_outside_top32_mean": float(tail.mean()),
            "teacher_tail_mass_p99": float(np.quantile(tail, 0.99)),
            "teacher_pmax_mean": float(top1.mean()),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stats"])
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    s = stats(a.rows)
    txt = json.dumps(s, indent=1)
    if a.out:
        a.out.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
