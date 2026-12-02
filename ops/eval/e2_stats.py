#!/usr/bin/env python3
"""E2 paired statistics: every E2 arm vs A192p.e2 (and anchored vs EASY-EP), per suite, paired on item id.

Binary suites: exact two-sided McNemar (binomial on the discordant pairs).
robotics.eai_goal (pass is unattainable by design): paired mean-score difference, two-sided sign-flip
permutation test (seeded, 20k resamples) plus wins/losses/ties.
KernelBench uses <suite>.rescored.jsonl. A file can hold several runs (rescore appends a new header);
only the items after the LAST header are used. Benjamini-Hochberg q over all non-guard comparisons.
Truncation = finish_reason "length".

  .venv/bin/python ops/eval/e2_stats.py [--out docs/domain/E2_RESULTS.md]
"""
import argparse, glob, json, math, os, random

RES = os.path.expanduser(os.environ.get("V41_EVAL_RESULTS", "~/models/v41-work/eval_results"))
BASE = "A192p"
F1_SUITES = {"robotics.eai_goal"}
PAIRS_EXTRA = [(f"{d}-anc_k{k}", f"{d}-easyep") for d, k in
               (("gamedev", 8), ("mlsys", 4), ("robotics", 4), ("quantum", 4))] + \
              [("quantum-anc_k4_tokq4", "quantum-anc_k4"), ("quantum-anc_k4_tokq4", "quantum-easyep")]


def load(path):
    items = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            t = r.get("type")
            if t == "header":
                items = {}
            elif t == "item":
                items[r["id"]] = r
    return items


def arm_suites(arm):
    d = os.path.join(RES, arm + ".e2")
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        name = os.path.basename(p)[:-6]
        if name.endswith(".rescored"):
            continue
        rp = os.path.join(d, name + ".rescored.jsonl")
        out[name] = rp if os.path.exists(rp) else p
    return out


def passed(r):
    res = r.get("result") or {}
    return bool(res.get("pass"))


def score(r):
    res = r.get("result") or {}
    s = res.get("score")
    return float(s) if s is not None else 0.0


def trunc(items):
    return sum(1 for r in items.values() if r.get("finish_reason") == "length")


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(1.0, p)


def signflip(diffs, n_iter=20000, seed=0):
    d = [x for x in diffs if x != 0]
    if not d:
        return 1.0
    obs = abs(sum(d))
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_iter):
        s = sum(x if rng.random() < 0.5 else -x for x in d)
        if abs(s) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n_iter + 1)


def compare(a_items, b_items, suite):
    ids = sorted(set(a_items) & set(b_items))
    n = len(ids)
    if suite in F1_SUITES:
        da = [score(a_items[i]) for i in ids]
        db = [score(b_items[i]) for i in ids]
        diffs = [x - y for x, y in zip(da, db)]
        return dict(kind="F1", n=n, a=sum(da) / n, b=sum(db) / n,
                    win=sum(x > 0 for x in diffs), loss=sum(x < 0 for x in diffs),
                    p=signflip(diffs))
    pa = [passed(a_items[i]) for i in ids]
    pb = [passed(b_items[i]) for i in ids]
    only_a = sum(x and not y for x, y in zip(pa, pb))
    only_b = sum(y and not x for x, y in zip(pa, pb))
    return dict(kind="pass", n=n, a=sum(pa), b=sum(pb), win=only_a, loss=only_b, p=mcnemar(only_a, only_b))


def bh(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    q = [0.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, ps[i] * m / rank)
        q[i] = prev
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/domain/E2_RESULTS.md")
    a = ap.parse_args()
    arms = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(RES, "*.e2")))
    suites = {arm: arm_suites(arm) for arm in arms}
    cache = {}

    def items(arm, s):
        k = (arm, s)
        if k not in cache:
            cache[k] = load(suites[arm][s])
        return cache[k]

    rows = []
    pairs = [(arm, BASE) for arm in arms if arm != BASE] + [p for p in PAIRS_EXTRA if p[0] in suites and p[1] in suites]
    for x, y in pairs:
        for s in sorted(set(suites[x]) & set(suites[y])):
            ix, iy = items(x, s), items(y, s)
            c = compare(ix, iy, s)
            c.update(x=x, y=y, suite=s, tx=trunc({i: ix[i] for i in ix if i in iy}),
                     ty=trunc({i: iy[i] for i in iy if i in ix}))
            rows.append(c)
    # Pre-registered rule: pooled domain score (all of the arm's own-domain binary suites, ids prefixed by suite).
    pooled = []
    for x, y in pairs:
        d = x.split("-")[0]
        ss = [s for s in sorted(set(suites[x]) & set(suites[y])) if s.split(".")[0] == d and s not in F1_SUITES]
        if not ss or d in ("random0", "polymath"):
            continue
        ix = {f"{s}/{k}": v for s in ss for k, v in items(x, s).items()}
        iy = {f"{s}/{k}": v for s in ss for k, v in items(y, s).items()}
        c = compare(ix, iy, "pooled")
        c.update(x=x, y=y, suite=f"POOLED {d} ({len(ss)} suites)", tx=trunc({i: ix[i] for i in ix if i in iy}),
                 ty=trunc({i: iy[i] for i in iy if i in ix}))
        pooled.append(c)
    rows = pooled + rows
    dom = [r for r in rows if not r["suite"].startswith("guard.")]
    for r, q in zip(dom, bh([r["p"] for r in dom])):
        r["q"] = q

    def fmt(v, kind):
        return f"{v:.4f}" if kind == "F1" else str(v)

    L = ["# E2 paired results (chat, max_tokens 4096, greedy)", "",
         "Generated by `ops/eval/e2_stats.py`. Each row pairs arm X against arm Y on the item ids both ran "
         "(polymath ran subsets, so its n is smaller). Binary suites: exact McNemar on discordant pairs "
         "(X-only / Y-only passes). robotics.eai_goal: mean atom-F1, sign-flip permutation test, "
         "wins/losses = items where X scored higher/lower. q = Benjamini-Hochberg over all non-guard rows. "
         "trunc = items that hit max_tokens (finish_reason length).", ""]
    for title, sel in (("Domain suites", lambda r: not r["suite"].startswith("guard.")),
                       ("Guard suites", lambda r: r["suite"].startswith("guard."))):
        L += [f"## {title}", "", "| X | Y | suite | n | X | Y | X-only | Y-only | p | q | trunc X/Y |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if not sel(r):
                continue
            q = f"{r['q']:.3g}" if "q" in r else "–"
            L.append(f"| {r['x']} | {r['y']} | {r['suite']} | {r['n']} | {fmt(r['a'], r['kind'])} | "
                     f"{fmt(r['b'], r['kind'])} | {r['win']} | {r['loss']} | {r['p']:.3g} | {q} | {r['tx']}/{r['ty']} |")
        L.append("")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(L))
    with open(a.out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump(rows, f, indent=1)
    print(f"wrote {a.out}: {len(rows)} comparisons ({len(dom)} domain)")


if __name__ == "__main__":
    main()
