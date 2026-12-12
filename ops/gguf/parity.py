#!/usr/bin/env python3
"""GGUF parity checks P1 (vision), P2 (DSpark drafter), P3 (32K prefill timing, reported). Gates: docs/gguf/PARITY_PLAN.md.
  parity.py images DIR                    draw the 12 images + items.json (PIL, deterministic)
  parity.py vision URL DIR JPEG OUT       P1 requests
  parity.py text URL OUT                  P2: the 12 fixed prompts, one arm
  parity.py prefill URL OUT               P3: one 32,768-token prompt
  parity.py verdict OUTDIR                P1/P2 verdicts -> OUTDIR/verdict.json
  parity.py selftest                      scoring + verdict + a stub server (no model)
"""
import base64
import json
import re
import statistics
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

PROMPTS = [
    "Explain step by step how a bicycle stays upright while moving.",
    "Write a Python class implementing an LRU cache with get and put, with comments.",
    "Summarise the causes of the First World War in about 200 words.",
    "Prove that the square root of 2 is irrational.",
    "Write a Rust function that parses a CSV line with quoted fields, and explain it.",
    "Give a recipe for vegetable lasagne with quantities and steps.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Explique en français comment fonctionne la photosynthèse.",
    "Compare TCP and UDP: guarantees, header cost, and typical uses.",
    "Write a SQL schema for a library with books, members and loans, then three example queries.",
    "A train leaves at 9:00 at 80 km/h and another at 9:30 at 110 km/h on the same track. When does the second catch "
    "up? Show your working.",
    "Write a bash script that backs up a directory with rsync and keeps the last 7 copies.",
]
STRINGS = ["MAPLE 4827", "RIVER STONE", "QX73 LIMA", "BLUE KITE 56"]
COUNTS = [("red circles", "red", 3), ("blue squares", "blue", 5), ("green circles", "green", 7),
          ("black squares", "black", 4)]
BARS = [[40, 90, 60, 20], [75, 30, 50, 95], [98, 45, 70, 62], [22, 35, 88, 54]]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower())).strip()


def images(d):
    from PIL import Image, ImageDraw, ImageFont
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    big, small = ImageFont.truetype(FONT, 72), ImageFont.truetype(FONT, 40)
    items = []

    def save(im, q, a):
        name = f"{len(items):02d}.png"
        im.save(d / name)
        items.append({"image": name, "question": q, "answer": a})

    for s in STRINGS:
        im = Image.new("RGB", (800, 400), "white")
        ImageDraw.Draw(im).text((400, 200), s, fill="black", font=big, anchor="mm")
        save(im, "What text is printed in this image? Reply with the text only.", s)
    for what, col, n in COUNTS:
        im = Image.new("RGB", (800, 600), "white"); dr = ImageDraw.Draw(im)
        for i in range(n):
            x, y = 110 + 190 * (i % 4), 180 + 220 * (i // 4)
            (dr.ellipse if "circle" in what else dr.rectangle)((x - 60, y - 60, x + 60, y + 60), fill=col)
        save(im, f"How many {what} are in this image? Reply with the digit only.", str(n))
    for hs in BARS:
        im = Image.new("RGB", (800, 600), "white"); dr = ImageDraw.Draw(im)
        for i, h in enumerate(hs):
            x = 130 + 180 * i
            dr.rectangle((x - 50, 500 - 4 * h, x + 50, 500), fill="steelblue")
            dr.text((x, 545), "ABCD"[i], fill="black", font=small, anchor="mm")
        save(im, "Which bar is the tallest? Reply with its letter only.", "ABCD"[hs.index(max(hs))])
    (d / "items.json").write_text(json.dumps(items, indent=1))
    return items


def call(url, path, body=None, timeout=7200):
    req = urllib.request.Request(url.rstrip("/") + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(url, content, max_tokens):
    """One greedy request -> a row; a failure is a row with 'error', never an exception."""
    t0 = time.time()
    try:
        r = call(url, "/v1/chat/completions", {"messages": [{"role": "user", "content": content}], "temperature": 0,
                                               "seed": 0, "max_tokens": max_tokens, "cache_prompt": False}, 3600)
        c = r["choices"][0]
        return {"content": c["message"].get("content") or "", "reasoning": c["message"].get("reasoning_content"),
                "finish": c.get("finish_reason"), "timings": r.get("timings") or {}, "wall_s": time.time() - t0}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e), "content": "", "timings": {}, "wall_s": time.time() - t0}


def vision(url, d, jpeg, out):
    d = Path(d)

    def ask(p, mime, q):
        b = base64.b64encode(Path(p).read_bytes()).decode()
        return chat(url, [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b}"}},
                          {"type": "text", "text": q}], 2048)
    rows = []
    for it in json.loads((d / "items.json").read_text()):
        r = {**it, **ask(d / it["image"], "image/png", it["question"])}
        r["correct"] = "error" not in r and norm(r["content"]) == norm(it["answer"])
        rows.append(r); print(it["image"], it["answer"], "|", r["content"][:60], r["correct"], flush=True)
    news = ask(jpeg, "image/jpeg", "What is the main headline of this newspaper? Quote it.")
    news["correct"] = "MEN WALK ON MOON" in news["content"].upper()
    print("newspaper |", news["content"][:100], news["correct"], flush=True)
    Path(out).write_text(json.dumps({"rows": rows, "newspaper": news}, indent=1))


def text(url, out):
    rows = []
    for p in PROMPTS:
        r = {"prompt": p, **chat(url, p, 256)}
        rows.append(r); t = r["timings"]
        print(f"{t.get('predicted_per_second', 0):.2f} tok/s n={t.get('predicted_n')} draft "
              f"{t.get('draft_n_accepted')}/{t.get('draft_n')} {r.get('error', '')}", flush=True)
    Path(out).write_text(json.dumps({"rows": rows}, indent=1))


def prefill(url, out, n=32768):
    docs = sorted(Path(__file__).resolve().parents[2].glob("docs/*.md"))
    txt = "\n\n".join(p.read_text(errors="replace") for p in docs)
    tok = call(url, "/tokenize", {"content": txt[:400000]})["tokens"][:n]
    if len(tok) < n:
        raise SystemExit(f"only {len(tok)} tokens of docs text")
    t0 = time.time()
    r = call(url, "/completion", {"prompt": tok, "n_predict": 16, "temperature": 0, "cache_prompt": False})
    res = {"n_prompt": n, "wall_s": time.time() - t0, "timings": r.get("timings"), "text": r.get("content")}
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res["timings"]))


def verdict(d):
    d = Path(d)
    load = lambda f: json.loads((d / f).read_text()) if (d / f).exists() else None  # noqa: E731
    v, pl, dr, sc = load("vision.json"), load("text_plain.json"), load("text_draft.json"), load("serve_draft.json")
    res = {}
    if v:
        n = sum(r["correct"] for r in v["rows"])
        errs = [x["error"] for x in v["rows"] + [v["newspaper"]] if "error" in x]
        ok = len(v["rows"]) == 12 and n >= 10 and v["newspaper"]["correct"] and not errs
        res["P1"] = {"verdict": "PASS" if ok else "FAIL", "correct": n, "newspaper": v["newspaper"]["correct"],
                     "errors": errs}
    else:
        res["P1"] = {"verdict": "NO DATA"}
    mem = None
    if (d / "mem_draft.tsv").exists():
        m = [int(x.split("\t")[1]) for x in (d / "mem_draft.tsv").read_text().splitlines()[1:]
             if len(x.split("\t")) > 1 and x.split("\t")[1].isdigit()]
        mem = min(m) / 1048576 if m else None
    if pl and dr:
        rat, ident, bad = [], 0, []
        for a, b in zip(pl["rows"], dr["rows"]):
            x, y = a["timings"].get("predicted_per_second"), b["timings"].get("predicted_per_second")
            if not x or not y:
                bad.append(a["prompt"][:40]); continue
            rat.append(y / x); ident += a["content"] == b["content"]
        dn = sum(r["timings"].get("draft_n") or 0 for r in dr["rows"])
        da = sum(r["timings"].get("draft_n_accepted") or 0 for r in dr["rows"])
        med = statistics.median(rat) if rat else None
        sv = sc["verdict"] if sc else "missing"
        # dn > 0: without it a server that silently failed to load the drafter would be measured against itself
        ok = len(rat) == 12 and med >= 1.10 and mem is not None and mem >= 3 and sv == "PASS" and dn > 0
        res["P2"] = {"verdict": "PASS" if ok else "FAIL", "median_ratio": med, "ratios": rat, "min_mem_gib": mem,
                     "serve_check": sv, "missing": bad, "reported": {"draft_n": dn, "draft_accepted": da,
                     "accept_rate": da / dn if dn else None, "identical_text": ident}}
    else:
        res["P2"] = {"verdict": "NO DATA", "min_mem_gib": mem}
    res["P3_reported"] = load("prefill.json")
    if (d / "guard_tripped").exists():
        res["guard_tripped"] = (d / "guard_tripped").read_text().strip()
    (d / "verdict.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (x.get("verdict") if isinstance(x, dict) else x) for k, x in res.items()}))
    return res


def selftest():
    from http.server import BaseHTTPRequestHandler, HTTPServer
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); items = images(t / "img"); jpeg = t / "x.jpg"; jpeg.write_bytes(b"jpegbytes")
        key = {base64.b64encode((t / "img" / i["image"]).read_bytes()).decode(): i["answer"] for i in items}
        assert len(key) == 12, "images must all differ"
        st = {"tps": 10.0, "wrong": 0, "draft": 0, "left": 0}

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_POST(self):
                b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                c = b["messages"][0]["content"]
                if isinstance(c, list):
                    k = c[0]["image_url"]["url"].split(",", 1)[1]
                    txt = f" {key[k].lower()}.\n" if k in key else 'The headline is "Men Walk on Moon".'
                    if k in key and st["left"] > 0:
                        st["left"] -= 1; txt = "It looks like " + key[k]
                else:
                    txt = "ok"
                o = json.dumps({"choices": [{"message": {"content": txt}, "finish_reason": "stop"}], "timings": {
                    "predicted_per_second": st["tps"], "predicted_n": 9, "draft_n": st["draft"],
                    "draft_n_accepted": st["draft"] // 2}}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(o))); self.end_headers()
                self.wfile.write(o)
        s = HTTPServer(("127.0.0.1", 0), H); u = f"http://127.0.0.1:{s.server_port}"
        threading.Thread(target=s.serve_forever, daemon=True).start()

        def run(tps, wrong, mem, draft, sc="PASS"):
            st.update(tps=10.0, draft=0, left=wrong)
            vision(u, t / "img", jpeg, t / "vision.json"); text(u, t / "text_plain.json")
            st.update(tps=tps, draft=draft); text(u, t / "text_draft.json")
            (t / "mem_draft.tsv").write_text(f"ts\tkib\n1\t{int(mem * 1048576)}\n2\t99999999\n")
            (t / "serve_draft.json").write_text(json.dumps({"verdict": sc}))
            r = verdict(t); return r["P1"]["verdict"], r["P2"]["verdict"]
        assert run(11.0, 2, 3.0, 8) == ("PASS", "PASS")
        assert run(10.9, 3, 5, 8) == ("FAIL", "FAIL")
        assert run(20, 0, 2.9, 8) == ("PASS", "FAIL")
        assert run(20, 0, 5, 0) == ("PASS", "FAIL")
        assert run(20, 0, 5, 8, "FAIL") == ("PASS", "FAIL")
        s.shutdown(); s.server_close()
        vision(u, t / "img", jpeg, t / "vision.json"); text(u, t / "text_draft.json")      # server down
        r = verdict(t); assert (r["P1"]["verdict"], r["P2"]["verdict"]) == ("FAIL", "FAIL")
    assert norm("The Answer: 5!") == "the answer 5" and norm(" B.\n") == "b"
    print("SELFTEST PASS")


if __name__ == "__main__":
    {"images": images, "vision": vision, "text": text, "prefill": prefill, "verdict": verdict,
     "selftest": selftest}[sys.argv[1]](*sys.argv[2:])
