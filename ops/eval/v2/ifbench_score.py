#!/usr/bin/env python3
"""IFBench verifier worker. Runs in its own venv (`$V41_WORK/eval_v2/venv_ifbench`), never in the repo's.

    venv_ifbench/bin/python -I ops/eval/v2/ifbench_score.py <dir holding the pinned allenai/IFBench checkout>

One JSON object per line on stdin {"prompt","instruction_id_list","kwargs","response"}; one JSON reply per line
{"strict": [bool...], "loose": [bool...]}. The checking is the official evaluation_lib.py, unmodified. `random` is seeded
before each item, because a few verifiers fill in missing arguments at random.
"""
import json
import logging
import os
import random
import sys

sys.dont_write_bytecode = True
out, sys.stdout = sys.stdout, sys.stderr             # nothing but replies may reach stdout
sys.path.insert(0, os.path.abspath(sys.argv[1]))
logging.disable(logging.CRITICAL)
import evaluation_lib as E  # noqa: E402
from langdetect import DetectorFactory  # noqa: E402

DetectorFactory.seed = 0
for line in sys.stdin:
    d = json.loads(line)
    try:
        r = {}
        for mode, fn in (("strict", E.test_instruction_following_strict), ("loose", E.test_instruction_following_loose)):
            random.seed(0)
            # strict mutates kwargs (drops the null ones) and runs first, as in run_eval.py; loose relies on that
            inp = d.setdefault("_inp", E.InputExample(0, d["instruction_id_list"], d["prompt"], d["kwargs"]))
            r[mode] = fn(inp, {d["prompt"]: d["response"]}).follow_instruction_list
    except Exception as e:  # noqa: BLE001
        r = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(r), file=out, flush=True)
