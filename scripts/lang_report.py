"""Instruction-removal test summary (E7 (c), E9; LOG-009 Section 2-7).

For each model and suite: success with the real instruction, with "complete the task", and the drop.
Registered prediction: the drop is at least 10 points smaller than T0's for at least two of the
three foresight models, per suite and over both suites. Exploratory (dev-type diagnostic: vanilla
LIBERO training tasks, 50 episodes per suite and mode, one seed); it sets direction only.

Usage: python scripts/lang_report.py
"""
import csv
import os

MODELS = ["t0_s0", "t2_tr_s0", "t3_tr_s0", "t5_tr_s0"]
SUITES = ["libero_goal", "libero_spatial"]
res = {}
for m in MODELS:
    f = f"runs/eval/lang/{m}/lang.csv"
    if not os.path.exists(f):
        continue
    for r in csv.DictReader(open(f)):
        k = (m, r["suite"], r["mode"])
        s, n = res.get(k, (0, 0))
        res[k] = (s + int(r["successes"]), n + int(r["episodes"]))


def rate(m, suite, mode):
    keys = [(m, s, mode) for s in (SUITES if suite == "both" else [suite])]
    if not all(k in res for k in keys):
        return None
    s = sum(res[k][0] for k in keys)
    n = sum(res[k][1] for k in keys)
    return 100 * s / max(n, 1)


print(f"{'model':10s}" + "".join(f"{s:>30s}" for s in SUITES + ["both"]))
print(f"{'':10s}" + "".join(f"{'real':>10s}{'blank':>10s}{'drop':>10s}" for _ in SUITES + ["both"]))
drop = {}
for m in MODELS:
    row = f"{m:10s}"
    for s in SUITES + ["both"]:
        a, b = rate(m, s, "real"), rate(m, s, "blank")
        if a is None or b is None:
            row += f"{'-':>10s}{'-':>10s}{'-':>10s}"
            continue
        drop[(m, s)] = a - b
        row += f"{a:10.1f}{b:10.1f}{a - b:10.1f}"
    print(row)
print("\nPrediction: drop at least 10 points smaller than T0's, for at least 2 of 3 foresight models")
for s in SUITES + ["both"]:
    if ("t0_s0", s) not in drop:
        print(f"  {s:15s} T0 missing")
        continue
    smaller = [m for m in MODELS[1:] if (m, s) in drop and drop[(m, s)] <= drop[("t0_s0", s)] - 10]
    print(f"  {s:15s} T0 drop {drop[('t0_s0', s)]:.1f}; smaller by >= 10: {smaller or 'none'}"
          f" -> {'supported' if len(smaller) >= 2 else 'not supported'}")

import json  # noqa: E402

json.dump({"drop": {f"{m}|{s}": v for (m, s), v in drop.items()}}, open("runs/eval/lang/summary.json", "w"), indent=1)
