"""Small selection test of the progress ruler (LOG-056; exploratory, after the freeze). CPU.

Selection run: T3-TT s0 with AUGUR_LOOKAHEAD=sk:4 and AUGUR_LA_BASIS = the progress basis
(runs/pg/t3_tt_s0/basis.npy), on the 44 dev rows of the ruler check-up (every 10th, offset 2).
Control: the check-up's own T3-TT run on the same rows (rlog:4), whose executed candidate is drawn at
random among 4 from the same generator, i.e. the registered random-choice control.
Reported: success of each, the difference on common episodes and a paired bootstrap 90% interval.
Descriptive only; it does not replace any registered test.
"""
import csv
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")


def load(f):
    if not os.path.exists(f):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(f))
            if r["success"] != "error" and r["category"] in PLUS}


sel = load("runs/eval/rlog/pgtest/plus/results.csv")
ctl = load("runs/eval/rlog/t3_tt_s0/plus/results.csv")
print("progress-ruler selection test (LOG-056; exploratory, after the freeze)")
if not (sel and ctl):
    print("  not run (or the check-up found the progress ruler not promising)")
    raise SystemExit
k = sorted(set(sel) & set(ctl))
a, b = np.array([sel[x] for x in k]), np.array([ctl[x] for x in k])
rng, bs = np.random.default_rng(20261205), []
for _ in range(4000):
    i = rng.integers(0, len(k), len(k))
    bs.append(100 * (a[i].mean() - b[i].mean()))
lo, hi = np.percentile(bs, [5, 95])
print(f"  {len(k)} common episodes: random pick {100 * b.mean():.1f}, progress ruler {100 * a.mean():.1f}, "
      f"gain {100 * (a.mean() - b.mean()):+.1f} [90% {lo:+.1f}, {hi:+.1f}]; net episodes {int(a.sum() - b.sum()):+d}")
