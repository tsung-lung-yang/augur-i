"""Headroom on the full dev list (LOG-065): pass@2 from two independent full-dev runs of the same model. CPU.

The 47.7% best-of-4 (LOG-046) came from 44 episodes. Here, for each model, two existing full-dev runs with different
candidate noise give, on their common episodes (420 at most):
  pass@1 = mean of the two runs' success rates;  pass@2 = share of episodes that at least one run solved.
Pairs:  T2-TT s0: runs/eval/cond/t2_tt_s0 (plain dev evaluation, imagination logged, LOG-010) and runs/eval/gate/n1 (fs:1, dedicated generator)
        T3-TT s0: runs/eval/pilot/t3_tt_s0 and runs/eval/w1/t3_tt_s0 (logged run, LOG-053)
Registered (LOG-065), per model:
  independence check: if the two runs agree on more than 95% of episodes, the pair is not independent -> not judged;
  (H) pass@2 - pass@1 >= +6 points and the lower end of a paired bootstrap 90% interval > 0 -> headroom confirmed.
Descriptive: per axis; agreement rate.
Path fix (2026-12-07, before any pass@2 was seen): the T2 plain dev run is in runs/eval/cond, not runs/eval/pilot.
"""
import csv
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
PAIRS = {"T2-TT s0": ("runs/eval/cond/t2_tt_s0/plus/results.csv", "runs/eval/gate/n1/plus/results.csv"),
         "T3-TT s0": ("runs/eval/pilot/t3_tt_s0/plus/results.csv", "runs/eval/w1/t3_tt_s0/plus/results.csv")}


def load(p):
    if not os.path.exists(p):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(p))
            if r["success"] != "error" and r["category"] in PLUS}


for name, (pa, pb) in PAIRS.items():
    a, b = load(pa), load(pb)
    if not a or not b:
        print(f"{name}: not available ({pa if not a else pb} missing)")
        continue
    k = sorted(set(a) & set(b))
    x, y = np.array([a[i] for i in k]), np.array([b[i] for i in k])
    agree = float((x == y).mean())
    p1, p2 = 100 * (x.mean() + y.mean()) / 2, 100 * np.maximum(x, y).mean()
    rng = np.random.default_rng(20261206)
    bs = []
    for _ in range(4000):
        s = rng.integers(0, len(k), len(k))
        bs.append(100 * np.maximum(x[s], y[s]).mean() - 100 * (x[s].mean() + y[s].mean()) / 2)
    lo, hi = np.percentile(bs, [5, 95])
    print(f"{name}: {len(k)} episodes; run A {100 * x.mean():.1f}, run B {100 * y.mean():.1f}; agreement {100 * agree:.1f}%")
    print(f"  pass@1 {p1:.1f}, pass@2 {p2:.1f}, gain {p2 - p1:+.1f} [90% {lo:+.1f}, {hi:+.1f}]")
    for ax in PLUS:
        m = [j for j, i in enumerate(k) if i[2] == ax]
        if m:
            print(f"    {ax:22s} n {len(m):3d}  pass@1 {100 * (x[m].mean() + y[m].mean()) / 2:5.1f}  pass@2 {100 * np.maximum(x[m], y[m]).mean():5.1f}")
    if agree > 0.95:
        print(f"(H) {name}: the two runs agree on {100 * agree:.1f}% of episodes -> not independent, not judged")
    else:
        ok = p2 - p1 >= 6 and lo > 0
        print(f"(H) {name}: pass@2 - pass@1 {p2 - p1:+.1f} >= +6 and lower end {lo:+.1f} > 0: {'headroom confirmed' if ok else 'not shown'}")
