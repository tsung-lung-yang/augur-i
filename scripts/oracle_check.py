"""Exploratory (not a registered analysis): is there complementarity between foresight models
beyond seed noise? Uses the pilot's paired episodes (every run is evaluated on the same
episodes with the same seeds), LIBERO-Plus dev only.

For a pair of runs A, B: oracle = success rate if, for each episode, we could pick whichever
of A or B succeeded. oracle gain = oracle - max(rate A, rate B).
The noise reference is the same quantity for two seeds of the SAME condition: any gain there
comes only from training/evaluation randomness. Complementarity between two different
models is only meaningful to the extent its oracle gain exceeds that reference.
Usage: python scripts/oracle_check.py
"""
import csv
import itertools
import os

ROOT = "runs/eval/pilot"
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")


def load(run):
    f = f"{ROOT}/{run}/plus/results.csv"
    if not os.path.exists(f):
        return None
    out = {}
    for r in csv.DictReader(open(f)):
        if r["success"] != "error":
            out[tuple(r[k] for k in KEY)] = int(r["success"])
    return out


runs = {}
for c in ("t0", "t3_tr", "t3_tt", "t3_r", "t5_tr", "t5_tt"):
    for s in (0, 1):
        d = load(f"{c}_s{s}")
        if d:
            runs[f"{c}_s{s}"] = d


def pair(a, b):
    ks = sorted(set(runs[a]) & set(runs[b]))
    ra = 100 * sum(runs[a][k] for k in ks) / len(ks)
    rb = 100 * sum(runs[b][k] for k in ks) / len(ks)
    orc = 100 * sum(max(runs[a][k], runs[b][k]) for k in ks) / len(ks)
    both_fail = 100 * sum(1 for k in ks if runs[a][k] == 0 and runs[b][k] == 0) / len(ks)
    return ra, rb, orc, orc - max(ra, rb), len(ks)


print(f"runs found: {', '.join(sorted(runs))}\n")
print(f"{'pair':28s} {'A':>6s} {'B':>6s} {'oracle':>7s} {'gain':>6s}  n")
print("-- noise reference: two seeds of the same condition --")
for c in ("t0", "t3_tr", "t3_tt", "t3_r", "t5_tr", "t5_tt"):
    if f"{c}_s0" in runs and f"{c}_s1" in runs:
        ra, rb, o, g, n = pair(f"{c}_s0", f"{c}_s1")
        print(f"{c + ' s0 | s1':28s} {ra:6.1f} {rb:6.1f} {o:7.1f} {g:+6.1f}  {n}")
print("-- different models, seed 0 --")
s0 = [r for r in sorted(runs) if r.endswith("_s0")]
for a, b in itertools.combinations(s0, 2):
    ra, rb, o, g, n = pair(a, b)
    print(f"{a[:-3] + ' | ' + b[:-3]:28s} {ra:6.1f} {rb:6.1f} {o:7.1f} {g:+6.1f}  {n}")
