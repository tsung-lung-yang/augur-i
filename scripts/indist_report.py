"""In-distribution check (LOG-014): is TT fine without perturbation, and is its imagination
more accurate there than under LIBERO-Plus perturbations?

Inputs:
  runs/eval/indist/<t>_tt_s0   vanilla LIBERO goal + spatial, real instruction, imagination logged
                               (eval_lang_removal.py --modes real --fs_log; 10 tasks x 5 initial states)
  runs/eval/lang/<t>_tr_s0, runs/eval/lang/t0_s0   the same episodes from the instruction test (real)
  runs/eval/cond/<t>_tt_s0/plus                     LIBERO-Plus dev, imagination logged (LOG-010)
err_early = mean imagination error over the first 4 counted calls of an episode (LOG-010 2-3).
Registered predictions (exploratory, one seed):
  (a) TT - TR success on vanilla goal + spatial >= -5 points, for at least 2 of the 3 targets
  (b) vanilla err_early is below the LIBERO-Plus err_early of the same suites (goal + spatial),
      for at least 2 of the 3 targets (bootstrap 95% interval of the difference below 0)
  (b') and below the initial-state axis of the same suites, for at least 2 of the 3 targets
Writes runs/eval/indist/summary.json.  Usage: python scripts/indist_report.py
"""
import csv
import glob
import json
import os

import numpy as np

SUITES = ("libero_goal", "libero_spatial")
INIT = "Robot Initial States"
rng = np.random.default_rng(20261129)


def early(err, step, done_row):
    end = int(np.argmax(done_row)) if done_row is not None and done_row.any() else None
    ok = ~np.isnan(err)
    if end is not None:
        ok &= step + 10 <= end
    e = err[ok]
    return float(e[:4].mean()) if len(e) else np.nan


def succ(path):
    if not os.path.exists(path):
        return None
    r = [x for x in csv.DictReader(open(path)) if x["mode"] == "real" and x["suite"] in SUITES]
    n = sum(int(x["episodes"]) for x in r)
    return 100 * sum(int(x["successes"]) for x in r) / n if n else None


def vanilla_err(t, n_real=50, batch=10):
    out = []
    for s in SUITES:
        for f in sorted(glob.glob(f"runs/eval/indist/{t}_tt_s0/{s}_real/fslog/c*.npz")):
            L = dict(np.load(f))
            c = int(os.path.basename(f)[1:5])
            for j in range(L["err"].shape[1]):
                if c * batch + j >= n_real:
                    continue
                d = L["done"][j] if "done" in L else None
                out.append(early(L["err"][:, j], L["step"], d))
    return np.array([x for x in out if not np.isnan(x)])


def plus_err(t):
    d = f"runs/eval/cond/{t}_tt_s0/plus"
    if not os.path.exists(f"{d}/results.csv"):
        return None, None
    logs = {}
    for f in glob.glob(f"{d}/*/fslog/c*.npz"):
        logs[(f.split("/")[-3], int(os.path.basename(f)[1:5]))] = dict(np.load(f))
    allv, ini = [], []
    for r in csv.DictReader(open(f"{d}/results.csv")):
        if r["suite"] not in SUITES or r["success"] == "error":
            continue
        L = logs.get((r["suite"], int(r["chunk"])))
        if L is None:
            continue
        j = int(r["slot"])
        e = early(L["err"][:, j], L["step"], L["done"][j] if "done" in L else None)
        if np.isnan(e):
            continue
        allv.append(e)
        if r["category"] == INIT:
            ini.append(e)
    return np.array(allv), np.array(ini)


def diff_ci(a, b, n=2000):
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan
    m = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return a.mean() - b.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


summary, ca, cb, cbi = {}, 0, 0, 0
t0 = succ("runs/eval/lang/t0_s0/lang.csv")
print(f"T0 vanilla success (goal + spatial, real instruction): {t0}")
for t in ("t2", "t3", "t5"):
    tt, tr = succ(f"runs/eval/indist/{t}_tt_s0/lang.csv"), succ(f"runs/eval/lang/{t}_tr_s0/lang.csv")
    v = vanilla_err(t)
    pa, pi = plus_err(t)
    print(f"\n=== {t.upper()} seed 0")
    if tt is None or tr is None:
        print("  in-distribution runs missing")
        continue
    a_ok = tt - tr >= -5
    ca += a_ok
    print(f"  (a) vanilla success TT {tt:.1f} vs TR {tr:.1f}: {tt - tr:+.1f} -> {'holds' if a_ok else 'not shown'}")
    rec = {"tt": tt, "tr": tr, "a": bool(a_ok)}
    if len(v) and pa is not None:
        d, lo, hi = diff_ci(v, pa)
        di, loi, hii = diff_ci(v, pi)
        b_ok, bi_ok = bool(hi < 0), bool(hii < 0)
        cb += b_ok
        cbi += bi_ok
        print(f"  err_early vanilla {v.mean():.4f} (n {len(v)}) | Plus goal+spatial {pa.mean():.4f} (n {len(pa)}) | "
              f"Plus initial-state {pi.mean() if len(pi) else float('nan'):.4f} (n {len(pi)})")
        print(f"  (b) vanilla - Plus: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] -> {'holds' if b_ok else 'not shown'}")
        print(f"  (b') vanilla - Plus initial-state: {di:+.4f} [{loi:+.4f}, {hii:+.4f}] -> {'holds' if bi_ok else 'not shown'}")
        rec.update({"b": b_ok, "b_init": bi_ok, "err_vanilla": float(v.mean()), "err_plus": float(pa.mean())})
    else:
        print("  imagination-error logs missing (vanilla or LIBERO-Plus)")
    summary[t] = rec
print(f"\nPrediction (a) at least 2 of 3: {ca}/3 -> {'holds' if ca >= 2 else 'not shown'}")
print(f"Prediction (b) at least 2 of 3: {cb}/3 -> {'holds' if cb >= 2 else 'not shown'}")
print(f"Prediction (b') at least 2 of 3: {cbi}/3 -> {'holds' if cbi >= 2 else 'not shown'}")
os.makedirs("runs/eval/indist", exist_ok=True)
json.dump(summary, open("runs/eval/indist/summary.json", "w"), indent=1)
