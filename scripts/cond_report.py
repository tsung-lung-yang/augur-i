"""Conditional analysis report (E3, E4, E8, E9 per-suite / per-axis error; LOG-010 Section 2).

Input: runs/eval/cond/<t>_tt_s0/plus (dev pilot list, logged with eval_plan.py --fs_log), the
TR and TT dev results of the pilot (runs/eval/pilot/<t>_{tr,tt}_s0/plus), and T0 dev seeds.
Per episode (TT's own run):
  err_all    mean imagination error over the calls whose 1 s future was seen before the end
  err_early  mean over the first 4 such calls (the first 2 s; before trajectories diverge much,
             so less affected by "failing episodes drift off and then imagine badly")
Registered readouts (exploratory, one seed, dev):
  E3 (a) initial-state axis error vs the other axes
     (b) initial-state axis, split at the median err_early: TT-fail-and-TR-success rate, high vs low
     (c) error by time since the start of the episode
  E4    lowest-error half (err_early, all axes): TT - TR success, with a bootstrap 95% interval
  per-suite and per-axis error tables (E8, E9)
  reproducibility: agreement of the logged TT run with the pilot's TT dev run (same episodes, seeds)
Usage: python scripts/cond_report.py [--targets t2,t3,t5]
"""
import argparse
import csv
import glob
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--targets", default="t2,t3,t5")
p.add_argument("--root", default="runs/eval/cond")
args = p.parse_args()
SUMMARY = {}  # per target: E3a, E3b, E4 booleans -> <root>/summary.json (read by choose_candidate.py)
PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
SH = dict(zip(PLUS, ["Backgr", "Camera", "Lang", "Light", "Layout", "Init", "Noise"]))
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
INIT = "Robot Initial States"
rng = np.random.default_rng(20261128)


def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in PLUS}


def boot(x, n=2000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def episodes(t):
    d = f"{args.root}/{t}_tt_s0/plus"
    if not os.path.exists(f"{d}/results.csv"):
        return None
    rows = [r for r in csv.DictReader(open(f"{d}/results.csv")) if r["category"] in PLUS and r["success"] != "error"]
    logs = {}
    for f in glob.glob(f"{d}/*/fslog/c*.npz"):
        suite = f.split("/")[-3]
        logs[(suite, int(os.path.basename(f)[1:5]))] = dict(np.load(f))
    eps, miss = [], 0
    for r in rows:
        L = logs.get((r["suite"], int(r["chunk"])))
        if L is None:
            miss += 1
            continue
        j = int(r["slot"])
        err, step = L["err"][:, j], L["step"]
        end = None
        for k in ("done", "success"):
            if k in L and L[k].shape[0] > j and L[k][j].any():
                end = int(np.argmax(L[k][j]))
                break
        ok = ~np.isnan(err)
        if end is not None:
            ok &= step + 10 <= end
        e = err[ok]
        t_rel = step[ok]
        eps.append({"key": tuple(r[k] for k in KEY), "suite": r["suite"], "axis": r["category"],
                    "succ": int(r["success"]), "err_all": float(e.mean()) if len(e) else np.nan,
                    "err_early": float(e[:4].mean()) if len(e) else np.nan, "e": e, "t": t_rel})
    return eps, miss


for t in args.targets.split(","):
    got = episodes(t)
    print(f"\n==================== {t.upper()}-TT seed 0 (dev, logged) ====================")
    if got is None:
        print("  not evaluated yet")
        continue
    eps, miss = got
    SUMMARY[t] = {"E3a": False, "E3b": False, "E4": False}
    eps = [e for e in eps if not np.isnan(e["err_early"])]
    print(f"{len(eps)} episodes with errors ({miss} without a log)")
    tt_pilot = load(f"runs/eval/pilot/{t}_tt_s0/plus/results.csv")
    tr = load(f"runs/eval/pilot/{t}_tr_s0/plus/results.csv")
    t0s = [d for d in (load(f"runs/eval/pilot/t0_s{s}/plus/results.csv") for s in (0, 1, 2)) if d]
    if tt_pilot:
        both = [e for e in eps if e["key"] in tt_pilot]
        agree = np.mean([e["succ"] == tt_pilot[e["key"]] for e in both]) if both else np.nan
        print(f"reproducibility: logged TT vs pilot TT dev, same outcome in {100 * agree:.1f}% of {len(both)} episodes")
    # per axis / suite
    print("\nimagination error (cosine distance) by axis: mean episode err_all | err_early | TT success %")
    for a in PLUS:
        g = [e for e in eps if e["axis"] == a]
        if g:
            print(f"  {a:22s} {np.mean([e['err_all'] for e in g]):.4f} | {np.mean([e['err_early'] for e in g]):.4f} | "
                  f"{100 * np.mean([e['succ'] for e in g]):5.1f}  (n {len(g)})")
    print("by suite:")
    for s in sorted({e["suite"] for e in eps}):
        g = [e for e in eps if e["suite"] == s]
        print(f"  {s:16s} {np.mean([e['err_all'] for e in g]):.4f} | {np.mean([e['err_early'] for e in g]):.4f} | "
              f"{100 * np.mean([e['succ'] for e in g]):5.1f}  (n {len(g)})")
    # E3 (a)
    ini = [e["err_early"] for e in eps if e["axis"] == INIT]
    oth = [e["err_early"] for e in eps if e["axis"] != INIT]
    if ini and oth:
        diff = np.mean(ini) - np.mean(oth)
        bd = [np.mean(rng.choice(ini, len(ini))) - np.mean(rng.choice(oth, len(oth))) for _ in range(2000)]
        rank = sorted(PLUS, key=lambda a: -np.mean([e["err_early"] for e in eps if e["axis"] == a] or [-1]))
        print(f"\nE3 (a) initial-state minus other axes (err_early): {diff:+.4f} [{np.percentile(bd, 2.5):+.4f}, "
              f"{np.percentile(bd, 97.5):+.4f}]; initial-state rank {rank.index(INIT) + 1}/7 -> "
              f"{'holds' if np.percentile(bd, 2.5) > 0 else 'not shown'}")
        SUMMARY[t]["E3a"] = bool(np.percentile(bd, 2.5) > 0)
    # E3 (b)
    if tr:
        g = [e for e in eps if e["axis"] == INIT and e["key"] in tr]
        if len(g) >= 10:
            med = np.median([e["err_early"] for e in g])
            hi = [e for e in g if e["err_early"] > med]
            lo = [e for e in g if e["err_early"] <= med]
            harm = lambda G: 100 * np.mean([(e["succ"] == 0) and (tr[e["key"]] == 1) for e in G])
            d = lambda G: 100 * np.mean([e["succ"] - tr[e["key"]] for e in G])
            print(f"E3 (b) initial-state axis, err_early above vs below median: TT-fail-TR-success "
                  f"{harm(hi):.1f}% vs {harm(lo):.1f}%; TT - TR {d(hi):+.1f} vs {d(lo):+.1f} -> "
                  f"{'holds' if harm(hi) > harm(lo) else 'not shown'} (n {len(hi)}, {len(lo)})")
            SUMMARY[t]["E3b"] = bool(harm(hi) > harm(lo))
    else:
        print("E3 (b) no TR dev run for this target (compared with T0 below only)")
    # E3 (c)
    bins = [(0, 20), (20, 40), (40, 80), (80, 160), (160, 10 ** 6)]
    for name, G in (("initial-state", [e for e in eps if e["axis"] == INIT]), ("all axes", eps)):
        row = []
        for lo_, hi_ in bins:
            v = np.concatenate([e["e"][(e["t"] >= lo_) & (e["t"] < hi_)] for e in G]) if G else np.array([])
            row.append(f"{v.mean():.4f}" if len(v) else "  -   ")
        print(f"E3 (c) error by env step {name:14s} " + "  ".join(f"[{a},{b if b < 10 ** 6 else 'end'})={r}" for (a, b), r in zip(bins, row)))
    # E4
    ref = tr if tr else None
    if ref:
        g = [e for e in eps if e["key"] in ref]
        med = np.median([e["err_early"] for e in g])
        low = [e["succ"] - ref[e["key"]] for e in g if e["err_early"] <= med]
        high = [e["succ"] - ref[e["key"]] for e in g if e["err_early"] > med]
        lo95, hi95 = boot(low)
        print(f"E4 lowest-error half: TT - TR {100 * np.mean(low):+.1f} [{100 * lo95:+.1f}, {100 * hi95:+.1f}] "
              f"(highest-error half {100 * np.mean(high):+.1f}) -> {'holds (>= -1)' if 100 * np.mean(low) >= -1 else 'not shown'}")
        SUMMARY[t]["E4"] = bool(100 * np.mean(low) >= -1)
    if t0s:
        g = [e for e in eps if all(e["key"] in d for d in t0s)]
        med = np.median([e["err_early"] for e in g])
        for name, G in (("low", [e for e in g if e["err_early"] <= med]), ("high", [e for e in g if e["err_early"] > med])):
            dd = [e["succ"] - np.mean([d[e["key"]] for d in t0s]) for e in G]
            print(f"   vs T0 mean, {name}-error half: TT - T0 {100 * np.mean(dd):+.1f}")
    s1 = [e["err_early"] for e in eps if e["succ"] == 1]
    s0 = [e["err_early"] for e in eps if e["succ"] == 0]
    if s1 and s0:
        print(f"err_early in successful vs failed TT episodes: {np.mean(s1):.4f} vs {np.mean(s0):.4f}")

import json  # noqa: E402

os.makedirs(args.root, exist_ok=True)
json.dump(SUMMARY, open(f"{args.root}/summary.json", "w"), indent=1)
