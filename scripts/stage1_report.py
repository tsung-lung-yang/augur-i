"""Stage-1 held-out report (LOG-007 section 4). Written and committed before any held-out result.

Reads runs/eval/main/<cond>_s<seed>/{plus,pro}/results.csv (held-out, phase main) and the vanilla
LIBERO dev check (runs/eval/vanilla/<cond>_s<seed>/curve.csv; T0 seed 0 = the T0 learning-curve
point at S in runs/eval/t0_curve_s0/curve.csv), and computes, as registered:
  per-axis success (mean over seeds), Plus mean (7 LIBERO-Plus axes, unweighted)
  floor rule per target X: axes where T0, X-TR and X-TT are all < 5%  -> excluded for X (M1, M4)
  M1  mean over targets (T2, T3, T5) of [mean geometric/task-axis D_TT - mean appearance-axis D_TT],
      D_TT = X-TT - X-TR; also each class and each target; sensitivity: without the camera axis
  M4  for each pair of targets: D_TT(X) - D_TT(Y) on the Plus mean over axes floored for neither
  H1  (T3 only) T3-TR - T3-R on the Plus mean, compared with the same difference on vanilla LIBERO
  descriptive: X-TR - T0 and X-TT - T0 on the Plus mean
CIs: two-level bootstrap (10,000; numpy seed 20261118): seeds resampled with replacement, then
within each drawn seed the episodes of each axis resampled with replacement, the same episode
indices for every condition (paired). 95% percentile intervals. Holm over the family
{M1, M4 x 3 pairs}, with two-sided bootstrap p = 2 min(P(stat <= 0), P(stat >= 0)).
Episodes are matched across conditions by (suite, orig_task, category, task_ids_index, rep);
an episode that errored in any loaded run is dropped for every run (count reported).
Usage
  python scripts/stage1_report.py [--seeds 0,1,2] [--json runs/eval/main/stage1_report.json]
  (prints what is available; the registered verdicts only when every needed run is complete)
"""
import argparse
import collections
import csv
import json
import os

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

p = argparse.ArgumentParser()
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--root", default="runs/eval/main")
p.add_argument("--vanilla", default="runs/eval/vanilla")
p.add_argument("--t0_curve", default="runs/eval/t0_curve_s0/curve.csv")
p.add_argument("--S", type=int, default=30000)
p.add_argument("--B", type=int, default=10000)
p.add_argument("--json", default=None)
args = p.parse_args()
SEEDS = [int(s) for s in args.seeds.split(",")]
TARGETS = ["t2", "t3", "t5"]
CONDS = ["t0"] + [f"{t}_{m}" for t in TARGETS for m in ("tr", "tt")] + ["t3_r"]
APPEAR = ["Camera Viewpoints", "Light Conditions", "Background Textures", "Sensor Noise"]
GEOM = ["Robot Initial States", "Objects Layout", "pro_position"]
REPORT_ONLY = ["Language Instructions"]
PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
AXES = PLUS + ["pro_position"]
FLOOR = 5.0


# ---------------------------------------------------------------- data
def load(c, s):
    rows, complete = {}, True
    for part in ("plus", "pro"):
        f = f"{args.root}/{c}_s{s}/{part}/results.csv"
        if not os.path.exists(f):
            complete = False
            continue
        for r in csv.DictReader(open(f)):
            key = (r["suite"], r["orig_task"], r["task_ids_index"], r["rep"])
            rows.setdefault(r["category"], {})[key] = None if r["success"] == "error" else int(r["success"])
    return rows, complete


runs, complete = {}, {}
for s in SEEDS:
    for c in CONDS:
        r, ok = load(c, s)
        if r:
            runs[(c, s)], complete[(c, s)] = r, ok
if not runs:
    raise SystemExit(f"no held-out results under {args.root} yet")

keys, dropped = {}, 0
for a in AXES:
    sets = [set(k for k, v in r.get(a, {}).items() if v is not None) for r in runs.values() if a in r]
    allk = set().union(*[set(r.get(a, {})) for r in runs.values()])
    if sets:
        keys[a] = sorted(set.intersection(*sets))
        dropped += len(allk) - len(keys[a])

# success arrays: X[a] shape (n_cond, n_seed, n_ep), nan where the run is missing
X = {}
for a, ks in keys.items():
    arr = np.full((len(CONDS), len(SEEDS), len(ks)), np.nan)
    for (c, s), r in runs.items():
        if a in r:
            arr[CONDS.index(c), SEEDS.index(s)] = [r[a][k] for k in ks]
    X[a] = arr


def have(c, seeds=SEEDS):
    return all(complete.get((c, s)) for s in seeds)


# ---------------------------------------------------------------- statistics
rng = np.random.default_rng(20261118)
B, nS = args.B, len(SEEDS)
seed_draw = rng.integers(0, nS, size=(B, nS))
ep_draw = {a: rng.integers(0, X[a].shape[2], size=(B, nS, X[a].shape[2])) for a in X}


def rate_point(a):
    """(n_cond,) success % for axis a: mean over seeds of per-seed rates."""
    return 100 * np.nanmean(np.nanmean(X[a], axis=2), axis=1)


def rate_boot(a):
    """(n_cond, B) bootstrap success % for axis a."""
    arr = X[a]  # (C, S, N)
    sd = seed_draw  # (B, S)
    idx = ep_draw[a]  # (B, S, N): episode indices for the j-th drawn seed
    g = arr[:, sd[:, :, None], idx]  # (C, B, S, N)
    return 100 * np.nanmean(np.nanmean(g, axis=3), axis=2)


P = {a: rate_point(a) for a in X}
BT = {a: rate_boot(a) for a in X}
ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
pval = lambda v: float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
ix = CONDS.index


def stat(fn):
    """fn(rates: dict axis -> array over conditions[, B]) -> scalar or (B,)"""
    pt = fn(P)
    bt = fn(BT)
    return {"est": float(pt), "ci": ci(bt), "p": pval(bt)}


def fmt(d):
    return f"{d['est']:+6.1f}  [{d['ci'][0]:+6.1f}, {d['ci'][1]:+6.1f}]  p={d['p']:.3f}"


def per_seed(c1, c2, axes):
    """paired difference of the axis mean, per seed, plus the number of positive axes (mean over seeds)."""
    out = []
    for j, s in enumerate(SEEDS):
        v = [100 * (np.nanmean(X[a][ix(c1), j]) - np.nanmean(X[a][ix(c2), j])) for a in axes if a in X]
        out.append(round(float(np.mean(v)), 1) if v else None)
    pos = sum(1 for a in axes if a in X and P[a][ix(c1)] - P[a][ix(c2)] > 0)
    return out, pos


rep = {"dropped_episodes": dropped, "seeds": SEEDS}
print(f"=== held-out (phase main), seeds {SEEDS}; episodes dropped for errors: {dropped}")
print(f"{'axis':24s}" + "".join(f"{c:>8s}" for c in CONDS))
for a in AXES:
    if a in P:
        print(f"{a:24s}" + "".join(f"{v:7.1f}%" if v == v else "     n/a" for v in P[a]))
pm = np.nanmean([P[a] for a in PLUS if a in P], axis=0)
print(f"{'Plus mean (7 axes)':24s}" + "".join(f"{v:7.1f}%" if v == v else "     n/a" for v in pm))
inc = [f"{c}_s{s}" for c in CONDS for s in SEEDS if not complete.get((c, s))]
if inc:
    print("  missing or incomplete: " + ", ".join(inc))
rep["rates"] = {a: dict(zip(CONDS, map(float, P[a]))) for a in P}

# floor rule per target
floored = {}
for t in TARGETS:
    floored[t] = [a for a in AXES if a in P and all(P[a][ix(c)] < FLOOR for c in ("t0", f"{t}_tr", f"{t}_tt"))
                  and have("t0") and have(f"{t}_tr") and have(f"{t}_tt")]
print("\n=== floor rule (T0, X-TR, X-TT all < 5%) ===")
for t in TARGETS:
    print(f"  {t.upper()}: excluded {floored[t] or '-'}")
rep["floored"] = floored


def mean_axes(R, c, axes):
    return np.mean([R[a][ix(c)] for a in axes], axis=0)


def dtt(R, t, axes):
    return mean_axes(R, f"{t}_tt", axes) - mean_axes(R, f"{t}_tr", axes)


tests = {}
targets_ok = [t for t in TARGETS if have("t0") and have(f"{t}_tr") and have(f"{t}_tt")]
# ---------------------------------------------------------------- M1
print("\n=== M1: D_TT(geometric/task) - D_TT(appearance), held-out ===")
if len(targets_ok) == len(TARGETS):
    def m1(R, drop=()):
        vals = []
        for t in TARGETS:
            g = [a for a in GEOM if a in R and a not in floored[t] and a not in drop]
            ap = [a for a in APPEAR if a in R and a not in floored[t] and a not in drop]
            vals.append(dtt(R, t, g) - dtt(R, t, ap))
        return np.mean(vals, axis=0)

    tests["M1"] = stat(m1)
    print(f"  M1 (mean of T2, T3, T5):          {fmt(tests['M1'])}")
    for t in TARGETS:
        g = [a for a in GEOM if a in P and a not in floored[t]]
        ap = [a for a in APPEAR if a in P and a not in floored[t]]
        d_int = stat(lambda R: dtt(R, t, g) - dtt(R, t, ap))
        d_g, d_a = stat(lambda R: dtt(R, t, g)), stat(lambda R: dtt(R, t, ap))
        ps_g, pos_g = per_seed(f"{t}_tt", f"{t}_tr", g)
        ps_a, pos_a = per_seed(f"{t}_tt", f"{t}_tr", ap)
        print(f"  {t.upper()} interaction                  {fmt(d_int)}")
        print(f"     D_TT geometric/task {g}: {fmt(d_g)}  per seed {ps_g}, positive axes {pos_g}/{len(g)}")
        print(f"     D_TT appearance:  {fmt(d_a)}  per seed {ps_a}, positive axes {pos_a}/{len(ap)}")
        rep[f"M1_{t}"] = {"interaction": d_int, "geom": d_g, "appear": d_a, "per_seed_geom": ps_g, "per_seed_appear": ps_a}
    sens = stat(lambda R: m1(R, drop=("Camera Viewpoints",)))
    print(f"  sensitivity, without camera:       {fmt(sens)}  (post hoc, LOG-001 section 2)")
    rep["M1_no_camera"] = sens
else:
    print(f"  waiting: needs T0, X-TR, X-TT for X in {TARGETS} in seeds {SEEDS} (complete: {targets_ok})")

# ---------------------------------------------------------------- M4
print("\n=== M4: target x mode interaction on the Plus mean ===")
for i, x in enumerate(TARGETS):
    for y in TARGETS[i + 1:]:
        if x in targets_ok and y in targets_ok:
            ax = [a for a in PLUS if a in P and a not in floored[x] and a not in floored[y]]
            tests[f"M4_{x}_{y}"] = stat(lambda R: dtt(R, x, ax) - dtt(R, y, ax))
            print(f"  D_TT({x.upper()}) - D_TT({y.upper()}): {fmt(tests[f'M4_{x}_{y}'])}")
        else:
            print(f"  {x.upper()} vs {y.upper()}: waiting")

# Holm over {M1, M4 pairs}
if len(tests) == 4:
    order = sorted(tests, key=lambda k: tests[k]["p"])
    m, prev = len(order), 0.0
    print("\n=== Holm over {M1, M4 x 3} ===")
    for r, k in enumerate(order):
        adj = min(1.0, max(prev, (m - r) * tests[k]["p"]))
        prev = adj
        tests[k]["p_holm"] = adj
        print(f"  {k:10s} p={tests[k]['p']:.4f}  Holm p={adj:.4f}  -> {'CI excludes 0' if adj < 0.05 else 'not significant'}")
    v = tests["M1"]
    print(f"  M1 verdict: {'holds (estimate > 0, Holm p < 0.05)' if v['est'] > 0 and v['p_holm'] < 0.05 else 'not established'}")
    m4 = [k for k in tests if k.startswith("M4") and tests[k]["p_holm"] < 0.05]
    print(f"  M4 verdict: {'holds: ' + ', '.join(m4) if m4 else 'not established'}")
rep["tests"] = tests


# ---------------------------------------------------------------- H1 and descriptive
def vanilla_rate(c, s):
    if c == "t0" and s == 0:
        f, pick = args.t0_curve, (lambda r: r["step"] == f"{args.S:06d}")
    else:
        f, pick = f"{args.vanilla}/{c}_s{s}/curve.csv", (lambda r: True)
    if not os.path.exists(f):
        return None
    rows = [r for r in csv.DictReader(open(f)) if pick(r)]
    if len(rows) != 4:
        return None
    return 100 * sum(int(r["successes"]) for r in rows) / sum(int(r["episodes"]) for r in rows)


print("\n=== H1 (T3 only): T3-TR - T3-R ===")
if have("t3_tr") and have("t3_r"):
    h1 = stat(lambda R: mean_axes(R, "t3_tr", PLUS) - mean_axes(R, "t3_r", PLUS))
    ps, pos = per_seed("t3_tr", "t3_r", PLUS)
    van = [(vanilla_rate("t3_tr", s), vanilla_rate("t3_r", s)) for s in SEEDS]
    dv = None if any(a is None or b is None for a, b in van) else float(np.mean([a - b for a, b in van]))
    print(f"  LIBERO-Plus mean: {fmt(h1)}  per seed {ps}, positive axes {pos}/7")
    print(f"  vanilla LIBERO (dev): {'waiting' if dv is None else f'{dv:+.1f}'}")
    if dv is not None:
        print(f"  H1 verdict: {'holds' if h1['est'] > 0 and h1['est'] > dv else 'does not hold'} "
              f"(Plus D > 0 and Plus D > vanilla D, point estimates)")
    rep["H1"] = {"plus": h1, "per_seed": ps, "vanilla_delta": dv}
else:
    print("  waiting for T3-TR and T3-R in every seed")

print("\n=== descriptive: foresight vs no foresight (Plus mean; not a registered test) ===")
for c in CONDS[1:]:
    if have(c) and have("t0"):
        d = stat(lambda R: mean_axes(R, c, PLUS) - mean_axes(R, "t0", PLUS))
        ps, pos = per_seed(c, "t0", PLUS)
        print(f"  {c:6s} - t0: {fmt(d)}  per seed {ps}, positive axes {pos}/7")
        rep[f"desc_{c}_vs_t0"] = d

print("\n=== vanilla LIBERO dev check (sanity, reported only) ===")
for c in CONDS:
    v = [vanilla_rate(c, s) for s in SEEDS]
    print(f"  {c:6s} " + "  ".join("  n/a " if x is None else f"{x:5.1f}%" for x in v))

if args.json:
    json.dump(rep, open(args.json, "w"), indent=1)
    print(f"\nwrote {args.json}")
