"""Seed diagnostics on the held-out split (exploratory; not a registered test).

For every condition with results, answers: which seed is weakest, where (axis, shift family,
suite) its deficit comes from, whether its training run looked different, and whether the same
seed index is weak across conditions (a shared "seed effect").

Reads (read-only):
  runs/eval/main/<cond>_s<seed>/{plus,pro}/results.csv     held-out episodes
  runs/eval/vanilla/<cond>_s<seed>/curve.csv               vanilla LIBERO dev check
  runs/eval/t0_curve_s0/curve.csv (step S)                  vanilla for T0 seed 0
  runs/queue/logs/train_<cond>_s<seed>.log, runs/queue/stage1/logs/train_<cond>_s<seed>.log

Usage
  python scripts/seed_diag.py [--seeds 0,1,2] [--conds t2_tr,t2_tt] [--last 2000]
"""
import argparse
import csv
import os
import re

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--conds", default=None, help="comma list; default all eight")
p.add_argument("--root", default="runs/eval/main")
p.add_argument("--vanilla", default="runs/eval/vanilla")
p.add_argument("--t0_curve", default="runs/eval/t0_curve_s0/curve.csv")
p.add_argument("--S", type=int, default=30000)
p.add_argument("--logdirs", default="runs/queue/logs,runs/queue/stage1/logs")
p.add_argument("--last", type=int, default=2000, help="training steps averaged at the end")
args = p.parse_args()

SEEDS = [int(s) for s in args.seeds.split(",")]
ALL = ["t0", "t2_tr", "t2_tt", "t3_tr", "t3_tt", "t5_tr", "t5_tt", "t3_r"]
CONDS = args.conds.split(",") if args.conds else ALL
APPEAR = ["Camera Viewpoints", "Light Conditions", "Background Textures", "Sensor Noise"]
GEOM = ["Robot Initial States", "Objects Layout"]
PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
SHORT = {"Background Textures": "Backgr", "Camera Viewpoints": "Camera", "Language Instructions": "Lang",
         "Light Conditions": "Light", "Objects Layout": "Layout", "Robot Initial States": "Init",
         "Sensor Noise": "Noise", "pro_position": "PROpos"}
AXES = PLUS + ["pro_position"]


def load(c, s):
    rows = {}
    for part in ("plus", "pro"):
        f = f"{args.root}/{c}_s{s}/{part}/results.csv"
        if os.path.exists(f):
            for r in csv.DictReader(open(f)):
                key = (r["suite"], r["orig_task"], r["task_ids_index"], r["rep"])
                rows.setdefault(r["category"], {})[key] = None if r["success"] == "error" else int(r["success"])
    return rows


def complete(c, s):
    return all(os.path.exists(f"{args.root}/{c}_s{s}/{p}/results.csv") for p in ("plus", "pro"))


runs = {(c, s): load(c, s) for c in ALL for s in SEEDS if complete(c, s)}
if not runs:
    raise SystemExit(f"no complete held-out runs under {args.root}")

# episodes valid in every loaded run (same matching as stage1_report.py)
keys = {}
for a in AXES:
    sets = [set(k for k, v in r.get(a, {}).items() if v is not None) for r in runs.values() if a in r]
    if sets:
        keys[a] = sorted(set.intersection(*sets))


def rate(c, s, a, suite=None):
    ks = [k for k in keys.get(a, []) if suite is None or k[0] == suite]
    if (c, s) not in runs or not ks:
        return np.nan
    return 100 * np.mean([runs[(c, s)][a][k] for k in ks])


def fam(c, s, axes, suite=None):
    return float(np.mean([rate(c, s, a, suite) for a in axes]))


def seeds_of(c):
    return [s for s in SEEDS if (c, s) in runs]


SUITES = sorted({k[0] for a in PLUS if a in keys for k in keys[a]})


def vanilla(c, s):
    if c == "t0" and s == 0:
        f, pick = args.t0_curve, (lambda r: r["step"] == f"{args.S:06d}")
    else:
        f, pick = f"{args.vanilla}/{c}_s{s}/curve.csv", (lambda r: True)
    if not os.path.exists(f):
        return np.nan
    rows = [r for r in csv.DictReader(open(f)) if pick(r)]
    if len(rows) != 4:
        return np.nan
    return 100 * sum(int(r["successes"]) for r in rows) / sum(int(r["episodes"]) for r in rows)


PAT = re.compile(r"step:(\S+)[^\n]*?loss:([\d.]+)[^\n]*?grdn:([\d.]+)")


def parse_step(x):
    x = x.strip().upper()
    mul = 1
    if x.endswith("K"):
        x, mul = x[:-1], 1000
    elif x.endswith("M"):
        x, mul = x[:-1], 1_000_000
    try:
        return float(x) * mul
    except ValueError:
        return None


def train_log(c, s):
    """(mean loss, mean grad norm) over the last --last steps, or None. T0 s0 came from the curve run."""
    import glob
    files = [os.path.join(d, f"train_{c}_s{s}.log") for d in args.logdirs.split(",")]
    if (c, s) == ("t0", 0):  # the T0 learning-curve run (LOG-004) was started outside the queues
        files += sorted(glob.glob("runs/train/t0_curve_s0/*.log") + glob.glob("runs/queue/logs/*t0_curve*.log")
                        + glob.glob("runs/*t0_curve*.log") + glob.glob("runs/logs/*t0_curve*.log"))
    for f in files:
            if not os.path.exists(f):
                continue
            pts = []
            for m in PAT.finditer(open(f, errors="replace").read()):
                st = parse_step(m.group(1))
                if st is not None:
                    pts.append((st, float(m.group(2)), float(m.group(3))))
            if not pts:
                continue
            if (c, s) == ("t0", 0):
                pts = [q for q in pts if q[0] <= args.S]
            end = max(q[0] for q in pts)
            tail = [q for q in pts if q[0] > end - args.last]
            return np.mean([q[1] for q in tail]), np.mean([q[2] for q in tail]), int(end)
    return None


def f1(x):
    return "   -  " if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:6.1f}"


def d1(x):
    return "   -  " if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+6.1f}"


print(f"complete runs: {len(runs)}; episodes per axis: " +
      ", ".join(f"{SHORT[a]} {len(keys[a])}" for a in AXES if a in keys))

# ------------------------------------------------------------------ 1. per seed, per axis
print("\n=== 1. per seed: Plus mean, families, axes (success %) ===")
hdr = f"{'run':12s}{'Plus':>7s}{'Appear':>7s}{'Geom':>7s}" + "".join(f"{SHORT[a]:>7s}" for a in AXES) + f"{'vanil':>7s}"
print(hdr)
for c in CONDS:
    for s in seeds_of(c):
        print(f"{c + '_s' + str(s):12s}{f1(fam(c, s, PLUS))} {f1(fam(c, s, APPEAR))} {f1(fam(c, s, GEOM))}"
              + "".join(" " + f1(rate(c, s, a)) for a in AXES) + " " + f1(vanilla(c, s)))
    ss = seeds_of(c)
    if len(ss) > 1:
        pm = [fam(c, s, PLUS) for s in ss]
        print(f"{'  range':12s}{f1(max(pm) - min(pm))}")

# ------------------------------------------------------------------ 2. weakest seed and where
print("\n=== 2. weakest seed per condition: deficit vs the mean of its other seeds ===")
print("(negative = the weak seed is lower; axes sorted by deficit; families and suites below)")
for c in CONDS:
    ss = seeds_of(c)
    if len(ss) < 2:
        continue
    pm = {s: fam(c, s, PLUS) for s in ss}
    w = min(pm, key=pm.get)
    others = [s for s in ss if s != w]

    def gap(fn):
        return fn(w) - np.mean([fn(s) for s in others])
    ax = sorted(((SHORT[a], gap(lambda s: rate(c, s, a))) for a in AXES if a in keys), key=lambda t: t[1])
    print(f"\n{c}: weakest s{w} (Plus {pm[w]:.1f} vs others {np.mean([pm[s] for s in others]):.1f}, "
          f"gap {gap(lambda s: pm[s]):+.1f})")
    print("  axes:     " + "  ".join(f"{n} {v:+.1f}" for n, v in ax))
    print(f"  families: appearance {gap(lambda s: fam(c, s, APPEAR)):+.1f}  geometric {gap(lambda s: fam(c, s, GEOM)):+.1f}"
          f"  language {gap(lambda s: rate(c, s, 'Language Instructions')):+.1f}")
    print("  suites (Plus 7 axes): " + "  ".join(f"{su.replace('libero_', '')} {gap(lambda s: fam(c, s, PLUS, su)):+.1f}"
                                                for su in SUITES))
    neg = sum(1 for _, v in ax if v < 0)
    print(f"  spread: {neg}/{len(ax)} axes lower -> {'broad (whole model)' if neg >= len(ax) - 1 else 'mixed'}")

# ------------------------------------------------------------------ 3. vs T0, leave one out
print("\n=== 3. vs T0 on the Plus mean: per seed and leave-one-seed-out ===")
if seeds_of("t0"):
    for c in CONDS:
        if c == "t0":
            continue
        ss = [s for s in seeds_of(c) if s in seeds_of("t0")]
        if not ss:
            continue
        d = {s: fam(c, s, PLUS) - fam("t0", s, PLUS) for s in ss}
        loo = "" if len(ss) < 3 else "  leave-out: " + " / ".join(
            f"-s{s} {np.mean([d[t] for t in ss if t != s]):+.1f}" for s in ss)
        print(f"{c:7s} per seed " + ", ".join(f"s{s} {d[s]:+.1f}" for s in ss) +
              f"  mean {np.mean(list(d.values())):+.1f}{loo}")

# ------------------------------------------------------------------ 4. shared seed effect
print("\n=== 4. shared seed effect: each seed's Plus mean minus the condition mean, by seed index ===")
print("(if one seed index is low in most conditions, the weakness is shared: data order / init, not the method)")
full = [c for c in CONDS if len(seeds_of(c)) == len(SEEDS)]
dev = {s: [fam(c, s, PLUS) - np.mean([fam(c, t, PLUS) for t in SEEDS]) for c in full] for s in SEEDS}
print(f"{'seed':6s}" + "".join(f"{c:>8s}" for c in full) + f"{'mean':>8s}{'#low':>6s}")
for s in SEEDS:
    low = sum(1 for c in full if min(SEEDS, key=lambda t: fam(c, t, PLUS)) == s)
    print(f"s{s:<5d}" + "".join(f"{v:+8.1f}" for v in dev[s]) + f"{np.mean(dev[s]) if full else np.nan:+8.1f}{low:6d}")

# ------------------------------------------------------------------ 5. training logs
print(f"\n=== 5. training logs: mean loss and grad norm over the last {args.last} steps ===")
print("(within a condition, similar losses with different scores = training loss does not predict robustness)")
print(f"{'run':12s}{'loss':>9s}{'grdn':>9s}{'end':>8s}{'Plus':>8s}")
for c in CONDS:
    for s in seeds_of(c):
        t = train_log(c, s)
        print(f"{c + '_s' + str(s):12s}" + (f"{t[0]:9.4f}{t[1]:9.3f}{t[2]:8d}" if t else f"{'not found':>26s}")
              + f"{fam(c, s, PLUS):8.1f}")
