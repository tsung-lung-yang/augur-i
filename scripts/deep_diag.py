"""Deeper diagnostics on existing results, to guide the remedy search (exploratory; LOG-008).
Read-only, CPU only, about a minute.

  A1  Can the screening be trusted? Dev (pilot list) vs held-out for the 12 checkpoints that have
      both; episode-level standard errors; the chance that a candidate with no real effect
      shows >= +3 over T0 on one dev seed (false advance), and with two seeds.
  A2  Headroom: across all held-out runs, which episodes are never / always / sometimes solved.
      "Sometimes" episodes are where any remedy can gain; never-solved ones need a new capability.
  A3  Where weak seeds lose: per axis x LIBERO-Plus difficulty level, weak seed minus its siblings
      (T3-R s0, T5-TR s0, T5-TT s0), and T0's success by level.
  A4  Training trajectories: loss and gradient norm by phase of training (0-5k, 5-15k, 15-30k
      steps) per run, against the held-out score; does a weak seed look different early?
  A5  Task-level effects: per task, condition minus T0, per seed; are task-level effects
      consistent across seeds (correlation), and which tasks gain or lose in every seed?

Usage: python scripts/deep_diag.py
"""
import csv
import glob
import itertools
import os
import re

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
SH = dict(zip(PLUS, ["Backgr", "Camera", "Lang", "Light", "Layout", "Init", "Noise"]))
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
CONDS = ["t0", "t2_tr", "t2_tt", "t3_tr", "t3_tt", "t5_tr", "t5_tt", "t3_r"]
rng = np.random.default_rng(20261127)


def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in PLUS}


def plus_mean(d, keys):
    return 100 * np.mean([np.mean([d[k] for k in keys if k[2] == a]) for a in PLUS])


HO = {(c, s): load(f"runs/eval/main/{c}_s{s}/plus/results.csv") for c in CONDS for s in (0, 1, 2)}
HO = {k: v for k, v in HO.items() if v}
DEV = {(c, s): load(f"runs/eval/pilot/{c}_s{s}/plus/results.csv") for c in CONDS for s in (0, 1)}
DEV = {k: v for k, v in DEV.items() if v}
hk = sorted(set.intersection(*[set(v) for v in HO.values()]))
dk = sorted(set.intersection(*[set(v) for v in DEV.values()])) if DEV else []
DIFF = {}
if os.path.exists("env/libero_plus_index.csv"):
    for r in csv.DictReader(open("env/libero_plus_index.csv")):
        DIFF[(r["suite"], r["task_ids_index"])] = r.get("difficulty") or "?"
print(f"held-out runs {len(HO)} ({len(hk)} common episodes); dev runs {len(DEV)} ({len(dk)} common episodes)")

# ---------------------------------------------------------------- A1
print("\n=== A1. can single-seed dev screening be trusted? ===")
both = sorted(set(HO) & set(DEV))
if len(both) >= 4:
    dv = np.array([plus_mean(DEV[k], dk) for k in both])
    hv = np.array([plus_mean(HO[k], hk) for k in both])
    rk = lambda x: np.argsort(np.argsort(x))
    print(f"Plus mean, dev vs held-out over {len(both)} checkpoints: Pearson {np.corrcoef(dv, hv)[0, 1]:+.2f}, "
          f"Spearman {np.corrcoef(rk(dv), rk(hv))[0, 1]:+.2f}")
    pairs = [k for k in both if k[0] != "t0" and ("t0", k[1]) in DEV and ("t0", k[1]) in HO]
    dd = np.array([plus_mean(DEV[k], dk) - plus_mean(DEV[("t0", k[1])], dk) for k in pairs])
    hd = np.array([plus_mean(HO[k], hk) - plus_mean(HO[("t0", k[1])], hk) for k in pairs])
    print(f"difference vs T0 (same seed), dev vs held-out over {len(pairs)} pairs: Pearson {np.corrcoef(dd, hd)[0, 1]:+.2f}; "
          f"sign agrees in {int(np.sum(np.sign(dd) == np.sign(hd)))}/{len(pairs)}")
    for k, a, b in zip(pairs, dd, hd):
        print(f"   {k[0]}_s{k[1]}: dev {a:+5.1f}  held-out {b:+5.1f}")


def paired_se(a, b, keys, n=2000):
    """bootstrap SE (episodes resampled within axis) of plus_mean(a) - plus_mean(b)"""
    idx = {ax: np.array([i for i, k in enumerate(keys) if k[2] == ax]) for ax in PLUS}
    va = np.array([a[k] for k in keys]); vb = np.array([b[k] for k in keys])
    out = []
    for _ in range(n):
        m = [np.mean(va[s] - vb[s]) for s in (rng.choice(idx[ax], len(idx[ax])) for ax in PLUS)]
        out.append(100 * np.mean(m))
    return float(np.std(out))


if ("t0", 0) in DEV and ("t3_tr", 0) in DEV:
    se_ep = paired_se(DEV[("t3_tr", 0)], DEV[("t0", 0)], dk)
    sds = []
    for c in CONDS:
        v = [plus_mean(HO[(c, s)], hk) for s in (0, 1, 2) if (c, s) in HO]
        if len(v) == 3:
            sds.append(np.std(v, ddof=1))
    sd_seed = float(np.sqrt(np.mean(np.square(sds)))) if sds else np.nan
    sd1 = np.sqrt(se_ep ** 2 + 2 * sd_seed ** 2)  # candidate seed vs T0 seed, plus episodes
    from math import erf, sqrt
    p1 = 0.5 * (1 - erf(3 / (sd1 * sqrt(2))))
    sd2 = np.sqrt(se_ep ** 2 / 2 + sd_seed ** 2)  # mean of two seeds' differences
    p2 = 0.5 * (1 - erf(3 / (sd2 * sqrt(2))))
    print(f"\nnoise of 'candidate - T0' on the dev list: episodes SE {se_ep:.1f}, seed SD {sd_seed:.1f} "
          f"(held-out, pooled) -> one seed SD {sd1:.1f}, mean of two seeds SD {sd2:.1f}")
    print(f"chance a candidate with NO real effect shows >= +3: one seed {100 * p1:.0f}%, mean of two seeds {100 * p2:.0f}%;"
          f" with 9 candidates expect {9 * p1:.1f} false advances at seed 0")

# ---------------------------------------------------------------- A2
print("\n=== A2. headroom on held-out: episodes never / sometimes / always solved across all runs ===")
V = np.array([[HO[r][k] for k in hk] for r in sorted(HO)])
cnt = V.sum(0)
n = V.shape[0]
ax = np.array([k[2] for k in hk])
t0 = np.mean([V[i] for i, r in enumerate(sorted(HO)) if r[0] == "t0"], axis=0)
print(f"{'axis':10s}{'never':>8s}{'some':>8s}{'always':>8s}{'T0 rate':>9s}{'any run':>9s}  (% of episodes; {n} runs)")
for a in PLUS + ["ALL"]:
    m = (ax == a) if a != "ALL" else np.ones_like(cnt, dtype=bool)
    print(f"{SH.get(a, a):10s}{100 * np.mean(cnt[m] == 0):8.1f}{100 * np.mean((cnt[m] > 0) & (cnt[m] < n)):8.1f}"
          f"{100 * np.mean(cnt[m] == n):8.1f}{100 * np.mean(t0[m]):9.1f}{100 * np.mean(cnt[m] > 0):9.1f}")
print("('some' = solved by some runs only: the room a robustness remedy can use without a new capability)")

# ---------------------------------------------------------------- A3
print("\n=== A3. where weak seeds lose: axis x difficulty (weak seed minus mean of its siblings, points) ===")
if DIFF:
    lv = sorted({DIFF.get((k[0], k[3]), "?") for k in hk})
    weak = [("t3_r", 0, [1, 2]), ("t5_tr", 0, [1, 2]), ("t5_tt", 0, [1, 2])]
    for c, w, sib in weak:
        sib = [s for s in sib if (c, s) in HO]
        if (c, w) not in HO or not sib:
            continue
        print(f"{c} s{w} vs s{','.join(map(str, sib))}:")
        for a in PLUS:
            cells = []
            for l in lv:
                ks = [k for k in hk if k[2] == a and DIFF.get((k[0], k[3]), "?") == l]
                if len(ks) < 5:
                    cells.append(f"L{l}   -  ")
                    continue
                g = 100 * (np.mean([HO[(c, w)][k] for k in ks]) - np.mean([np.mean([HO[(c, s)][k] for k in ks]) for s in sib]))
                cells.append(f"L{l} {g:+5.0f}(n{len(ks)})")
            print(f"   {SH[a]:7s} " + "  ".join(cells))
    print("T0 success by level (mean of seeds):")
    for a in PLUS:
        cells = []
        for l in lv:
            ks = [k for k in hk if k[2] == a and DIFF.get((k[0], k[3]), "?") == l]
            if ks:
                cells.append(f"L{l} {100 * np.mean([np.mean([HO[('t0', s)][k] for k in ks]) for s in (0, 1, 2) if ('t0', s) in HO]):4.0f}")
        print(f"   {SH[a]:7s} " + "  ".join(cells))
else:
    print("(env/libero_plus_index.csv not found)")

# ---------------------------------------------------------------- A4
print("\n=== A4. training trajectories by phase: mean loss / grad norm, vs held-out Plus ===")
PAT = re.compile(r"step:(\S+)[^\n]*?loss:([\d.]+)[^\n]*?grdn:([\d.]+)")


def step_of(x):
    x = x.strip().upper()
    mul = 1000 if x.endswith("K") else 1
    try:
        return float(x.rstrip("K")) * mul
    except ValueError:
        return None


def traj(c, s):
    files = [f"runs/queue/logs/train_{c}_s{s}.log", f"runs/queue/stage1/logs/train_{c}_s{s}.log"]
    if (c, s) == ("t0", 0):
        files += sorted(glob.glob("runs/train/t0_curve_s0/*.log") + glob.glob("runs/queue/logs/*t0_curve*.log"))
    for f in files:
        if os.path.exists(f):
            pts = [(step_of(m.group(1)), float(m.group(2)), float(m.group(3))) for m in PAT.finditer(open(f, errors="replace").read())]
            pts = [p for p in pts if p[0] is not None and p[0] <= 30000]
            if pts:
                return pts
    return None


PH = [(0, 5000), (5000, 15000), (15000, 30001)]
print(f"{'run':11s}" + "".join(f"{'loss ' + str(a // 1000) + '-' + str(b // 1000) + 'k':>13s}" for a, b in PH)
      + "".join(f"{'grdn ' + str(a // 1000) + '-' + str(b // 1000) + 'k':>13s}" for a, b in PH) + f"{'Plus':>7s}")
rows = []
for c in CONDS:
    for s in (0, 1, 2):
        if (c, s) not in HO:
            continue
        t = traj(c, s)
        if not t:
            continue
        ls = [np.mean([p[1] for p in t if a <= p[0] < b]) for a, b in PH]
        gs = [np.mean([p[2] for p in t if a <= p[0] < b]) for a, b in PH]
        pm = plus_mean(HO[(c, s)], hk)
        rows.append((c, s, ls, gs, pm))
        print(f"{c + '_s' + str(s):11s}" + "".join(f"{x:13.4f}" for x in ls) + "".join(f"{x:13.3f}" for x in gs) + f"{pm:7.1f}")
print("within-condition rank correlation with Plus (pooled over conditions with 3 seeds):")
for name, j in [("loss", 2), ("grdn", 3)]:
    for pi, (a, b) in enumerate(PH):
        r = []
        for c in CONDS:
            g = [x for x in rows if x[0] == c]
            if len(g) == 3:
                xv = np.argsort(np.argsort([x[j][pi] for x in g])); yv = np.argsort(np.argsort([x[4] for x in g]))
                r.append(np.corrcoef(xv, yv)[0, 1])
        if r:
            print(f"   {name} {a // 1000}-{b // 1000}k: mean within-condition Spearman {np.nanmean(r):+.2f} over {len(r)} conditions")

# ---------------------------------------------------------------- A5
print("\n=== A5. task-level effects vs T0 (Plus axes pooled per task) ===")
tasks = sorted({(k[0], k[1]) for k in hk})


def task_rate(d, t):
    return 100 * np.mean([d[k] for k in hk if (k[0], k[1]) == t])


for c in CONDS[1:]:
    ss = [s for s in (0, 1, 2) if (c, s) in HO and ("t0", s) in HO]
    if len(ss) < 2:
        continue
    D = np.array([[task_rate(HO[(c, s)], t) - task_rate(HO[("t0", s)], t) for t in tasks] for s in ss])
    cors = [np.corrcoef(D[i], D[j])[0, 1] for i, j in itertools.combinations(range(len(ss)), 2)]
    allpos = [t for i, t in enumerate(tasks) if np.all(D[:, i] > 0)]
    allneg = [t for i, t in enumerate(tasks) if np.all(D[:, i] < 0)]
    mean = D.mean(0)
    best = np.argsort(-mean)[:3]
    worst = np.argsort(mean)[:3]
    print(f"{c:6s} seed-to-seed corr of task effects {np.mean(cors):+.2f}; gains in every seed {len(allpos)}/{len(tasks)} tasks, "
          f"losses in every seed {len(allneg)}/{len(tasks)}")
    print("        best: " + ", ".join(f"{tasks[i][0].replace('libero_', '')}#{tasks[i][1]} {mean[i]:+.0f}" for i in best)
          + " | worst: " + ", ".join(f"{tasks[i][0].replace('libero_', '')}#{tasks[i][1]} {mean[i]:+.0f}" for i in worst))
print("(seed-to-seed corr near 0 = task-level differences are noise; clearly > 0 = some tasks systematically gain/lose)")

# ---------------------------------------------------------------- A6
print("\n=== A6. by suite and on the language axis: condition minus T0 (Plus points), per seed ===")
print("(LIBERO-goal shares one scene across its tasks, so only the instruction tells the goal; E7 in LOG-008)")
suites = sorted({k[0] for k in hk})
t0m = {su: np.mean([100 * np.mean([HO[("t0", s)][k] for k in hk if k[0] == su]) for s in (0, 1, 2) if ("t0", s) in HO]) for su in suites}
t0l = np.mean([100 * np.mean([HO[("t0", s)][k] for k in hk if k[2] == "Language Instructions"]) for s in (0, 1, 2) if ("t0", s) in HO])
print(f"{'cond':7s}" + "".join(f"{su.replace('libero_', ''):>22s}" for su in suites) + f"{'language axis':>24s}")
for c in CONDS[1:]:
    ss = [s for s in (0, 1, 2) if (c, s) in HO]
    cells = []
    for su in suites:
        v = [100 * np.mean([HO[(c, s)][k] for k in hk if k[0] == su]) - t0m[su] for s in ss]
        cells.append(f"{np.mean(v):+5.1f} [{', '.join(f'{x:+.0f}' for x in v)}]")
    lv = [100 * np.mean([HO[(c, s)][k] for k in hk if k[2] == "Language Instructions"]) - t0l for s in ss]
    print(f"{c:7s}" + "".join(f"{x:>22s}" for x in cells) + f"{np.mean(lv):+7.1f} [{', '.join(f'{x:+.0f}' for x in lv)}]")
print("(reference = mean of T0 seeds; brackets = each seed)")

# ---------------------------------------------------------------- A6 (dev replication)
print("\n=== A6-dev. the same on the pilot's dev split (different tasks: goal 0, 2, 4 etc.) ===")
if DEV and ("t0", 0) in DEV:
    dsu = sorted({k[0] for k in dk})
    d0 = {su: np.mean([100 * np.mean([DEV[("t0", s)][k] for k in dk if k[0] == su]) for s in (0, 1) if ("t0", s) in DEV]) for su in dsu}
    dl = np.mean([100 * np.mean([DEV[("t0", s)][k] for k in dk if k[2] == "Language Instructions"]) for s in (0, 1) if ("t0", s) in DEV])
    print(f"{'cond':7s}" + "".join(f"{su.replace('libero_', ''):>18s}" for su in dsu) + f"{'language axis':>20s}")
    for c in CONDS[1:]:
        ss = [s for s in (0, 1) if (c, s) in DEV]
        if not ss:
            continue
        cells = []
        for su in dsu:
            v = [100 * np.mean([DEV[(c, s)][k] for k in dk if k[0] == su]) - d0[su] for s in ss]
            cells.append(f"{np.mean(v):+5.1f} [{', '.join(f'{x:+.0f}' for x in v)}]")
        lv = [100 * np.mean([DEV[(c, s)][k] for k in dk if k[2] == "Language Instructions"]) - dl for s in ss]
        print(f"{c:7s}" + "".join(f"{x:>18s}" for x in cells) + f"{np.mean(lv):+6.1f} [{', '.join(f'{x:+.0f}' for x in lv)}]")
    print("(reference = mean of T0 seeds 0, 1 on dev; a pattern seen on both splits is an independent replication)")
