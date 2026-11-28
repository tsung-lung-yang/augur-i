"""D-line diagnostics: does test-time imagination (TT) add anything that training-time
foresight (TR) lacks, beyond luck, and could a gate know in advance when to use it?
Exploratory (registered as such in LOG-008). Read-only; CPU only; a few minutes.

Uses paired episodes: every run is evaluated on the same variants with the same seeds.
For each target X (t2, t3, t5) and seed s, with TR = X-TR seed s and TT = X-TT seed s:

  1. Unique successes: share of episodes where TT succeeds and TR fails (and the reverse),
     overall and per axis.
  2. Luck-corrected ceiling of per-episode switching:
        gain(A, B)   = oracle(A, B) - max(rate A, rate B)
                       (oracle = success if either succeeds)
        noise gain   = mean gain over pairs of different seeds of the SAME condition
                       (X-TR vs X-TR and X-TT vs X-TT); this part is luck only
        excess       = gain(TR, TT) - noise gain
        ceiling      = max(rate TR, rate TT) + excess, reported minus T0 of the same seed.
     A ceiling below +5 means switching alone cannot reach tier 1 (LOG-008).
  3. Consistency: are "TT wins" (TT success, TR fail) the same episodes across seeds and
     targets? phi correlation of the win indicators, against a null that shuffles episodes
     within each axis (1,000 shuffles). Consistent = predictable in principle.
  4. Predictability with information available before acting (axis, task, suite, LIBERO-Plus
     difficulty): estimate TT - TR per cell on the other seeds, use TT only where the estimate
     is positive, score the held-out seed. Compared with always-TR and always-TT.
Each part is repeated on the pilot's dev-split results (T3, T5; seeds 0, 1) to check that a
pattern replicates across splits.

Rule (LOG-008): these held-out analyses set direction only. Any gate threshold or rule is
fitted on the dev split; held-out data is used once, for the final confirmation.

Usage
  python scripts/d_line_diag.py [--seeds 0,1,2] [--shuffles 1000]
"""
import argparse
import csv
import itertools
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--main", default="runs/eval/main")
p.add_argument("--pilot", default="runs/eval/pilot")
p.add_argument("--index", default="env/libero_plus_index.csv")
p.add_argument("--shuffles", type=int, default=1000)
p.add_argument("--rng", type=int, default=20261127)
args = p.parse_args()

KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
SHORT = {"Background Textures": "Backgr", "Camera Viewpoints": "Camera", "Language Instructions": "Lang",
         "Light Conditions": "Light", "Objects Layout": "Layout", "Robot Initial States": "Init",
         "Sensor Noise": "Noise"}
TARGETS = ["t2", "t3", "t5"]
rng = np.random.default_rng(args.rng)

DIFF = {}
if os.path.exists(args.index):
    for r in csv.DictReader(open(args.index)):
        DIFF[(r["suite"], r["task_ids_index"])] = r.get("difficulty") or "?"


def load(root, run):
    f = f"{root}/{run}/plus/results.csv"
    if not os.path.exists(f):
        return None
    out = {}
    for r in csv.DictReader(open(f)):
        if r["success"] != "error" and r["category"] in PLUS:
            out[tuple(r[k] for k in KEY)] = int(r["success"])
    return out


def analyse(root, seeds, label):
    runs = {}
    for c in ["t0"] + [f"{t}_{m}" for t in TARGETS for m in ("tr", "tt")]:
        for s in seeds:
            d = load(root, f"{c}_s{s}")
            if d:
                runs[(c, s)] = d
    if not runs:
        print(f"\n##### {label}: no results under {root}")
        return
    keys = sorted(set.intersection(*[set(d) for d in runs.values()]))
    axis_of = np.array([k[2] for k in keys])
    V = {rs: np.array([runs[rs][k] for k in keys]) for rs in runs}
    print(f"\n##### {label}: {len(runs)} runs, {len(keys)} common episodes")

    def rate(v, mask=None):
        return 100 * (v.mean() if mask is None else v[mask].mean())

    def gain(a, b):
        return 100 * np.maximum(a, b).mean() - max(rate(a), rate(b))

    tg = [t for t in TARGETS if any((f"{t}_tr", s) in V for s in seeds) and any((f"{t}_tt", s) in V for s in seeds)]

    # 1. unique successes
    print("\n=== 1. unique successes (% of episodes): TT-only / TR-only, overall then per axis ===")
    for t in tg:
        for s in seeds:
            if (f"{t}_tr", s) not in V or (f"{t}_tt", s) not in V:
                continue
            tr, tt = V[(f"{t}_tr", s)], V[(f"{t}_tt", s)]
            win, loss = (tt == 1) & (tr == 0), (tr == 1) & (tt == 0)
            ax = "  ".join(f"{SHORT[a]} {rate(win, axis_of == a):.0f}/{rate(loss, axis_of == a):.0f}" for a in PLUS)
            print(f"{t} s{s}: TT-only {rate(win):4.1f}  TR-only {rate(loss):4.1f}   | {ax}")

    # 2. luck-corrected ceiling
    print("\n=== 2. luck-corrected ceiling of per-episode switching (Plus, percentage points) ===")
    print(f"{'':8s}{'TR':>7s}{'TT':>7s}{'gain':>7s}{'noise':>7s}{'excess':>8s}{'ceiling':>9s}{'vs T0':>8s}")
    for t in tg:
        noise = []
        for c in (f"{t}_tr", f"{t}_tt"):
            ss = [s for s in seeds if (c, s) in V]
            noise += [gain(V[(c, a)], V[(c, b)]) for a, b in itertools.combinations(ss, 2)]
        ng = float(np.mean(noise)) if noise else np.nan
        for s in seeds:
            if (f"{t}_tr", s) not in V or (f"{t}_tt", s) not in V:
                continue
            tr, tt = V[(f"{t}_tr", s)], V[(f"{t}_tt", s)]
            g = gain(tr, tt)
            ceil = max(rate(tr), rate(tt)) + (g - ng)
            t0 = rate(V[("t0", s)]) if ("t0", s) in V else np.nan
            print(f"{t} s{s}  {rate(tr):7.1f}{rate(tt):7.1f}{g:7.1f}{ng:7.1f}{g - ng:+8.1f}{ceil:9.1f}{ceil - t0:+8.1f}")
    print("(noise = same gain between two seeds of one condition; excess near 0 = TT adds nothing beyond luck)")

    # 2b. per-axis switching chosen on the other seeds (no oracle, no luck)
    print("\n=== 2b. per-axis switching, mode per axis chosen on the other seeds, scored on this seed ===")
    for t in tg:
        ss = [s for s in seeds if (f"{t}_tr", s) in V and (f"{t}_tt", s) in V]
        if len(ss) < 2:
            continue
        out = []
        for s in ss:
            others = [o for o in ss if o != s]
            use_tt = {a: np.mean([rate(V[(f"{t}_tt", o)], axis_of == a) - rate(V[(f"{t}_tr", o)], axis_of == a)
                                  for o in others]) > 0 for a in PLUS}
            gated = np.where(np.isin(axis_of, [a for a in PLUS if use_tt[a]]), V[(f"{t}_tt", s)], V[(f"{t}_tr", s)])
            t0 = rate(V[("t0", s)]) if ("t0", s) in V else np.nan
            out.append((s, rate(gated) - rate(V[(f"{t}_tr", s)]), rate(gated) - t0,
                        ",".join(SHORT[a] for a in PLUS if use_tt[a]) or "none"))
        print(f"{t}: " + "  ".join(f"s{s} vs TR {d:+.1f}, vs T0 {d0:+.1f} (TT on: {on})" for s, d, d0, on in out))

    # 3. consistency
    print(f"\n=== 3. consistency of TT wins (phi; null = shuffle within axis, {args.shuffles}x) ===")
    wins = {(t, s): (V[(f"{t}_tt", s)] == 1) & (V[(f"{t}_tr", s)] == 0)
            for t in tg for s in seeds if (f"{t}_tr", s) in V and (f"{t}_tt", s) in V}
    groups = [np.where(axis_of == a)[0] for a in PLUS]

    def phi(a, b):
        a, b = a.astype(float), b.astype(float)
        if a.std() == 0 or b.std() == 0:
            return np.nan
        return float(np.corrcoef(a, b)[0, 1])

    def null_p(a, b, obs):
        if np.isnan(obs):
            return np.nan
        cnt = 0
        for _ in range(args.shuffles):
            bb = b.copy()
            for g in groups:
                bb[g] = b[rng.permutation(g)]
            cnt += phi(a, bb) >= obs
        return (cnt + 1) / (args.shuffles + 1)

    rows = []
    for (k1, k2) in itertools.combinations(sorted(wins), 2):
        kind = "same target, other seed" if k1[0] == k2[0] else ("same seed, other target" if k1[1] == k2[1] else "other target and seed")
        o = phi(wins[k1], wins[k2])
        rows.append((kind, f"{k1[0]} s{k1[1]} | {k2[0]} s{k2[1]}", o, null_p(wins[k1], wins[k2], o)))
    for kind in ("same target, other seed", "same seed, other target", "other target and seed"):
        sel = [r for r in rows if r[0] == kind]
        if not sel:
            continue
        print(f"-- {kind}: mean phi {np.nanmean([r[2] for r in sel]):+.3f}; "
              f"{sum(1 for r in sel if r[3] < 0.05)}/{len(sel)} pairs with p < 0.05")
        for _, name, o, pv in sel:
            print(f"   {name:22s} phi {o:+.3f}  p {pv:.3f}")

    # 3b. control: are TT wins special, or just borderline episodes?
    print("\n=== 3b. control: overlap of TT wins with T0 wins over the same TR (other seed) ===")
    print("(T0 win = T0 succeeds where TR fails. If 'TT wins' overlap across seeds only because some")
    print(" episodes are borderline, T0 wins overlap with them about as much as TT wins do.)")
    for t in tg:
        ss = [s for s in seeds if (t, s) in wins]
        tt_phi, t0_phi = [], []
        for a, b in itertools.permutations(ss, 2):
            if ("t0", b) not in V:
                continue
            t0w = (V[("t0", b)] == 1) & (V[(f"{t}_tr", b)] == 0)
            tt_phi.append(phi(wins[(t, a)], wins[(t, b)]))
            t0_phi.append(phi(wins[(t, a)], t0w))
        if tt_phi:
            print(f"{t}: TT win vs TT win (other seed) mean phi {np.nanmean(tt_phi):+.3f} | "
                  f"TT win vs T0 win (other seed) {np.nanmean(t0_phi):+.3f} -> "
                  + ("TT-specific" if np.nanmean(tt_phi) > np.nanmean(t0_phi) + 0.03 else "no more than borderline overlap"))

    # 4. predictability
    print("\n=== 4. gate from pre-action information, fitted on the other seeds (Plus, points vs TR) ===")
    feats = {
        "axis": lambda k: k[2],
        "axis x suite": lambda k: (k[2], k[0]),
        "axis x task": lambda k: (k[2], k[0], k[1]),
        "difficulty": lambda k: DIFF.get((k[0], k[3]), "?"),
        "axis x difficulty": lambda k: (k[2], DIFF.get((k[0], k[3]), "?")),
    }
    if not DIFF:
        feats = {n: f for n, f in feats.items() if "difficulty" not in n}
        print(f"(no {args.index}: difficulty features skipped)")
    for t in tg:
        ss = [s for s in seeds if (f"{t}_tr", s) in V and (f"{t}_tt", s) in V]
        if len(ss) < 2:
            continue
        line = []
        for name, f in feats.items():
            cell = [f(k) for k in keys]
            res = []
            for s in ss:
                others = [o for o in ss if o != s]
                diff = {}
                for i, c in enumerate(cell):
                    diff.setdefault(c, []).append(np.mean([V[(f"{t}_tt", o)][i] - V[(f"{t}_tr", o)][i] for o in others]))
                use = np.array([np.mean(diff[c]) > 0 for c in cell])
                gated = np.where(use, V[(f"{t}_tt", s)], V[(f"{t}_tr", s)])
                res.append(rate(gated) - rate(V[(f"{t}_tr", s)]))
            line.append(f"{name} {np.mean(res):+.1f}")
        always_tt = np.mean([rate(V[(f"{t}_tt", s)]) - rate(V[(f"{t}_tr", s)]) for s in ss])
        print(f"{t}: always-TT {always_tt:+.1f} | " + " | ".join(line))
    print("(positive = the gate beats always-TR on unseen seeds; compare with section 2's ceiling)")


seeds = [int(s) for s in args.seeds.split(",")]
analyse(args.main, seeds, "HELD-OUT (direction only; never fit a gate here)")
analyse(args.pilot, [0, 1], "DEV (pilot; replication check)")
