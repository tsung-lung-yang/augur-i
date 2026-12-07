"""Per-step ceiling and S6 (LOG-066). CPU. Reads the 12 runs of r1_ceiling.py; writes the report to stdout and the
numbers to runs/r1/ceiling.json (read by r1_decide.py).

Per episode e and probe call c, y[k] = eventual success when candidate k (k = 0..3) is executed at call c and the plain
policy everywhere else (k = 0 is the plain episode itself). Candidate-level readings at call c come from the run k = 0
(they are the same in all four runs before the forced choice; checked through the candidates' first actions).
Registered (LOG-066):
  (CEIL)  G_step = 100 x mean over (e, c) of [max_k y - mean_k y], the gain of a perfect choice at one call over a
          random one. >= +3 -> per-step selection is worth pursuing; < +3 -> it stops (design D4 on 12/11).
  (TIME)  among calls whose candidates' outcomes differ: AUC over (succeeding, failing) candidate pairs of the
          progress read at 1, 2 and 3 s of open-loop lookahead (success within the lookahead counts as highest);
          the first horizon with AUC >= 0.60.
  (S6-x)  for scorer x in prog1, prog2, prog3 (progress at 1/2/3 s) and fs (1 s foresight error, lower is better):
          G_x = 100 x mean over (e, c) of [y[top_x] - mean_k y]; capture rho_x = G_x / G_step; predicted gate gain
          = rho_x x 11.1 (the T2 pass@2 headroom, LOG-065); a gate may run only if >= +3.
  (CRIT)  m = mean over the 4 candidates of the 1 s foresight error (the direction-3 signal); AUC of m for "the
          candidates' outcomes differ" over (e, c) >= 0.60 -> critical moments are identifiable.
  (CRIT-S6) prog1 within calls with m >= theta, theta = median of m over all calls of the direction-B gate's sel run
          (its plog; the ceiling's own median if that log is missing): predicted gate gain >= +3.
Descriptive: per-call share of differing outcomes; G_any = 100 x (mean_e max_{c,k} y - plain success); determinism
checks; 90% bootstrap intervals over episodes (seed 20261208)."""
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

from r1_common import CALLS, HEADROOM, KEY, PLUS, R1

OUT = R1 / "ceil"


def run_data(c, k):
    d = OUT / f"c{c}_k{k}" / "plus"
    if not (d / "results.csv").exists():
        return None
    rows = [r for r in csv.DictReader(open(d / "results.csv")) if r["category"] in PLUS and r["success"] != "error"]
    logs = {}
    for f in glob.glob(f"{d}/*/plog/c*.npz"):
        suite = f.split("/")[-3]
        z = np.load(f)
        logs[(suite, int(os.path.basename(f)[1:5]))] = None if "missing" in z.files else {q: z[q] for q in z.files}
    out = {}
    for r in rows:
        lg = logs.get((r["suite"], int(r["chunk"])))
        s = int(r["slot"])
        cand = None if lg is None else {q: lg[q][0][s] for q in ("prog", "succ", "fsd", "a0")}
        out[tuple(r[q] for q in KEY)] = (int(r["success"]), cand)
    return out


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    p, n = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None, :]
    return float(((p > n) + 0.5 * (p == n)).mean())


R = {(c, k): run_data(c, k) for c in CALLS for k in range(4)}
missing = [ck for ck, v in R.items() if v is None]
if missing:
    print(f"per-step ceiling: not complete (missing runs {missing})")
    json.dump({"complete": False}, open(R1 / "ceiling.json", "w"))
    raise SystemExit(0)
eps = sorted(set.intersection(*[set(v) for v in R.values()]))
# items: one per (episode, call) with y (4,) and the candidate readings (or None if the call was never reached)
items, det_a0, det_plain = [], [], []
for e in eps:
    det_plain.append(len({R[(c, 0)][e][0] for c in CALLS}) == 1)
    for c in CALLS:
        y = np.array([R[(c, k)][e][0] for k in range(4)], float)
        cand = R[(c, 0)][e][1]
        if cand is not None:
            others = [R[(c, k)][e][1] for k in range(1, 4)]
            det_a0.append(all(o is not None and np.abs(o["a0"] - cand["a0"]).max() < 1e-4 for o in others))
        items.append({"e": e, "c": c, "y": y, "cand": cand})
ep_index = {e: i for i, e in enumerate(eps)}


def top(cand, x):
    if x == "fs":
        s = -cand["fsd"] + 10.0 * cand["succ"][:, 0]
    else:
        h = int(x[-1]) - 1
        s = cand["prog"][:, h] + 10.0 * cand["succ"][:, h]
    return int(np.argmax(s))


def gains(sub, x=None):
    """Per-episode sums and counts of the single-call gain (perfect choice if x is None, else scorer x)."""
    g = np.zeros(len(eps))
    n = np.zeros(len(eps))
    for it in sub:
        y = it["y"]
        if x is not None and it["cand"] is None:
            v = 0.0  # never reached: every candidate leads to the same outcome
        else:
            v = (y.max() if x is None else y[top(it["cand"], x)]) - y.mean()
        g[ep_index[it["e"]]] += v
        n[ep_index[it["e"]]] += 1
    return g, n


rng = np.random.default_rng(20261208)
BS = [rng.integers(0, len(eps), len(eps)) for _ in range(4000)]


def mean_ci(g, n):
    m = 100 * g.sum() / max(n.sum(), 1)
    bs = [100 * g[i].sum() / max(n[i].sum(), 1) for i in BS]
    lo, hi = np.percentile(bs, [5, 95])
    return m, lo, hi


res = {"complete": True, "episodes": len(eps)}
plain = 100 * np.mean([R[(CALLS[0], 0)][e][0] for e in eps])
differ = [it for it in items if it["y"].min() != it["y"].max()]
print(f"per-step ceiling (direction-B model): {len(eps)} episodes x {len(CALLS)} probe calls (calls {CALLS}); plain success {plain:.1f}")
print(f"  determinism: candidates identical across the 4 forced runs at {100 * np.mean(det_a0):.1f}% of reached calls; "
      f"plain episode identical across the 3 probe-call runs for {100 * np.mean(det_plain):.1f}% of episodes")
for c in CALLS:
    sub = [it for it in items if it["c"] == c]
    print(f"  call {c:2d}: outcomes differ at {100 * np.mean([it['y'].min() != it['y'].max() for it in sub]):5.1f}% of episodes; "
          f"reached {100 * np.mean([it['cand'] is not None for it in sub]):5.1f}%")
g, n = gains(items)
G, lo, hi = mean_ci(g, n)
res.update(G_step=G, G_step_lo=lo, G_step_hi=hi, differ_share=len(differ) / len(items))
G_any = 100 * np.mean([max(R[(c, k)][e][0] for c in CALLS for k in range(4)) for e in eps]) - plain
print(f"  descriptive: G_any (best of all 12 forced runs) {G_any:+.1f}")
print(f"(CEIL) perfect single-call gain G_step {G:+.1f} [90% {lo:+.1f}, {hi:+.1f}] >= +3: {'holds' if G >= 3 else 'not shown'}")
# timing
reach = [it for it in differ if it["cand"] is not None]
A = {}
for h in (1, 2, 3):
    pos, neg = [], []
    for it in reach:
        s = it["cand"]["prog"][:, h - 1] + 10.0 * it["cand"]["succ"][:, h - 1]
        pos += [s[k] for k in range(4) if it["y"][k] == 1]
        neg += [s[k] for k in range(4) if it["y"][k] == 0]
    A[h] = auc(pos, neg)
pos = [-it["cand"]["fsd"][k] for it in reach for k in range(4) if it["y"][k] == 1]
neg = [-it["cand"]["fsd"][k] for it in reach for k in range(4) if it["y"][k] == 0]
A["fs"] = auc(pos, neg)
first = next((f"{h} s" for h in (1, 2, 3) if A[h] >= 0.60), "none")
res.update(auc_1s=A[1], auc_2s=A[2], auc_3s=A[3], auc_fs=A["fs"], first_horizon=first, n_differ_reached=len(reach))
print(f"(TIME) {len(reach)} reached calls with differing outcomes; AUC of progress for the eventual outcome: "
      f"1 s {A[1]:.3f}, 2 s {A[2]:.3f}, 3 s {A[3]:.3f}; foresight error (1 s) {A['fs']:.3f}")
print(f"(TIME) first horizon with AUC >= 0.60: {first}")
# S6
for x in ("prog1", "prog2", "prog3", "fs"):
    gx, nx = gains(items, x)
    Gx, lx, hx = mean_ci(gx, nx)
    rho = Gx / G if G > 0 else float("nan")
    pred = rho * HEADROOM if G > 0 else float("nan")
    res[f"S6_{x}"] = {"G": Gx, "lo": lx, "hi": hx, "rho": rho, "pred": pred}
    print(f"(S6-{x}) single-call gain {Gx:+.1f} [90% {lx:+.1f}, {hx:+.1f}]; capture {rho:.2f}; predicted gate gain "
          f"{pred:+.1f} >= +3: {'holds' if pred >= 3 else 'not shown'}")
# critical moments
reached = [it for it in items if it["cand"] is not None]
m = {id(it): float(np.mean(it["cand"]["fsd"])) for it in reached}
A_m = auc([m[id(it)] for it in reached if it["y"].min() != it["y"].max()],
          [m[id(it)] for it in reached if it["y"].min() == it["y"].max()])
theta, src = None, "the direction-B gate's sel plog"
fs = []
for f in glob.glob("runs/eval/bgate/sel/plus/*/plog/c*.npz"):
    z = np.load(f)
    if "fsd" in z.files:
        fs.append(z["fsd"].mean(-1).ravel())
if fs:
    theta = float(np.median(np.concatenate(fs)))
else:
    theta, src = float(np.median(list(m.values()))) if m else float("nan"), "the ceiling's own calls (the sel plog is missing)"
hi_items = [it for it in items if it["cand"] is not None and m[id(it)] >= theta]
gh, nh = gains(hi_items)
gp, npp = gains(hi_items, "prog1")
Gh = 100 * gh.sum() / max(nh.sum(), 1)
Gp = 100 * gp.sum() / max(npp.sum(), 1)
pred_hi = (Gp / Gh) * HEADROOM if Gh > 0 else float("nan")
res.update(auc_m=A_m, theta=theta, theta_source=src, n_hi=len(hi_items), G_step_hi=Gh, S6_prog1_hi=Gp, pred_hi=pred_hi)
print(f"(CRIT) AUC of the direction-3 signal for differing outcomes {A_m:.3f} >= 0.60: {'holds' if A_m >= 0.60 else 'not shown'}")
print(f"(CRIT-S6) prog1 at the {len(hi_items)} calls with signal >= {theta:.4f} (median of {src}): perfect {Gh:+.1f}, "
      f"prog1 {Gp:+.1f}; predicted gate gain {pred_hi:+.1f} >= +3: {'holds' if pred_hi >= 3 else 'not shown'}")
json.dump(res, open(R1 / "ceiling.json", "w"), indent=1, default=float)
