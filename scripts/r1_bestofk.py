"""Best-of-k ceiling from the 3 s per-step ceiling runs (LOG-084; CPU, reads files only).
  python scripts/r1_bestofk.py
For each (episode, probe call) the 12 ceiling runs give the eventual success y[k] of each of 4 candidates. Empirical
ceiling for j candidates = mean over items of [mean over j-subsets of max y - mean y]; a beta-binomial fit of the
per-item success counts extrapolates to k = 8 and 16 (candidates are independent policy draws)."""
import csv
import itertools
import sys
from math import lgamma

import numpy as np

sys.path.insert(0, "scripts")
from r1_common import CALLS, KEY, PLUS, R1  # noqa: E402


def run(c, k):
    f = R1 / "ceil" / f"c{c}_k{k}" / "plus" / "results.csv"
    return {tuple(r[q] for q in KEY): int(r["success"]) for r in csv.DictReader(open(f))
            if r["category"] in PLUS and r["success"] != "error"}


R = {(c, k): run(c, k) for c in CALLS for k in range(4)}
eps = sorted(set.intersection(*[set(v) for v in R.values()]))
Y = {c: np.array([[R[(c, k)][e] for k in range(4)] for e in eps], float) for c in CALLS}
allY = np.concatenate([Y[c] for c in CALLS])


def emp(y, j):
    return np.mean([np.mean([yy[list(s)].max() for s in itertools.combinations(range(4), j)]) - yy.mean() for yy in y])


s = allY.sum(1).astype(int)


def ll(a, b):
    B = lambda x, y: lgamma(x) + lgamma(y) - lgamma(x + y)  # noqa: E731
    return sum(B(a + si, b + 4 - si) - B(a, b) for si in s)


grid = np.exp(np.linspace(np.log(0.02), np.log(20), 60))
a, b = max(((x, y) for x in grid for y in grid), key=lambda t: ll(*t))
P = np.random.default_rng(0).beta(a, b, 200000)
G = lambda k: 100 * (np.mean(1 - (1 - P) ** k) - np.mean(P))  # noqa: E731
print(f"items {len(allY)} (episodes {len(eps)} x calls {len(CALLS)}); outcomes differ in "
      f"{100 * np.mean(allY.min(1) != allY.max(1)):.1f}%")
print("empirical ceiling:", ", ".join(f"j={j} {100 * emp(allY, j):+.1f}" for j in (1, 2, 3, 4)))
print(f"beta-binomial a={a:.3f} b={b:.3f}; model:", ", ".join(f"k={k} {G(k):+.1f}" for k in (2, 4, 8, 16)))
for c in CALLS:
    print(f"  call {c}: empirical best of 4 {100 * emp(Y[c], 4):+.1f}")
