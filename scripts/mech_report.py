"""Mechanism checks of m_invar, offline (LOG-059). CPU; reads runs/e1_mech/<model>.npz written by
  AUGUR_E1_ONLY=t3_tr_s0,t3_tr_s1,m_invar_t3tr_s0,m_invar_t3tr_s1 AUGUR_E1_VIEWFEAT=1 \
    python scripts/e1_drift.py --run --out runs/e1_mech
(the E1 rows, views and measures of LOG-010/LOG-039, with the prefix features of every view kept).

asens  action-chunk MSE between an image and its appearance view, mean over the 512 rows and the 3 views
probe  representation probe: a ridge classifier (standardised features, 5-fold cross-validation, alpha 10) tells the
       clean prefix features from those of one view; accuracy near 0.5 means the view leaves no linear trace
Registered (LOG-059), for each seed i in {0, 1}, m_invar s_i against T3-TR s_i (its starting recipe):
  (M-3) asens(m_invar) < asens(T3-TR)                  the invariance reaches the actions
  (M-4) probe accuracy on the RandConv view is lower     the backbone features themselves carry less of the view
Descriptive: the jitter and noise views; fsens.
"""
import os

import numpy as np

D = "runs/e1_mech"
VIEWS = ["jitter", "randconv", "noise"]
PAIRS = [("m_invar_t3tr_s0", "t3_tr_s0"), ("m_invar_t3tr_s1", "t3_tr_s1")]


def probe(a, b, folds=5, alpha=10.0, seed=20261205):
    """Grouped cross-validation: the clean and view features of the same row are always in the same fold."""
    n = len(a)
    x = np.concatenate([a, b]).astype(np.float64)
    y = np.concatenate([-np.ones(n), np.ones(n)])
    grp = np.concatenate([np.arange(n), np.arange(n)])
    fold_of_row = np.random.default_rng(seed).permutation(n) % folds
    acc = []
    for f in range(folds):
        te = fold_of_row[grp] == f
        mu, sd = x[~te].mean(0), x[~te].std(0) + 1e-6
        xt, xe = (x[~te] - mu) / sd, (x[te] - mu) / sd
        w = np.linalg.solve(xt.T @ xt + alpha * np.eye(xt.shape[1]), xt.T @ y[~te])
        acc.append(np.mean(np.sign(xe @ w) == y[te]))
    return float(np.mean(acc))


def load(name):
    f = f"{D}/{name}.npz"
    return dict(np.load(f)) if os.path.exists(f) else None


R = {}
for pair in PAIRS:
    for n in pair:
        if n in R:
            continue
        d = load(n)
        if d is None or "feat_randconv" not in d:
            print(f"{n}: not computed")
            continue
        R[n] = {"asens": np.mean([d[f"asens_{v}"].mean() for v in VIEWS]),
                "fsens": np.mean([d[f"fsens_{v}"].mean() for v in VIEWS]),
                **{f"probe_{v}": probe(d["feat"], d[f"feat_{v}"]) for v in VIEWS}}
        r = R[n]
        print(f"{n:18s} asens {r['asens']:.4f} fsens {r['fsens']:.4f} probe " +
              " ".join(f"{v} {r[f'probe_{v}']:.3f}" for v in VIEWS))
m3, m4 = [], []
for a, b in PAIRS:
    if a in R and b in R:
        m3.append(R[a]["asens"] < R[b]["asens"])
        m4.append(R[a]["probe_randconv"] < R[b]["probe_randconv"])
        print(f"  {a} vs {b}: asens {R[a]['asens'] / R[b]['asens'] - 1:+.0%}, "
              f"RandConv probe {R[a]['probe_randconv'] - R[b]['probe_randconv']:+.3f}")
if len(m3) == 2:
    print(f"(M-3) asens lower for m_invar in both seeds: {'holds' if all(m3) else 'not shown'}")
    print(f"(M-4) RandConv probe accuracy lower for m_invar in both seeds: {'holds' if all(m4) else 'not shown'}")
else:
    print("(M-3), (M-4): not complete")
