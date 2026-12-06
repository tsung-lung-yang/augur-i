"""S1 (LOG-064): does the imagination carry task progress?

For each checkpoint: the 1,024 validation rows of S2/S4/S5 (same seed, same order), clean images, the imagination
z_hat (K x d, flattened). Target: the episode phase of the 1 s future frame,
  (min(row + 10, last frame) - first frame) / (episode length - 1).
Measure: ridge regression z -> phase, features standardised on the training folds, alpha 100, 5 folds grouped by
episode (no episode in both), R^2 = 1 - SSE / SST over the pooled held-out predictions.
Descriptive: for a model with a progress head (AUGUR_PROG), R^2 of the head's own reading h(z_hat).
Registered (LOG-064): a design passes S1 if R^2 >= 0.30 and R^2 >= R^2(T3-TT s0, same measure) + 0.10.
  python scripts/s1_check.py --run NAME CKPT [NAME CKPT ...]
  python scripts/s1_check.py --report
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run", nargs="+")
p.add_argument("--report", action="store_true")
p.add_argument("--n", type=int, default=1024)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seed", type=int, default=20261128)
p.add_argument("--cache", default="~/augur/data/foresight_cache")
p.add_argument("--out", default="runs/spec/s1")
args = p.parse_args()
OUT = Path(args.out)
REF = "t3_tt_s0"


def ridge_r2(X, y, groups, alpha=100.0, folds=5, seed=20261206):
    """Grouped-CV ridge R^2 (dual form: rows < features)."""
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
    ug = np.unique(groups)
    fold_of = {g: i % folds for i, g in enumerate(np.random.default_rng(seed).permutation(ug))}
    f = np.array([fold_of[g] for g in groups])
    pred = np.zeros_like(y)
    for k in range(folds):
        te = f == k
        mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-6
        A, B = (X[~te] - mu) / sd, (X[te] - mu) / sd
        ym = y[~te].mean()
        c = np.linalg.solve(A @ A.T + alpha * np.eye(len(A)), y[~te] - ym)
        pred[te] = B @ (A.T @ c) + ym
    sst = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - pred) ** 2).sum() / sst) if sst > 0 else float("nan")


def plain_r2(pred, y):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    sst = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - pred) ** 2).sum() / sst) if sst > 0 else float("nan")


def report():
    res = {d.name: json.load(open(d / "summary.json")) for d in OUT.glob("*") if (d / "summary.json").exists()}
    if not res:
        print("S1: nothing computed")
        return
    for n, r in sorted(res.items()):
        h = f", progress head R^2 {r['head_r2']:.3f}" if r.get("head_r2") is not None else ""
        print(f"{n}: ridge R^2(z -> future phase) {r['ridge_r2']:.3f} ({r['rows']} rows, {r['episodes']} episodes){h}")
    ref = res.get(REF, {}).get("ridge_r2")
    for n, r in sorted(res.items()):
        if n == REF:
            continue
        ok = r["ridge_r2"] >= 0.30 and ref is not None and r["ridge_r2"] >= ref + 0.10
        print(f"(S1) {n}: {r['ridge_r2']:.3f} >= 0.30 and >= {REF} + 0.10 ({'n/a' if ref is None else f'{ref + 0.10:.3f}'}): "
              f"{'holds' if ok else 'not shown'}")


if args.report:
    report()
    sys.exit(0)
assert args.run and len(args.run) % 2 == 0, "--run NAME CKPT [NAME CKPT ...]"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import augur_foresight as AF  # noqa: E402
import offline_common as O  # noqa: E402

C = os.path.expanduser(args.cache)
ds = O.dataset()
valid = np.load(f"{C}/libero_valid.npy")
rows, ep = O.demo_rows(ds, args.n, args.seed, valid=valid)
rows = rows[np.random.default_rng(args.seed + 1).permutation(len(rows))]  # same rows and order as S2/S5
fr = np.asarray(ds.meta.episodes["dataset_from_index"])
to = np.asarray(ds.meta.episodes["dataset_to_index"])

for name, ckpt in zip(args.run[0::2], args.run[1::2]):
    out = OUT / name
    if (out / "summary.json").exists():
        print(f"{name}: done already")
        continue
    out.mkdir(parents=True, exist_ok=True)
    pol, fs, pre = O.load(ckpt, ds)
    assert fs is not None, f"{name}: S1 needs a foresight checkpoint"
    Z, ph, grp = [], [], []
    for b0 in range(0, len(rows), args.batch):
        rb = rows[b0: b0 + args.batch]
        raw = O.raw_items(ds, rb)
        noise = O.fixed_noise(pol, rb)
        store = {}

        def h(z, images):
            store["z"] = z.detach().float().clone()
            return z

        AF.ZHAT_HOOK = h
        O.actions(pol, O.make_batch(pre, raw), noise)
        AF.ZHAT_HOOK = None
        Z.append(store["z"].cpu())
        for r in rb:
            e = ep[int(r)]
            f = min(int(r) + 10, int(to[e]) - 1)
            ph.append((f - fr[e]) / max(1, to[e] - fr[e] - 1))
            grp.append(int(e))
    Zt = torch.cat(Z)
    ph, grp = np.array(ph, float), np.array(grp)
    head = None
    if getattr(fs, "prog", False):
        with torch.no_grad():
            head = plain_r2(fs.progress(Zt.to(next(fs.parameters()).device)).float().cpu().numpy(), ph)
    res = {"ckpt": ckpt, "rows": int(len(rows)), "episodes": int(len(np.unique(grp))),
           "ridge_r2": ridge_r2(Zt.reshape(len(Zt), -1).numpy(), ph, grp), "head_r2": head}
    json.dump(res, open(out / "summary.json", "w"), indent=1)
    print(f"{name}: {res}", flush=True)
    del pol, fs, pre
    torch.cuda.empty_cache()
(OUT / "done").write_text("ok\n")
