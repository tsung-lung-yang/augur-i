"""Progress-coding subspace of the imagination, for the progress ruler "pg" of the ruler check-up (LOG-055).

S5-a (LOG-032) found that the imagination's top components code the task and scene, and its R^2 on
the episode phase is only 0.03-0.04. A ruler that compares outcomes with the whole imagination may
therefore miss progress. This script finds the directions that carry what progress information exists:
  1. z_hat of T3-TT s0 on the same 1,024 validation rows as S5 (clean images);
  2. each token normalised (as lookahead.sk_error does), flattened to D;
  3. the mean of each task removed (so task identity is not counted as progress);
  4. top 50 principal components of the result; each scored by R^2 on the phase (linear + quadratic,
     as S5); the 10 with the highest R^2, orthonormal, are the basis (10 x D).
  python scripts/pg_basis.py --ckpt <T3-TT s0 pretrained_model> --out runs/pg/t3_tt_s0
Writes basis.npy and summary.json (chosen components, their R^2 and variance share).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=1024)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seed", type=int, default=20261128)
p.add_argument("--k", type=int, default=10)
p.add_argument("--pcs", type=int, default=50)
p.add_argument("--cache", default="~/augur/data/foresight_cache")
args = p.parse_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import augur_foresight as AF  # noqa: E402
import offline_common as O  # noqa: E402


def r2_phase(score, ph):  # identical to s5_shift.py
    X = np.stack([np.ones_like(ph), ph, ph ** 2], 1)
    beta, *_ = np.linalg.lstsq(X, score, rcond=None)
    res = score - X @ beta
    tot = ((score - score.mean()) ** 2).sum()
    return float(1 - (res ** 2).sum() / tot) if tot > 0 else float("nan")


out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
C = os.path.expanduser(args.cache)
ds = O.dataset()
pol, fs, pre = O.load(args.ckpt, ds)
assert fs is not None and fs.mode == "tt", "pg_basis needs a TT foresight checkpoint"
valid = np.load(f"{C}/libero_valid.npy")
rows, ep = O.demo_rows(ds, args.n, args.seed, valid=valid)
rows = rows[np.random.default_rng(args.seed + 1).permutation(len(rows))]  # same rows and order as S5
fr = np.asarray(ds.meta.episodes["dataset_from_index"])
to = np.asarray(ds.meta.episodes["dataset_to_index"])
Z, task, phase = [], [], []
for b0 in range(0, len(rows), args.batch):
    rb = rows[b0: b0 + args.batch]
    raw = O.raw_items(ds, rb)
    noise = O.fixed_noise(pol, rb)
    store = {}
    AF.ZHAT_HOOK = lambda z, im: (store.__setitem__("z", z.detach().float().clone()), z)[1]
    O.actions(pol, O.make_batch(pre, raw), noise)
    AF.ZHAT_HOOK = None
    z = torch.nn.functional.normalize(store["z"], dim=-1).flatten(1)
    Z.append(z.cpu().numpy())
    for i, r in enumerate(rb):
        e = ep[int(r)]
        task.append(raw["task"][i].strip().lower())
        phase.append((int(r) - fr[e]) / max(1, to[e] - fr[e] - 1))
Z, task, phase = np.concatenate(Z), np.array(task), np.array(phase, float)
for t in np.unique(task):
    Z[task == t] -= Z[task == t].mean(0, keepdims=True)
U, S, Vt = np.linalg.svd(Z, full_matrices=False)
m = min(args.pcs, Vt.shape[0])
sc = Z @ Vt[:m].T
r2 = np.array([r2_phase(sc[:, j], phase) for j in range(m)])
pick = np.argsort(-r2)[: args.k]
basis = Vt[pick].astype(np.float32)  # rows of Vt are orthonormal
np.save(out / "basis.npy", basis)
var = S[:m] ** 2 / (S ** 2).sum()
summary = {"ckpt": args.ckpt, "rows": int(len(rows)), "D": int(Z.shape[1]),
           "chosen": [{"pc": int(j), "r2_phase": float(r2[j]), "var_share": float(var[j])} for j in pick],
           "r2_of_all_top50": [float(x) for x in r2]}
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print("chosen PCs (within-task):", ", ".join(f"PC{j + 1} R2 {r2[j]:.2f}" for j in pick), flush=True)
(out / "done").write_text("ok\n")
