"""O1-k: does the harm of the true future go through the sensitive subspace S_k? (LOG-052)

Links O1 (LOG-016: replacing the imagination with the true future raises the action MSE by about
9% for T3-TT s0) with S4k (LOG-037: the appearance-induced harm concentrates in S_k).
Same validation rows, fixed action noise and pipeline as O1 (2,048 rows). Let z = own imagination,
g = the true future target (as in O1), u = g - z. With S_k = the stored path-B basis of T3-TT s0
(runs/pathb/t3_tt_s0/basis.npy; top-10 right singular vectors of d a / d z, as in S4k),
u = u_sk + u_rest (projection onto S_k and the rest). Conditions (imagination replaced):
  own    z
  true   z + u            (= O1's true)
  sk     z + u_sk
  rest   z + u_rest
Harm of a condition = its mean action MSE (normalised, full chunk) minus that of own.
E_sk, E_rest = mean squared norms of u_sk and u_rest.

  python scripts/o1k.py --ckpt <T3-TT s0 pretrained_model> --basis runs/pathb/t3_tt_s0/basis.npy --out runs/o1k/t3_tt_s0
  python scripts/o1k.py --report
Registered predictions (LOG-052; exploratory, one model, one seed):
  (O1k-a) H_sk >= 0.5 x H_true while E_sk / (E_sk + E_rest) <= 0.2
  (O1k-b) (H_sk / E_sk) >= 5 x (H_rest / E_rest)
Descriptive: the harm of sk per action group (position dims 0-2, rotation 3-5, gripper 6).
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--ckpt")
p.add_argument("--basis")
p.add_argument("--out")
p.add_argument("--n", type=int, default=2048)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seed", type=int, default=20261128)
p.add_argument("--cache", default="~/augur/data/foresight_cache")
p.add_argument("--report", action="store_true")
args = p.parse_args()
CONDS = ["own", "true", "sk", "rest"]
GROUPS = {"position": [0, 1, 2], "rotation": [3, 4, 5], "gripper": [6]}


def report():
    f = "runs/o1k/t3_tt_s0/o1k.csv"
    print("=== O1-k (LOG-052): T3-TT s0, harm of the true future split into S_k and the rest")
    if not os.path.exists(f):
        print("  not run yet")
        return
    rows = list(csv.DictReader(open(f)))
    m = {c: np.mean([float(r["mse"]) for r in rows if r["cond"] == c]) for c in CONDS}
    H = {c: m[c] - m["own"] for c in CONDS[1:]}
    e_sk = np.mean([float(r["e_sk"]) for r in rows if r["cond"] == "own"])
    e_rest = np.mean([float(r["e_rest"]) for r in rows if r["cond"] == "own"])
    share_e = e_sk / (e_sk + e_rest)
    print("  mean action MSE: " + "  ".join(f"{c} {m[c]:.4f}" for c in CONDS))
    print(f"  harm vs own: true {H['true']:+.4f} ({100 * H['true'] / m['own']:+.1f}%), "
          f"sk {H['sk']:+.4f}, rest {H['rest']:+.4f}")
    print(f"  share of ||u||^2 in S_k: {100 * share_e:.1f}%")
    o1 = "runs/o1/t3_tt_s0/o1.csv"
    if os.path.exists(o1):  # consistency with O1 (same rows, noise and conditions own / true)
        r1 = list(csv.DictReader(open(o1)))
        mo = {c: np.mean([float(r["mse"]) for r in r1 if r["cond"] == c]) for c in ("own", "true")}
        print(f"  check against O1: own {mo['own']:.4f}, true {mo['true']:.4f} (should match the values above)")
    if H["true"] <= 0:
        print("(O1k) not computable: the true future does not raise the error here")
        out = {"computable": False}
    else:
        sh = H["sk"] / H["true"]
        eff_sk = H["sk"] / e_sk if e_sk > 0 else float("nan")
        eff_rest = H["rest"] / e_rest if e_rest > 0 else float("nan")
        ratio = float("inf") if (H["rest"] <= 0 < H["sk"]) else (eff_sk / eff_rest if eff_rest > 0 else float("nan"))
        a = bool(sh >= 0.5 and share_e <= 0.2)
        b = bool(ratio >= 5)
        print(f"  share of the true-future harm from S_k: {100 * sh:.1f}% (rest {100 * H['rest'] / H['true']:.1f}%)")
        print(f"  harm per unit squared shift, S_k / rest: {ratio:.1f}")
        print(f"(O1k-a) S_k harm share {100 * sh:.1f}% >= 50% with energy share {100 * share_e:.1f}% <= 20%: "
              f"{'holds' if a else 'not shown'}")
        print(f"(O1k-b) per-unit ratio {ratio:.1f} >= 5: {'holds' if b else 'not shown'}")
        out = {"computable": True, "harm_share_sk": float(sh), "energy_share_sk": float(share_e),
               "ratio": float(ratio) if np.isfinite(ratio) else str(ratio), "a": a, "b": b}
    g = {}
    for k in GROUPS:
        base = np.mean([float(r[f"mse_{k}"]) for r in rows if r["cond"] == "own"])
        g[k] = {c: np.mean([float(r[f"mse_{k}"]) for r in rows if r["cond"] == c]) - base for c in ("true", "sk", "rest")}
    print("  descriptive, harm per action group (increase of the per-dim MSE vs own):")
    for k, v in g.items():
        print(f"    {k:9s} true {v['true']:+.4f}  sk {v['sk']:+.4f}  rest {v['rest']:+.4f}")
    out["groups"] = g
    json.dump(out, open("runs/o1k/summary.json", "w"), indent=1, default=str)


if args.report:
    report()
    sys.exit(0)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import augur_foresight as AF  # noqa: E402
import fs_targets  # noqa: E402
import offline_common as O  # noqa: E402

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
C = os.path.expanduser(args.cache)
ds = O.dataset()
pol, fs, pre = O.load(args.ckpt, ds)
assert fs is not None and fs.mode == "tt" and fs.target == "t3", "O1-k needs the T3-TT checkpoint"
fut = np.load(f"{C}/libero_future.npy")
valid = np.load(f"{C}/libero_valid.npy")
assert len(fut) == len(ds)
arr = np.load(f"{C}/libero_emb.npy", mmap_mode="r")
ema = fs_targets.EmaMerged(pol, args.ckpt)
V = torch.from_numpy(np.load(args.basis)).float().to(O.dev)  # (k, D), orthonormal rows
rows, ep = O.demo_rows(ds, args.n, args.seed, valid=valid)
rows = rows[np.random.default_rng(args.seed + 1).permutation(len(rows))]  # same rows and order as O1
print(f"O1-k: {len(rows)} rows, S_k {tuple(V.shape)}", flush=True)


@torch.no_grad()
def true_target(r):
    e = torch.from_numpy(np.array(arr[fut[r]])).to(O.dev)
    with ema(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=O.dev == "cuda"):
        return AF.t3_target(pol, e).float()


def group_mse(pred, y):
    tgt = y["action"].float()[..., :7]
    mask = (~y["action_is_pad"]).float()
    res = {}
    for k, dims in GROUPS.items():
        se = ((pred[..., dims] - tgt[..., dims]) ** 2).mean(-1)
        res[k] = ((se * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy()
    return res


f = open(out / "o1k.csv", "w", newline="")
w = csv.writer(f)
w.writerow(["row", "cond", "mse", "mse5", "mse_position", "mse_rotation", "mse_gripper", "e_sk", "e_rest"])
for b0 in range(0, len(rows), args.batch):
    rb = rows[b0: b0 + args.batch]
    raw = O.raw_items(ds, rb)
    y = O.make_batch(pre, raw)
    noise = O.fixed_noise(pol, rb)
    tgt = true_target(rb)
    got = {}
    AF.ZHAT_HOOK = lambda z, im: (got.__setitem__("z", z.detach().float().clone()), z)[1]
    a_own = O.actions(pol, y, noise)
    AF.ZHAT_HOOK = None
    z = got["z"]
    u = tgt.to(z.device).float().view_as(z) - z
    uf = u.reshape(u.shape[0], -1)
    usk = (uf @ V.T) @ V
    urest = uf - usk
    e_sk = (usk ** 2).sum(1).cpu().numpy()
    e_rest = (urest ** 2).sum(1).cpu().numpy()
    zp = {"own": z, "true": z + u, "sk": z + usk.view_as(z), "rest": z + urest.view_as(z)}
    res = {}
    for c in CONDS:
        if c == "own":
            a = a_own
        else:
            AF.ZHAT_HOOK = lambda zz, im, t=zp[c]: t.to(zz.dtype)
            a = O.actions(pol, y, noise)
            AF.ZHAT_HOOK = None
        res[c] = (O.action_mse(a, y), O.action_mse(a, y, first=5), group_mse(a, y))
    for i, r in enumerate(rb):
        for c in CONDS:
            m, m5, g = res[c]
            w.writerow([int(r), c, f"{m[i]:.6f}", f"{m5[i]:.6f}", f"{g['position'][i]:.6f}", f"{g['rotation'][i]:.6f}",
                        f"{g['gripper'][i]:.6f}", f"{e_sk[i]:.8f}", f"{e_rest[i]:.8f}"])
    f.flush()
    if (b0 // args.batch) % 10 == 0:
        print(f"  {b0 + len(rb)}/{len(rows)}", flush=True)
f.close()
(out / "done").write_text("ok\n")
print("done", flush=True)
