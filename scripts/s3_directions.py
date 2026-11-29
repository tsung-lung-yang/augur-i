"""S3: which part of the imagined future does the action expert use? (LOG-020)

Same validation rows, fixed action noise and pipeline as O1 (512 rows). Let z = own imagination,
g = the true future target (computed as in O1), u = g - z.
Part 1, direction test (per row, the perturbation norm is matched between the two kinds):
  struct(t)  z + t * u                         t in {0.25, 0.5, 1.0}  (t = 1 is O1's "true")
  random(t)  z + t * ||u|| * r / ||r||,  r ~ N(0, 1)                  (same L2 norm, random direction)
Part 2, principal-component sweep: PCA of the flattened z over all rows; for each of the top-10
variance components and components 101-105, z + nu * v_k with nu = median ||u|| (same norm for all).
Measure: action MSE (normalised; full chunk, first 5 steps) and its increase over own z (%).
Also reported: the share of ||u||^2 that lies in the top-10 variance components.

  python scripts/s3_directions.py --ckpt <TT pretrained_model> --out runs/s3/<name>
  python scripts/s3_directions.py --report
Registered predictions (LOG-020; exploratory, one seed):
  (S3-a) for T2-TT and T3-TT, the increase of struct(1) is >= 3 x that of random(1)
  (S3-b) for T2-TT and T3-TT, the mean increase over the top-10 components is >= 3 x the mean
         over components 101-105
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
p.add_argument("--out")
p.add_argument("--n", type=int, default=512)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seed", type=int, default=20261128)
p.add_argument("--report", action="store_true")
p.add_argument("--cache", default="~/augur/data/foresight_cache")
args = p.parse_args()
TS = [0.25, 0.5, 1.0]
PCS = list(range(10)) + list(range(100, 105))


def report():
    res = {}
    for f in sorted(Path("runs/s3").glob("*/s3.csv")):
        name = f.parent.name
        rows = list(csv.DictReader(open(f)))
        base = np.mean([float(r["mse"]) for r in rows if r["kind"] == "own"])
        inc = lambda k, prm: 100 * (np.mean([float(r["mse"]) for r in rows if r["kind"] == k and r["param"] == prm]) / base - 1)
        cd = lambda k, prm: np.mean([float(r["cosd"]) for r in rows if r["kind"] == k and r["param"] == prm])
        print(f"\n=== {name}  (own action MSE {base:.4f})")
        print(f"  {'t':>5s} {'struct cosd':>12s} {'struct':>8s} {'random cosd':>12s} {'random':>8s}  ratio")
        for t in TS:
            s, rnd = inc("struct", str(t)), inc("random", str(t))
            print(f"  {t:5.2f} {cd('struct', str(t)):12.4f} {s:+7.1f}% {cd('random', str(t)):12.4f} {rnd:+7.1f}%  "
                  f"{(s / rnd) if abs(rnd) > 1e-6 else float('inf'):6.1f}")
        top = [inc("pc", str(k)) for k in range(10)]
        low = [inc("pc", str(k)) for k in range(100, 105)]
        print("  PC sweep (increase %): top-10 " + " ".join(f"{x:+.1f}" for x in top) + " | 101-105 " + " ".join(f"{x:+.1f}" for x in low))
        share = np.mean([float(r["u_top10_share"]) for r in rows if r["kind"] == "own"])
        print(f"  share of ||true - own||^2 in the top-10 variance components: {100 * share:.1f}%")
        s1, r1 = inc("struct", "1.0"), inc("random", "1.0")
        res[name] = {"struct1": s1, "random1": r1, "top10": float(np.mean(top)), "low": float(np.mean(low)), "u_top10_share": float(share)}
    print()
    for t in ("t2_tt_s0", "t3_tt_s0", "t2_tt_s1", "t3_tt_s1"):  # seed 1: LOG-023
        if t in res:
            r = res[t]
            a = r["struct1"] >= 3 * max(r["random1"], 1e-9)
            b = r["top10"] >= 3 * max(r["low"], 1e-9)
            print(f"(S3-a) {t}: struct {r['struct1']:+.1f}% vs random {r['random1']:+.1f}% -> {'holds' if a else 'not shown'}")
            print(f"(S3-b) {t}: top-10 {r['top10']:+.1f}% vs 101-105 {r['low']:+.1f}% -> {'holds' if b else 'not shown'}")
    os.makedirs("runs/s3", exist_ok=True)
    json.dump(res, open("runs/s3/summary.json", "w"), indent=1)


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
assert fs is not None and fs.mode == "tt", "S3 needs a TT checkpoint"
fut = np.load(f"{C}/libero_future.npy")
valid = np.load(f"{C}/libero_valid.npy")
arr = np.load(f"{C}/" + {"t2": "libero_dino.npy", "t3": "libero_emb.npy", "t5": "libero_flow.npy"}[fs.target], mmap_mode="r")
ema = fs_targets.EmaMerged(pol, args.ckpt) if fs.target == "t3" else None
rows, _ = O.demo_rows(ds, args.n, args.seed, valid=valid)
rows = rows[np.random.default_rng(args.seed + 1).permutation(len(rows))]
print(f"S3 {fs.target}-tt: {len(rows)} rows", flush=True)


@torch.no_grad()
def true_target(r):
    if fs.target == "t3":
        e = torch.from_numpy(np.array(arr[fut[r]])).to(O.dev)
        with ema(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=O.dev == "cuda"):
            return AF.t3_target(pol, e).float()
    if fs.target == "t2":
        return AF.t2_target(torch.from_numpy(np.array(arr[fut[r]])).to(O.dev))
    return AF.standardise(fs, torch.from_numpy(np.array(arr[r])).to(O.dev))


batches = []
for b0 in range(0, len(rows), args.batch):  # pass 1: own imagination and true targets
    rb = rows[b0: b0 + args.batch]
    raw = O.raw_items(ds, rb)
    y = O.make_batch(pre, raw)
    noise = O.fixed_noise(pol, rb)
    got = {}
    AF.ZHAT_HOOK = lambda z, im: (got.__setitem__("z", z.detach().float().clone()), z)[1]
    a_own = O.actions(pol, y, noise)
    AF.ZHAT_HOOK = None
    batches.append((rb, raw, got["z"].cpu(), true_target(rb).cpu(), O.action_mse(a_own, y), O.action_mse(a_own, y, first=5)))
    del y, noise
Z = torch.cat([b[2].reshape(b[2].shape[0], -1) for b in batches])
mu = Z.mean(0, keepdim=True)
_, S, Vh = torch.linalg.svd(Z - mu, full_matrices=False)
V = Vh[: max(PCS) + 1]  # (n_pc, D)
U_all = torch.cat([(b[3] - b[2]).reshape(b[2].shape[0], -1) for b in batches])
nu = float(U_all.norm(dim=1).median())
print(f"PCA done: {len(S)} components; median ||true - own|| = {nu:.4f}", flush=True)

f = open(out / "s3.csv", "w", newline="")
w = csv.writer(f)
w.writerow(["row", "kind", "param", "cosd", "mse", "mse5", "u_top10_share"])
gen = torch.Generator().manual_seed(args.seed + 7)
for bi, (rb, raw, z, g, m_own, m5_own) in enumerate(batches):  # pass 2: perturbations
    y = O.make_batch(pre, raw)
    noise = O.fixed_noise(pol, rb)
    z, g = z.to(O.dev), g.to(O.dev)
    u = g - z
    uf = u.reshape(u.shape[0], -1).cpu()
    share = ((uf @ V[:10].T) ** 2).sum(1) / (uf ** 2).sum(1).clamp(min=1e-12)
    for i, r in enumerate(rb):
        w.writerow([int(r), "own", "0", "0", f"{m_own[i]:.6f}", f"{m5_own[i]:.6f}", f"{share[i]:.6f}"])

    def run(kind, prm, zp):
        AF.ZHAT_HOOK = lambda zz, im: zp.to(zz.dtype)
        a = O.actions(pol, y, noise)
        AF.ZHAT_HOOK = None
        d = AF.foresight_error(zp.float(), z.float()).cpu().numpy()
        m, m5 = O.action_mse(a, y), O.action_mse(a, y, first=5)
        for i, r in enumerate(rb):
            w.writerow([int(r), kind, prm, f"{d[i]:.6f}", f"{m[i]:.6f}", f"{m5[i]:.6f}", ""])

    rnd = torch.randn(z.shape, generator=gen).to(z.device)
    for t in TS:
        run("struct", str(t), z + t * u)
        scale = (t * u.reshape(u.shape[0], -1).norm(dim=1) / rnd.reshape(rnd.shape[0], -1).norm(dim=1)).view(-1, *[1] * (z.dim() - 1))
        run("random", str(t), z + scale * rnd)
    for k in PCS:
        v = V[k].to(z.device).view(1, *z.shape[1:])
        run("pc", str(k), z + nu * v)
    f.flush()
    if bi % 4 == 0:
        print(f"  batch {bi + 1}/{len(batches)}", flush=True)
f.close()
(out / "done").write_text("ok\n")
print("done", flush=True)
