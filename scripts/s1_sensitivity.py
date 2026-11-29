"""S1: how sensitive is the action expert to small changes in its conditioning? (LOG-017)

Same validation rows, fixed action noise and pipeline as O1 (o1_test.py). The model's own imagined
future z is perturbed: z' = z + s * sd(z) * eps, eps ~ N(0, 1) fixed per batch and level, for
s in LEVELS. Recorded per row and level: the achieved cosine distance d = foresight_error(z', z)
and the action MSE (full chunk, first 5 steps; normalised action space). s = 0 is the model itself.

  python scripts/s1_sensitivity.py --ckpt <TT pretrained_model> --out runs/s1/<name>
  python scripts/s1_sensitivity.py --report [--with_gate]     # all models found under runs/s1
Registered predictions (LOG-017; exploratory, one seed):
  (S1-a) for T2-TT and T3-TT, the action MSE at d = 0.02 (linear interpolation over the levels)
         is >= 5% above s = 0
  (S1-b) for d1_gate_t3tt_s0, that increase is at most half of T3-TT's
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
p.add_argument("--n", type=int, default=1024)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seed", type=int, default=20261128)
p.add_argument("--levels", default="0,0.05,0.1,0.15,0.2,0.3,0.4,0.8")
p.add_argument("--report", action="store_true")
p.add_argument("--cache", default="~/augur/data/foresight_cache")
args = p.parse_args()
LEVELS = [float(x) for x in args.levels.split(",")]
D0 = 0.02


def summarise(path):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for lv in sorted({float(r["level"]) for r in rows}):
        g = [r for r in rows if float(r["level"]) == lv]
        out[lv] = (np.mean([float(r["cosd"]) for r in g]), np.mean([float(r["mse"]) for r in g]),
                   np.mean([float(r["mse5"]) for r in g]))
    base = out[0.0][1]
    ds = np.array([v[0] for v in out.values()])
    inc = np.array([100 * (v[1] / base - 1) for v in out.values()])
    at = float(np.interp(D0, ds, inc))
    return out, at


def report():
    res = {}
    for d in sorted(Path("runs/s1").glob("*/s1.csv")):
        name = d.parent.name
        out, at = summarise(d)
        res[name] = at
        print(f"\n=== {name}")
        print(f"  {'level':>6s} {'cos dist':>9s} {'mse':>8s} {'mse5':>8s}  increase")
        base = out[0.0][1]
        for lv, (cd, m, m5) in out.items():
            print(f"  {lv:6.2f} {cd:9.4f} {m:8.4f} {m5:8.4f}  {100 * (m / base - 1):+6.1f}%")
        print(f"  action-MSE increase at cosine distance {D0}: {at:+.1f}%")
    print()
    for t in ("t2_tt_s0", "t3_tt_s0"):
        if t in res:
            print(f"(S1-a) {t}: {res[t]:+.1f}% at d = {D0} -> {'holds' if res[t] >= 5 else 'not shown'}")
    if "d1_gate_t3tt_s0" in res and "t3_tt_s0" in res:
        ok = res["d1_gate_t3tt_s0"] <= 0.5 * res["t3_tt_s0"]
        print(f"(S1-b) d1_gate {res['d1_gate_t3tt_s0']:+.1f}% vs T3-TT {res['t3_tt_s0']:+.1f}% -> {'holds' if ok else 'not shown'}")
    json.dump(res, open("runs/s1/summary.json", "w"), indent=1)


if args.report:
    report()
    sys.exit(0)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import augur_foresight as AF  # noqa: E402
import offline_common as O  # noqa: E402

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
C = os.path.expanduser(args.cache)
ds = O.dataset()
pol, fs, pre = O.load(args.ckpt, ds)
assert fs is not None and fs.mode == "tt", "S1 needs a TT checkpoint"
valid = np.load(f"{C}/libero_valid.npy")
rows, ep = O.demo_rows(ds, args.n, args.seed, valid=valid)
rows = rows[np.random.default_rng(args.seed + 1).permutation(len(rows))]
s_of = O.suite_of_task()
print(f"S1 {fs.target}-tt: {len(rows)} rows, levels {LEVELS}", flush=True)
f = open(out / "s1.csv", "w", newline="")
w = csv.writer(f)
w.writerow(["row", "suite", "level", "cosd", "mse", "mse5"])
for b0 in range(0, len(rows), args.batch):
    rb = rows[b0: b0 + args.batch]
    raw = O.raw_items(ds, rb)
    y = O.make_batch(pre, raw)
    noise = O.fixed_noise(pol, rb)
    for li, lv in enumerate(LEVELS):
        got = {}

        def hook(z, images, lv=lv, li=li):
            if lv == 0:
                got["d"] = torch.zeros(z.shape[0], device=z.device)
                return z
            g = torch.Generator().manual_seed(args.seed + 1000 * li + b0)
            eps = torch.randn(z.shape, generator=g).to(z.device, z.dtype)
            zp = z + lv * z.float().std() * eps
            got["d"] = AF.foresight_error(zp.float(), z.float())
            return zp

        AF.ZHAT_HOOK = hook
        a = O.actions(pol, y, noise)
        mse, mse5 = O.action_mse(a, y), O.action_mse(a, y, first=5)
        d = got["d"].cpu().numpy()
        for i, r in enumerate(rb):
            w.writerow([int(r), s_of.get(raw["task"][i].strip().lower(), "unknown"), lv, f"{d[i]:.6f}",
                        f"{mse[i]:.6f}", f"{mse5[i]:.6f}"])
    AF.ZHAT_HOOK = None
    f.flush()
    if (b0 // args.batch) % 8 == 0:
        print(f"  {b0 + len(rb)}/{len(rows)}", flush=True)
f.close()
(out / "done").write_text("ok\n")
print("done", flush=True)
