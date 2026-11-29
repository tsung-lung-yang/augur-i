"""S2: does an appearance change hurt the actions THROUGH the imagination? (LOG-019, replaces test A)

Same validation rows, fixed action noise and pipeline as O1 (1,024 rows). Three appearance views of
both cameras, generated once with fixed seeds (as in E1): colour jitter (AUGUR_INVAR view), RandConv
(textures), Gaussian pixel noise sd 0.03. For each view, four conditions; ZHAT_HOOK swaps the
imagined future between passes, so each is one sample_actions call with the same noise:
  clean     clean images, own imagination from the clean images
  full      perturbed images, imagination from the perturbed images   (what the model meets)
  z_only    clean images, imagination taken from the perturbed pass     (imagination path only)
  img_only  perturbed images, imagination taken from the clean pass     (direct path only)
Measure: action MSE (normalised action space; full chunk and first 5 steps).
Share through the imagination = (z_only - clean) / (full - clean), on the full-chunk means.

  python scripts/s2_paths.py --ckpt <TT pretrained_model> --out runs/s2/<name>
  python scripts/s2_paths.py --report
Registered predictions (LOG-019; exploratory, one seed):
  (S2-a) for T3-TT and T5-TT, the share through the imagination is >= 25% (mean over the 3 views)
  (S2-b) for each of T2/T3/T5-TT, full - clean > 0 for at least 2 of the 3 views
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
p.add_argument("--report", action="store_true")
p.add_argument("--cache", default="~/augur/data/foresight_cache")
args = p.parse_args()
VIEWS = ["jitter", "randconv", "noise"]
CONDS = ["clean", "full", "z_only", "img_only"]


def report():
    res = {}
    for f in sorted(Path("runs/s2").glob("*/s2.csv")):
        name = f.parent.name
        rows = list(csv.DictReader(open(f)))
        print(f"\n=== {name}")
        print(f"  {'view':9s}" + "".join(f"{c:>10s}" for c in CONDS) + "   full-clean  share via imagination")
        shares, pos = [], 0
        for v in VIEWS:
            m = {c: np.mean([float(r["mse"]) for r in rows if r["view"] == v and r["cond"] == c]) for c in CONDS}
            harm = m["full"] - m["clean"]
            share = (m["z_only"] - m["clean"]) / harm if abs(harm) > 1e-9 else float("nan")
            shares.append(share)
            pos += int(harm > 0)
            print(f"  {v:9s}" + "".join(f"{m[c]:10.4f}" for c in CONDS) + f"   {harm:+.4f}     {100 * share:6.1f}%")
        ms = float(np.nanmean(shares))
        print(f"  mean share via imagination: {100 * ms:.1f}%; views with full > clean: {pos}/3")
        res[name] = {"share": ms, "pos": pos}
    print()
    for t in ("t3_tt_s0", "t5_tt_s0", "t3_tt_s1", "t5_tt_s1"):  # seed 1: LOG-023
        if t in res:
            print(f"(S2-a) {t}: share {100 * res[t]['share']:.1f}% -> {'holds' if res[t]['share'] >= 0.25 else 'not shown'}")
    for t in ("t2_tt_s0", "t3_tt_s0", "t5_tt_s0", "t2_tt_s1", "t3_tt_s1", "t5_tt_s1"):
        if t in res:
            print(f"(S2-b) {t}: {res[t]['pos']}/3 views hurt -> {'holds' if res[t]['pos'] >= 2 else 'not shown'}")
    os.makedirs("runs/s2", exist_ok=True)
    json.dump(res, open("runs/s2/summary.json", "w"), indent=1)


if args.report:
    report()
    sys.exit(0)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import augur_foresight as AF  # noqa: E402
import offline_common as O  # noqa: E402
import train_augur as TA  # noqa: E402

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
C = os.path.expanduser(args.cache)
ds = O.dataset()
pol, fs, pre = O.load(args.ckpt, ds)
assert fs is not None and fs.mode == "tt", "S2 needs a TT checkpoint"
valid = np.load(f"{C}/libero_valid.npy")
rows, _ = O.demo_rows(ds, args.n, args.seed, valid=valid)
rows = rows[np.random.default_rng(args.seed + 1).permutation(len(rows))]
s_of = O.suite_of_task()
gen = torch.Generator().manual_seed(4242)
print(f"S2 {fs.target}-tt: {len(rows)} rows, views {VIEWS}", flush=True)
f = open(out / "s2.csv", "w", newline="")
w = csv.writer(f)
w.writerow(["row", "suite", "view", "cond", "mse", "mse5"])


def view_images(x, v, vi, b0):
    torch.manual_seed(1000 + 100 * vi + b0)
    if v == "jitter":
        return TA._jitter(x, TA.INVAR_JITTER).clamp(0, 1)
    if v == "randconv":
        return TA._randconv(x).clamp(0, 1)
    g = torch.Generator().manual_seed(2000 + 100 * vi + b0)
    return (x + 0.03 * torch.randn(x.shape, generator=g)).clamp(0, 1)


for b0 in range(0, len(rows), args.batch):
    rb = rows[b0: b0 + args.batch]
    raw = O.raw_items(ds, rb)
    noise = O.fixed_noise(pol, rb)
    y_clean = O.make_batch(pre, raw)
    store = {}

    def capture(key):
        def h(z, images):
            store[key] = z.detach().clone()
            return z
        return h

    def replace(key):
        def h(z, images):
            return store[key].to(z.dtype)
        return h

    AF.ZHAT_HOOK = capture("clean")
    a_clean = O.actions(pol, y_clean, noise)
    res = {}
    for vi, v in enumerate(VIEWS):
        rv = dict(raw)
        rv[O.CAM] = view_images(raw[O.CAM], v, vi, b0)
        rv[O.CAM2] = view_images(raw[O.CAM2], v, vi, b0 + 1)
        y_v = O.make_batch(pre, rv)
        AF.ZHAT_HOOK = capture(v)
        a_full = O.actions(pol, y_v, noise)
        AF.ZHAT_HOOK = replace(v)
        a_z = O.actions(pol, y_clean, noise)
        AF.ZHAT_HOOK = replace("clean")
        a_img = O.actions(pol, y_v, noise)
        res[v] = {"clean": a_clean, "full": a_full, "z_only": a_z, "img_only": a_img}
    AF.ZHAT_HOOK = None
    for v in VIEWS:
        for c in CONDS:
            mse, mse5 = O.action_mse(res[v][c], y_clean), O.action_mse(res[v][c], y_clean, first=5)
            for i, r in enumerate(rb):
                w.writerow([int(r), s_of.get(raw["task"][i].strip().lower(), "unknown"), v, c, f"{mse[i]:.6f}", f"{mse5[i]:.6f}"])
    f.flush()
    if (b0 // args.batch) % 8 == 0:
        print(f"  {b0 + len(rb)}/{len(rows)}", flush=True)
f.close()
(out / "done").write_text("ok\n")
print("done", flush=True)
