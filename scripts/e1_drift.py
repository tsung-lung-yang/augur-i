"""E1: representation drift and appearance sensitivity of the 24 stage-1 models (LOG-008 Section 3;
implementation LOG-010 Section 4).

Fixed input: 512 demonstration rows of the 1-in-50 LOG-005 validation episodes (seed 20261128)
and three appearance views of them, generated once with a fixed seed and shared by every model:
  jitter    the colour / brightness jitter view of AUGUR_INVAR (train_augur._jitter)
  randconv  the random-convolution view (train_augur._randconv; textures too)
  noise     Gaussian pixel noise, sd 0.03, clipped to [0, 1]
Both cameras get the same view. Per model:
  feat      final-layer VLM prefix features (mean over valid prefix tokens, queries excluded)
  fsens     appearance sensitivity of the representation: mean over views of 1 - cos(feat, feat_view)
  asens     appearance sensitivity of the actions: mean over views of the action-chunk MSE between
            the original and the view (same fixed noise; normalised action space)
  drift     1 - mean linear CKA(feat, feat of each T0 seed), T0 seeds other than itself
The model's own held-out LIBERO-Plus 7-axis mean (LOG-007 stage 1) is read from runs/eval/main.
Registered prediction (E1): models that drift more, or are more appearance-sensitive, score lower
(Spearman over the 24 models); T3-R seed 0 is among the 3 most drifted or most sensitive.
Exploratory: the seed-0 x pretraining comparison (LOG-008 Section 2b).

  python scripts/e1_drift.py --run       # GPU, writes runs/e1/<model>.npz (resumable)
  python scripts/e1_drift.py --report    # CPU, writes nothing
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run", action="store_true")
p.add_argument("--report", action="store_true")
p.add_argument("--n", type=int, default=512)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--S", type=int, default=30000)
p.add_argument("--out", default="runs/e1")
args = p.parse_args()
CONDS = ["t0", "t2_tr", "t2_tt", "t3_tr", "t3_tt", "t3_r", "t5_tr", "t5_tt"]
PRETRAIN = {"t0": "-", "t2_tr": "t2_hr", "t2_tt": "t2_hr", "t3_tr": "t3_hr", "t3_tt": "t3_hr", "t3_r": "t3_r",
            "t5_tr": "t5_hr", "t5_tt": "t5_hr"}
VIEWS = ["jitter", "randconv", "noise"]
PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
APPEAR = ["Camera Viewpoints", "Light Conditions", "Background Textures", "Sensor Noise"]
OUT = Path(args.out)


def run_dir(cond, seed):  # same mapping as make_pilot2_queue.py
    if cond == "t0" and seed == 0:
        return "runs/train/t0_curve_s0"
    sub = "pilot" if seed in (0, 1) and cond in ("t0", "t3_tr", "t3_tt", "t3_r", "t5_tr", "t5_tt") else "stage1"
    return f"runs/train/{sub}/{cond}_s{seed}"


MODELS = [(c, s) for c in CONDS for s in (0, 1, 2)]


def run():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch

    import offline_common as O
    import train_augur as TA

    OUT.mkdir(parents=True, exist_ok=True)
    ds = O.dataset()
    rows, _ = O.demo_rows(ds, args.n, 20261128)
    raws = [O.raw_items(ds, rows[i:i + args.batch]) for i in range(0, len(rows), args.batch)]
    gen = torch.Generator().manual_seed(4242)
    views = {}
    for v in VIEWS:  # fixed perturbed images, shared by every model
        torch.manual_seed(1000 + VIEWS.index(v))
        vb = []
        for raw in raws:
            d = {}
            for cam in (O.CAM, O.CAM2):
                x = raw[cam]
                if v == "jitter":
                    d[cam] = TA._jitter(x, TA.INVAR_JITTER).clamp(0, 1)
                elif v == "randconv":
                    d[cam] = TA._randconv(x).clamp(0, 1)
                else:
                    d[cam] = (x + 0.03 * torch.randn(x.shape, generator=gen)).clamp(0, 1)
            vb.append(d)
        views[v] = vb
    for cond, seed in MODELS:
        name = f"{cond}_s{seed}"
        f = OUT / f"{name}.npz"
        ck = f"{run_dir(cond, seed)}/checkpoints/{args.S:06d}/pretrained_model"
        if f.exists():
            continue
        if not os.path.exists(f"{ck}/model.safetensors"):
            print(f"{name}: no checkpoint at {ck}; skipped", flush=True)
            continue
        pol, fs, pre = O.load(ck, ds)
        feats, fsens, asens = [], {v: [] for v in VIEWS}, {v: [] for v in VIEWS}
        for bi, raw in enumerate(raws):
            rb = rows[bi * args.batch: bi * args.batch + len(raw["task"])]
            noise = O.fixed_noise(pol, rb)
            y = O.make_batch(pre, raw)
            h0 = O.prefix_features(pol, y)
            a0 = O.actions(pol, y, noise)
            feats.append(h0.cpu().numpy())
            for v in VIEWS:
                vv = views[v][bi]
                yv = O.make_batch(pre, {**raw, O.CAM: vv[O.CAM], O.CAM2: vv[O.CAM2]})
                hv = O.prefix_features(pol, yv)
                av = O.actions(pol, yv, noise)
                fsens[v].append((1 - torch.nn.functional.cosine_similarity(h0, hv, dim=-1)).cpu().numpy())
                asens[v].append(((a0 - av) ** 2).mean((1, 2)).cpu().numpy())
        np.savez(f, feat=np.concatenate(feats).astype(np.float32),
                 **{f"fsens_{v}": np.concatenate(fsens[v]) for v in VIEWS},
                 **{f"asens_{v}": np.concatenate(asens[v]) for v in VIEWS})
        print(f"{name}: fsens {np.mean([np.concatenate(fsens[v]).mean() for v in VIEWS]):.4f} "
              f"asens {np.mean([np.concatenate(asens[v]).mean() for v in VIEWS]):.4f}", flush=True)
        del pol, fs
        torch.cuda.empty_cache()
    (OUT / "done").write_text("ok\n")


def cka(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    hsic = np.linalg.norm(x.T @ y) ** 2
    return hsic / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y))


def heldout(name):
    f = f"runs/eval/main/{name}/plus/results.csv"
    if not os.path.exists(f):
        return None, None
    by = {a: [] for a in PLUS}
    for r in csv.DictReader(open(f)):
        if r["success"] != "error" and r["category"] in by:
            by[r["category"]].append(int(r["success"]))
    ax = {a: 100 * np.mean(v) for a, v in by.items() if v}
    return np.mean(list(ax.values())), np.mean([ax[a] for a in APPEAR if a in ax])


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def perm_p(a, b, n=10000):
    rng = np.random.default_rng(7)
    obs = spearman(a, b)
    null = [spearman(a, rng.permutation(b)) for _ in range(n)]
    return obs, (np.sum(np.array(null) <= obs) + 1) / (n + 1)  # one-sided: negative predicted


def report():
    data = {}
    for c, s in MODELS:
        f = OUT / f"{c}_s{s}.npz"
        if f.exists():
            data[(c, s)] = dict(np.load(f))
    if not data:
        print("no E1 results yet")
        return
    t0 = {s: data[("t0", s)]["feat"] for s in (0, 1, 2) if ("t0", s) in data}
    rows = []
    for (c, s), d in data.items():
        refs = [cka(d["feat"], t0[k]) for k in t0 if not (c == "t0" and k == s)]
        drift = 1 - np.mean(refs) if refs else np.nan
        fsens = np.mean([d[f"fsens_{v}"].mean() for v in VIEWS])
        asens = np.mean([d[f"asens_{v}"].mean() for v in VIEWS])
        plus, app = heldout(f"{c}_s{s}")
        rows.append({"model": f"{c}_s{s}", "cond": c, "seed": s, "drift": drift, "fsens": fsens, "asens": asens,
                     "plus": plus, "appear": app, **{f"fs_{v}": d[f"fsens_{v}"].mean() for v in VIEWS}})
    print(f"{'model':10s}{'pretrain':>9s}{'drift':>8s}{'fsens':>8s}{'asens':>8s}" + "".join(f"{v[:6]:>8s}" for v in VIEWS)
          + f"{'Plus':>7s}{'appear':>8s}")
    for r in sorted(rows, key=lambda r: (CONDS.index(r["cond"]), r["seed"])):
        print(f"{r['model']:10s}{PRETRAIN[r['cond']]:>9s}{r['drift']:8.4f}{r['fsens']:8.4f}{r['asens']:8.4f}"
              + "".join(f"{r[f'fs_{v}']:8.4f}" for v in VIEWS)
              + (f"{r['plus']:7.1f}{r['appear']:8.1f}" if r["plus"] is not None else "      -       -"))
    ok = [r for r in rows if r["plus"] is not None and not np.isnan(r["drift"])]
    print(f"\nE1 prediction: more drift / sensitivity -> lower held-out score (Spearman, one-sided permutation p; n {len(ok)})")
    for k in ("drift", "fsens", "asens"):
        for y in ("plus", "appear"):
            if len(ok) >= 5:
                rho, pv = perm_p([r[k] for r in ok], [r[y] for r in ok])
                print(f"  {k:6s} vs {y:6s}: rho {rho:+.2f}, p {pv:.3f}")
    for k in ("drift", "fsens", "asens"):
        top = [r["model"] for r in sorted(rows, key=lambda r: -np.nan_to_num(r[k], nan=-1))[:3]]
        print(f"  top 3 by {k}: {top}")
    hit = any("t3_r_s0" in [r["model"] for r in sorted(rows, key=lambda r: -np.nan_to_num(r[k], nan=-1))[:3]]
              for k in ("drift", "fsens", "asens"))
    print(f"  T3-R s0 among the 3 most drifted or sensitive: {'holds' if hit else 'not shown'}")
    print("\nseed 0 by pretraining (exploratory, LOG-008 Section 2b): fsens / asens")
    for c in CONDS:
        r = [x for x in rows if x["cond"] == c]
        if r:
            print(f"  {c:6s} ({PRETRAIN[c]:5s}) " + "  ".join(f"s{x['seed']} {x['fsens']:.4f}/{x['asens']:.4f}" for x in sorted(r, key=lambda x: x["seed"])))
    t0cka = [cka(t0[a], t0[b]) for a in t0 for b in t0 if a < b]
    if t0cka:
        print(f"\nreference: CKA between T0 seeds {np.mean(t0cka):.4f} (drift of a T0 seed = seed noise)")


if args.run:
    run()
if args.report:
    report()
