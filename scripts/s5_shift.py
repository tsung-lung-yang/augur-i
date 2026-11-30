"""S5: what the imagination's top principal components encode, and how far appearance views move
the imagination (LOG-032).

Same validation rows, views and view seeds as S2/S4 (1,024 rows; colour jitter, RandConv, pixel
noise sd 0.03). For a checkpoint (TT or TR; z_hat is computed in both modes):
  - clean z over all rows; top-10 principal components (as S3/S4);
  - per component: variance share; eta^2 of its score on task identity and on suite; R^2 on the
    episode phase (frame / episode length, linear + quadratic);
  - per view: normalised shift  E||z(view) - z(clean)||^2 / trace(Cov(z clean)),
    and the share of that shift lying in each top-10 component.

  python scripts/s5_shift.py --ckpt <pretrained_model> --out runs/s5/<name>
  python scripts/s5_shift.py --report
Registered predictions (LOG-032):
  (S5-a) T2-TT and T3-TT, seeds 0 and 1 (holds if in >= 3 of 4): the top-10 components mainly
         encode the scene: variance-weighted mean eta^2(task) >= 0.5 and > variance-weighted R^2(phase).
  (S5-b) TR models vs T3-TR s0: m_invar lowers the normalised jitter-view shift by >= 30%;
         m_invarrc lowers the normalised RandConv-view shift by >= 30%.
  (S5-c) LOG-034: m_invarrc_t3tt_s0 lowers the normalised RandConv-view shift by >= 30% vs T3-TT s0.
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
p.add_argument("--k", type=int, default=10)
p.add_argument("--report", action="store_true")
p.add_argument("--cache", default="~/augur/data/foresight_cache")
args = p.parse_args()
VIEWS = ["jitter", "randconv", "noise"]
TT_MODELS = ("t2_tt_s0", "t3_tt_s0", "t2_tt_s1", "t3_tt_s1")


def eta2(score, groups):
    score = np.asarray(score, float)
    tot = ((score - score.mean()) ** 2).sum()
    if tot <= 0:
        return float("nan")
    btw = sum(len(score[groups == g]) * (score[groups == g].mean() - score.mean()) ** 2 for g in np.unique(groups))
    return float(btw / tot)


def r2_phase(score, ph):
    X = np.stack([np.ones_like(ph), ph, ph ** 2], 1)
    beta, *_ = np.linalg.lstsq(X, score, rcond=None)
    res = score - X @ beta
    tot = ((score - score.mean()) ** 2).sum()
    return float(1 - (res ** 2).sum() / tot) if tot > 0 else float("nan")


def analyse(Zc, DZ, task, suite, phase, k):
    """Zc (N, D) clean; DZ {view: (N, D)}; returns the summary dict (also used by the test)."""
    mu = Zc.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Zc - mu, full_matrices=False)
    V = Vt[:k]
    var = S ** 2
    vshare = var[:k] / var.sum()
    sc = (Zc - mu) @ V.T
    comp = []
    for j in range(k):
        comp.append({"var_share": float(vshare[j]), "eta2_task": eta2(sc[:, j], task),
                     "eta2_suite": eta2(sc[:, j], suite), "r2_phase": r2_phase(sc[:, j], phase)})
    w = vshare / vshare.sum()
    out = {"components": comp,
           "weighted_eta2_task": float(sum(w[j] * comp[j]["eta2_task"] for j in range(k))),
           "weighted_eta2_suite": float(sum(w[j] * comp[j]["eta2_suite"] for j in range(k))),
           "weighted_r2_phase": float(sum(w[j] * comp[j]["r2_phase"] for j in range(k))),
           "top_var_share": float(vshare.sum()), "views": {}}
    trace = float(var.sum() / len(Zc))
    for v, d in DZ.items():
        e = (d ** 2).sum(1)
        pc = ((d @ V.T) ** 2)
        out["views"][v] = {"norm_shift": float(e.mean() / trace),
                           "top_share": float(pc.sum(1).mean() / e.mean()) if e.mean() > 0 else float("nan"),
                           "per_pc_share": [float(x) for x in (pc.mean(0) / e.mean())]}
    return out


def report():
    res = {}
    for f in sorted(Path("runs/s5").glob("*/summary.json")):
        res[f.parent.name] = json.load(open(f))
    for name, r in res.items():
        print(f"\n=== {name}  (top-{len(r['components'])} variance share {r['top_var_share']:.2f})")
        print("   pc  var    eta2(task) eta2(suite) R2(phase)   " + "  ".join(f"{v[:8]:>8s}" for v in VIEWS))
        for j, c in enumerate(r["components"]):
            sh = "  ".join(f"{r['views'][v]['per_pc_share'][j]:8.3f}" for v in VIEWS if v in r["views"])
            print(f"  {j + 1:3d}  {c['var_share']:.3f}   {c['eta2_task']:.2f}       {c['eta2_suite']:.2f}       "
                  f"{c['r2_phase']:.2f}      {sh}")
        print(f"  weighted: eta2(task) {r['weighted_eta2_task']:.2f}, eta2(suite) {r['weighted_eta2_suite']:.2f}, "
              f"R2(phase) {r['weighted_r2_phase']:.2f}")
        for v in VIEWS:
            if v in r["views"]:
                x = r["views"][v]
                print(f"  {v:9s} normalised shift {x['norm_shift']:.4f}; share in the top {len(r['components'])} "
                      f"{100 * x['top_share']:.1f}%")
    print()
    n = na = 0
    for t in TT_MODELS:
        if t in res:
            r = res[t]
            ok = r["weighted_eta2_task"] >= 0.5 and r["weighted_eta2_task"] > r["weighted_r2_phase"]
            n += 1
            na += ok
            print(f"(S5-a) {t}: eta2(task) {r['weighted_eta2_task']:.2f} vs R2(phase) {r['weighted_r2_phase']:.2f} "
                  f"-> {'holds' if ok else 'not shown'}")
    if n:
        print(f"(S5-a) {na}/{n} -> {'holds' if n == 4 and na >= 3 else ('not shown' if n == 4 else 'incomplete')}")
    for name, view, bname, tag in (("m_invar_t3tr_s0", "jitter", "t3_tr_s0", "S5-b"),
                                   ("m_invarrc_t3tr_s0", "randconv", "t3_tr_s0", "S5-b"),
                                   ("m_invarrc_t3tt_s0", "randconv", "t3_tt_s0", "S5-c")):  # S5-c: LOG-034
        base = res.get(bname)
        if base and name in res:
            b0, b1 = base["views"][view]["norm_shift"], res[name]["views"][view]["norm_shift"]
            red = 1 - b1 / b0 if b0 > 0 else float("nan")
            print(f"({tag}) {name}: {view} shift {b1:.4f} vs {bname} {b0:.4f} -> {100 * red:+.0f}% lower "
                  f"-> {'holds' if red >= 0.30 else 'not shown'}")
        elif name not in res:
            print(f"({tag}) {name}: not run yet")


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
assert fs is not None, "S5 needs a foresight checkpoint"
valid = np.load(f"{C}/libero_valid.npy")
rows, ep = O.demo_rows(ds, args.n, args.seed, valid=valid)
rows = rows[np.random.default_rng(args.seed + 1).permutation(len(rows))]  # same rows and order as S2
fr = np.asarray(ds.meta.episodes["dataset_from_index"])
to = np.asarray(ds.meta.episodes["dataset_to_index"])
s_of = O.suite_of_task()
print(f"S5 {fs.target}-{fs.mode}: {len(rows)} rows", flush=True)


def view_images(x, v, vi, b0):  # identical to s2_paths.py
    torch.manual_seed(1000 + 100 * vi + b0)
    if v == "jitter":
        return TA._jitter(x, TA.INVAR_JITTER).clamp(0, 1)
    if v == "randconv":
        return TA._randconv(x).clamp(0, 1)
    g = torch.Generator().manual_seed(2000 + 100 * vi + b0)
    return (x + 0.03 * torch.randn(x.shape, generator=g)).clamp(0, 1)


Zc, DZ, task, suite, phase = [], {v: [] for v in VIEWS}, [], [], []
for b0 in range(0, len(rows), args.batch):
    rb = rows[b0: b0 + args.batch]
    raw = O.raw_items(ds, rb)
    noise = O.fixed_noise(pol, rb)
    store = {}

    def capture(key):
        def h(z, images):
            store[key] = z.detach().float().clone()
            return z
        return h

    AF.ZHAT_HOOK = capture("clean")
    O.actions(pol, O.make_batch(pre, raw), noise)
    for vi, v in enumerate(VIEWS):
        rv = dict(raw)
        rv[O.CAM] = view_images(raw[O.CAM], v, vi, b0)
        rv[O.CAM2] = view_images(raw[O.CAM2], v, vi, b0 + 1)
        AF.ZHAT_HOOK = capture(v)
        O.actions(pol, O.make_batch(pre, rv), noise)
    AF.ZHAT_HOOK = None
    n = len(rb)
    Zc.append(store["clean"].reshape(n, -1).cpu().numpy())
    for v in VIEWS:
        DZ[v].append((store[v] - store["clean"]).reshape(n, -1).cpu().numpy())
    for i, r in enumerate(rb):
        e = ep[int(r)]
        task.append(raw["task"][i].strip().lower())
        suite.append(s_of.get(raw["task"][i].strip().lower(), "unknown"))
        phase.append((int(r) - fr[e]) / max(1, to[e] - fr[e] - 1))
    if (b0 // args.batch) % 8 == 0:
        print(f"  {b0 + n}/{len(rows)}", flush=True)

res = analyse(np.concatenate(Zc), {v: np.concatenate(DZ[v]) for v in VIEWS},
              np.array(task), np.array(suite), np.array(phase, float), args.k)
res.update({"ckpt": args.ckpt, "mode": fs.mode, "target": fs.target, "rows": int(len(rows))})
json.dump(res, open(out / "summary.json", "w"), indent=1)
(out / "done").write_text("ok\n")
print("done", flush=True)
