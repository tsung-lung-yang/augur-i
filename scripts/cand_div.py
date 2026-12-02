"""Candidate diversity (LOG-043): is there room to choose among the policy's own candidate chunks?

The oracle lookahead pilot (LOG-041/042) found no selection effect. This offline check separates
"there was little to choose from" (candidates nearly identical) from "there was room, but the
imagination did not find it". Fixed input: 256 demonstration rows of the 1-in-50 LOG-005 validation
episodes (seed 20261207), clean and the three appearance views of E1 (jitter, randconv, noise; same
generators as e1_drift.py). Per model, input and row: N = 4 candidate chunks from independent noise
(as the lookahead samples them), first H = 10 steps (the lookahead horizon), normalised action space,
7 dims.
  err_k      MSE(candidate k, demonstration) over non-padded steps
  D          within-observation spread / error: mean over rows of the pairwise MSE between candidates,
             divided by the mean over rows and candidates of err_k. For candidates c = mu + e with
             noise variance s2 and bias b2 to the demonstration, D = 2 s2 / (b2 + s2), in [0, 2).
  G          oracle gain of a perfect chooser: 1 - mean_rows(min_k err_k) / mean_rows(mean_k err_k).
             Descriptive only: averaged over 10 x 7 numbers, err_k concentrates, so G stays small
             (about 0.17 for N = 4 even when the candidates are pure, large noise; checked on
             synthetic data before registration).
  B          within-observation spread / spread across observations (candidate 0 vs candidate 0 of
             a random other row, fixed pairing)
  grip       fraction of rows whose candidates disagree on the gripper command (raw sign) in the
             first H steps
Primary (registered, LOG-043): D of T3-TT s0, mean over the three appearance views, 90% bootstrap
over rows. D < 0.10 (candidate noise under 5% of the error): little room to choose; D >= 0.50
(candidate noise at least 25% of the error): room to choose; otherwise intermediate.
Registered prediction: D < 0.50. Every other number is descriptive.

  python scripts/cand_div.py --run       # GPU, writes runs/cand_div/<model>.npz (resumable)
  python scripts/cand_div.py --report    # CPU, writes nothing
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run", action="store_true")
p.add_argument("--report", action="store_true")
p.add_argument("--n", type=int, default=256)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--N", type=int, default=4)
p.add_argument("--H", type=int, default=10)
p.add_argument("--S", type=int, default=30000)
p.add_argument("--out", default="runs/cand_div")
args = p.parse_args()
OUT = Path(args.out)
ROW_SEED = 20261207
MODELS = [("t3_tt_s0", "runs/train/pilot/t3_tt_s0"),  # primary: the lookahead policy
          ("t0_s0", "runs/train/t0_curve_s0"),  # descriptive
          ("m_invar_t3tr_s0", "runs/train/pilot2/m_invar_t3tr_s0")]  # descriptive
INPUTS = ["clean", "jitter", "randconv", "noise"]
VIEWS = INPUTS[1:]
LO, HI = 0.10, 0.50


def cand_noise(pol, rows, k, dev):
    import torch

    c = pol.config
    out = []
    for r in rows:
        g = torch.Generator().manual_seed(ROW_SEED + 100003 * k + int(r))
        out.append(torch.randn(c.chunk_size, c.max_action_dim, generator=g))
    return torch.stack(out).to(dev)


def measures(C, demo, pad, H, grip_thr):
    """C: (N, B, T, 7) candidates; demo: (B, T, 7); pad: (B, T) bool. Returns per-row arrays."""
    C, demo, pad = C[:, :, :H], demo[:, :H], pad[:, :H]
    m = (~pad).astype(np.float64)
    se = ((C - demo[None]) ** 2).mean(-1)  # (N, B, H)
    err = (se * m[None]).sum(-1) / np.maximum(m.sum(-1), 1)[None]  # (N, B)
    n = C.shape[0]
    pw = [(((C[i] - C[j]) ** 2).mean(-1) * m).sum(-1) / np.maximum(m.sum(-1), 1)
          for i in range(n) for j in range(i + 1, n)]
    within = np.mean(pw, 0)  # (B,), same steps as err
    g = C[..., 6] > grip_thr  # (N, B, H)
    grip = (g.any(0) != g.all(0)).any(-1)  # some step where the candidates disagree
    return err.T, within, grip  # (B, N), (B,), (B,)


def run():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch

    import offline_common as O
    import train_augur as TA

    OUT.mkdir(parents=True, exist_ok=True)
    ds = O.dataset()
    st = ds.meta.stats["action"]
    mean, std = (np.asarray(st[k], dtype=np.float64).reshape(-1) for k in ("mean", "std"))
    grip_thr = float(-mean[6] / std[6])  # raw gripper 0 in normalised units
    rows, _ = O.demo_rows(ds, args.n, ROW_SEED)
    raws = [O.raw_items(ds, rows[i:i + args.batch]) for i in range(0, len(rows), args.batch)]
    gen = torch.Generator().manual_seed(4242)
    views = {}
    for v in VIEWS:  # same construction as e1_drift.py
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
    perm = np.random.default_rng(5).permutation(len(rows))
    perm = np.where(perm == np.arange(len(rows)), np.roll(perm, 1), perm)
    for name, rd in MODELS:
        f = OUT / f"{name}.npz"
        ck = f"{rd}/checkpoints/{args.S:06d}/pretrained_model"
        if f.exists():
            continue
        if not os.path.exists(f"{ck}/model.safetensors"):
            print(f"{name}: no checkpoint at {ck}; skipped", flush=True)
            continue
        pol, fs, pre = O.load(ck, ds)
        res = {}
        for inp in INPUTS:
            errs, withins, grips, c0 = [], [], [], []
            for bi, raw in enumerate(raws):
                rb = rows[bi * args.batch: bi * args.batch + len(raw["task"])]
                x = raw if inp == "clean" else {**raw, O.CAM: views[inp][bi][O.CAM], O.CAM2: views[inp][bi][O.CAM2]}
                y = O.make_batch(pre, x)
                C = torch.stack([O.actions(pol, y, cand_noise(pol, rb, k, O.dev)) for k in range(args.N)])
                C = C.cpu().numpy().astype(np.float64)
                demo = y["action"].float()[..., :7].cpu().numpy().astype(np.float64)
                pad = y["action_is_pad"].cpu().numpy().astype(bool)
                e, w, g = measures(C, demo, pad, args.H, grip_thr)
                errs.append(e)
                withins.append(w)
                grips.append(g)
                c0.append(C[0, :, :args.H])
            c0 = np.concatenate(c0)
            res[f"err_{inp}"] = np.concatenate(errs)
            res[f"within_{inp}"] = np.concatenate(withins)
            res[f"grip_{inp}"] = np.concatenate(grips)
            res[f"between_{inp}"] = ((c0 - c0[perm]) ** 2).mean((-1, -2))
        np.savez(f, rows=rows, **res)
        d = np.mean([spread(res[f"err_{v}"], res[f"within_{v}"]) for v in VIEWS])
        print(f"{name}: D(views) {d:.3f}", flush=True)
        del pol, fs
        torch.cuda.empty_cache()
    (OUT / "done").write_text("ok\n")


def gain(err):
    """err: (B, N) -> oracle gain of a perfect chooser."""
    return 1 - err.min(1).mean() / err.mean(1).mean()


def spread(err, within):
    """err: (B, N), within: (B,) -> D."""
    return within.mean() / err.mean()


def boot(pairs, n=2000, seed=11):
    """pairs: list of (err, within), same rows; resample rows jointly; statistic = mean D."""
    rng = np.random.default_rng(seed)
    B = pairs[0][0].shape[0]
    out = []
    for _ in range(n):
        i = rng.integers(0, B, B)
        out.append(np.mean([spread(e[i], w[i]) for e, w in pairs]))
    return np.percentile(out, [5, 95])


def verdict(g):
    return "little room to choose" if g < LO else ("room to choose" if g >= HI else "intermediate")


def report():
    print(f"Candidate diversity (LOG-043): N={args.N} candidates, first {args.H} steps, normalised actions")
    print(f"{'model':18s} {'input':9s} {'D':>6s} {'G':>6s} {'B':>6s} {'grip':>6s} {'err':>7s}")
    prim = None
    for name, _ in MODELS:
        f = OUT / f"{name}.npz"
        if not f.exists():
            print(f"{name}: no result")
            continue
        z = np.load(f)
        for inp in INPUTS:
            e, w, b = z[f"err_{inp}"], z[f"within_{inp}"], z[f"between_{inp}"]
            print(f"{name:18s} {inp:9s} {spread(e, w):6.3f} {gain(e):6.3f} {w.mean() / b.mean():6.3f} "
                  f"{z[f'grip_{inp}'].mean():6.3f} {e.mean():7.4f}")
        pairs = [(z[f"err_{v}"], z[f"within_{v}"]) for v in VIEWS]
        g = float(np.mean([spread(e, w) for e, w in pairs]))
        lo, hi = boot(pairs)
        line = f"{name}: D over the appearance views {g:.3f} [90% bootstrap {lo:.3f}, {hi:.3f}] -> {verdict(g)}"
        if name == MODELS[0][0]:
            prim = (g, line)
        else:
            print("  (descriptive) " + line)
    if prim is None:
        print("PRIMARY: no result for t3_tt_s0")
        return
    g, line = prim
    print("PRIMARY " + line)
    print(f"Registered prediction D < {HI}: {'holds' if g < HI else 'does not hold'}")


if __name__ == "__main__":
    if args.run:
        run()
    if args.report:
        report()
