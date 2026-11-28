"""Perfect-foresight test O1 (LOG-008 Section 6-4; implementation LOG-010 Section 3).

Does accurate imagination carry extra value? For one TT checkpoint, on demonstration rows of the
1-in-50 LOG-005 validation episodes whose 1 s future exists, the action chunk is predicted with
the same fixed noise under four conditionings:
  own       the model's own imagined future (the normal model)
  true      the true future target, computed from the cached frame 1 s later exactly as in
            training (t3: through the VLM text layers with the EMA LoRA; t2: DINOv2; t5: flow)
  shuffled  the model's own imagination for a sample of another episode in the same batch
  off       conditioning tokens masked out (AUGUR_TT_OFF; exploratory, not in LOG-008)
Measure: action MSE in normalised action space, full 50-step chunk (non-padded) and first 5 steps
(the executed part, n_action_steps 5). Also the imagination error (own vs true).
Writes <out>/o1.csv (row, episode, suite, cond, mse, mse5, fs_err) and prints the summary.

  python scripts/o1_test.py --ckpt runs/train/pilot/t3_tt_s0/checkpoints/030000/pretrained_model \
      --out runs/o1/t3_tt_s0
  python scripts/o1_test.py --report           # all three targets
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--ckpt")
p.add_argument("--out")
p.add_argument("--n", type=int, default=2048)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seed", type=int, default=20261128)
p.add_argument("--cache", default="~/augur/data/foresight_cache")
p.add_argument("--report", action="store_true")
args = p.parse_args()
CONDS = ["own", "true", "shuffled", "off"]


def report():
    import json

    summ = {}
    for t in ("t2", "t3", "t5"):
        f = f"runs/o1/{t}_tt_s0/o1.csv"
        print(f"\n=== O1 {t.upper()}-TT seed 0 ===")
        if not os.path.exists(f):
            print("  not run yet")
            continue
        rows = list(csv.DictReader(open(f)))
        suites = sorted({r["suite"] for r in rows})

        def mean(cond, key, suite=None):
            v = [float(r[key]) for r in rows if r["cond"] == cond and (suite is None or r["suite"] == suite)]
            return np.mean(v) if v else np.nan

        print(f"{'':16s}" + "".join(f"{c:>11s}" for c in CONDS) + "   true vs own   own vs shuffled")
        for s in [None] + suites:
            for key in ("mse", "mse5"):
                m = {c: mean(c, key, s) for c in CONDS}
                rel = 100 * (m["own"] - m["true"]) / m["own"]
                print(f"{(s or 'all')[:12]:12s}{key:>5s}" + "".join(f"{m[c]:11.4f}" for c in CONDS)
                      + f"   {rel:+6.1f}% lower   {'own better' if m['own'] < m['shuffled'] else 'own NOT better'}")
        fe = np.mean([float(r["fs_err"]) for r in rows if r["cond"] == "own"])
        m = {c: mean(c, "mse") for c in CONDS}
        rel = 100 * (m["own"] - m["true"]) / m["own"]
        print(f"imagination error (own vs true): {fe:.4f}")
        print(f"prediction (a) true lowers action error by >= 10% (T2, T3): {rel:+.1f}% -> "
              f"{'holds' if rel >= 10 else 'not shown'}")
        print(f"prediction (c) own better than shuffled: {'holds' if m['own'] < m['shuffled'] else 'not shown'}")
        summ[t] = {"a": bool(rel >= 10), "c": bool(m["own"] < m["shuffled"]), "rel": float(rel), "b": False}
        if "libero_goal" in suites:
            g = {s: 100 * (mean('own', 'mse', s) - mean('true', 'mse', s)) / mean('own', 'mse', s) for s in suites}
            best = max(g, key=g.get)
            print(f"prediction (b) gain largest on libero_goal: per suite {', '.join(f'{k} {v:+.1f}%' for k, v in g.items())}"
                  f" -> {'holds' if best == 'libero_goal' else 'not shown'}")
            summ[t]["b"] = bool(best == "libero_goal")
    os.makedirs("runs/o1", exist_ok=True)
    json.dump(summ, open("runs/o1/summary.json", "w"), indent=1)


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
assert fs is not None and fs.mode == "tt", "O1 needs a TT checkpoint"
fut = np.load(f"{C}/libero_future.npy")
valid = np.load(f"{C}/libero_valid.npy")
assert len(fut) == len(ds)
arr = np.load(f"{C}/" + {"t2": "libero_dino.npy", "t3": "libero_emb.npy", "t5": "libero_flow.npy"}[fs.target], mmap_mode="r")
ema = fs_targets.EmaMerged(pol, args.ckpt) if fs.target == "t3" else None
rows, ep = O.demo_rows(ds, args.n, args.seed, valid=valid)
rows = rows[np.random.default_rng(args.seed + 1).permutation(len(rows))]  # mix episodes within batches
s_of = O.suite_of_task()
print(f"O1 {fs.target}-tt: {len(rows)} rows from {len(set(ep[rows]))} validation episodes", flush=True)


@torch.no_grad()
def true_target(r):
    if fs.target == "t3":
        e = torch.from_numpy(np.array(arr[fut[r]])).to(O.dev)
        with ema(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=O.dev == "cuda"):
            return AF.t3_target(pol, e).float()
    if fs.target == "t2":
        return AF.t2_target(torch.from_numpy(np.array(arr[fut[r]])).to(O.dev))
    return AF.standardise(fs, torch.from_numpy(np.array(arr[r])).to(O.dev))


f = open(out / "o1.csv", "w", newline="")
w = csv.writer(f)
w.writerow(["row", "episode", "suite", "cond", "mse", "mse5", "fs_err"])
for b0 in range(0, len(rows), args.batch):
    rb = rows[b0: b0 + args.batch]
    raw = O.raw_items(ds, rb)
    y = O.make_batch(pre, raw)
    noise = O.fixed_noise(pol, rb)
    tgt = true_target(rb)
    eb = ep[rb]
    perm = np.roll(np.arange(len(rb)), 1)
    for i in range(len(rb)):  # another episode where possible
        for sh in range(1, len(rb)):
            j = (i + sh) % len(rb)
            if eb[j] != eb[i]:
                perm[i] = j
                break
    own = {}

    def hook(cond):
        def h(z, images):
            own["z"] = z.detach().float()
            if cond == "true":
                return tgt.to(z.dtype)
            if cond == "shuffled":
                return z[torch.as_tensor(perm, device=z.device)]
            return z
        return h

    res = {}
    for cond in CONDS:
        AF.ZHAT_HOOK = hook(cond)
        AF.TT_OFF = cond == "off"
        a = O.actions(pol, y, noise)
        res[cond] = (O.action_mse(a, y), O.action_mse(a, y, first=5))
        if cond == "own":
            fe = AF.foresight_error(own["z"], tgt).cpu().numpy()
    AF.ZHAT_HOOK, AF.TT_OFF = None, False
    for i, r in enumerate(rb):
        su = s_of.get(raw["task"][i].strip().lower(), "unknown")
        for cond in CONDS:
            w.writerow([int(r), int(eb[i]), su, cond, f"{res[cond][0][i]:.6f}", f"{res[cond][1][i]:.6f}", f"{fe[i]:.6f}"])
    f.flush()
    if (b0 // args.batch) % 10 == 0:
        print(f"  {b0 + len(rb)}/{len(rows)}", flush=True)
f.close()
(out / "done").write_text("ok\n")
print("done", flush=True)
