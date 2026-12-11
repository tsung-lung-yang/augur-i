"""Design D1 (LOG-067): a progress head trained for success, on the policy's own rollouts.
  python scripts/r1_d1.py plan    collection plan: dev-split LIBERO-Plus variants of the 12 dev tasks that are NOT in the
                                  dev list (up to 5 per cell, seed 20261207) -> runs/r1/d1/plan.csv
  python scripts/r1_d1.py train   head on the collection logs -> runs/r1/d1/ckpt (the direction-B checkpoint with a new
                                  prog_head) and runs/r1/d1/train.txt (D1-S2)
  python scripts/r1_d1.py spec    offline S6 of the new head on the ceiling's logged candidate targets -> stdout (D1-S6,
                                  D1-GATE)
  python scripts/r1_d1.py spec_long   LOG-071: the same on the 5 s ceiling (runs/r1/ceil5, 88 fresh episodes), horizons
                                  1..5 s -> stdout (D1L-S6, D1L-GATE)
Label of the frame seen at env step t of an episode that ends at T (success time, or the step limit):
  y = success x 0.99^(T - t); calls after the end are dropped. Loss: BCE on y; Adam (lr 1e-3, weight decay 1e-4),
  4,000 steps of 512, from scratch, same shape as the B head (Linear(K d, 256), GELU, Linear(256, 1)).
Episodes split 80 / 20 by a fixed permutation (seed 20261207); the head is trained on the 80%.
(D1-S2) AUC, on the 20%, of the head at the 4th call (the frame at env step 15) for episode success >= 0.60.
(D1-S6) as LOG-066 S6, with the new head on the ceiling's targets, per horizon (1, 2, 3 s); the best horizon's
  predicted gate gain >= +3. (D1-GATE) runs iff (D1-S2) and (D1-S6) hold, with that horizon."""
import csv
import glob
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from r1_common import CALLS, CK_B, HEADROOM, KEY, PLUS, R1

D = R1 / "d1"
COLL = D / "collect" / "plus"
CK = D / "ckpt"
GAMMA = 0.99


def plan():
    D.mkdir(parents=True, exist_ok=True)
    used = {(r["suite"], r["orig_task"], r["category"], r["task_ids_index"])
            for r in csv.DictReader(open("env/eval_plan_plus.csv")) if r["phase"] == "pilot"}
    cells = defaultdict(list)
    for r in csv.DictReader(open("env/libero_plus_index.csv")):
        if r["split"] == "dev":
            cells[(r["suite"], r["orig_task"], r["category"])].append(r["task_ids_index"])
    rows = []
    for (suite, task, cat), ids in sorted(cells.items()):
        pool = sorted({i for i in ids if (suite, task, cat, i) not in used}, key=int)
        rng = random.Random(f"20261207-d1-{suite}-{task}-{cat}")
        for i in rng.sample(pool, min(5, len(pool))):
            rows.append(["pilot", suite, task, "dev", cat, i, 0])
    with open(D / "plan.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "suite", "orig_task", "split", "category", "task_ids_index", "rep"])
        w.writerows(rows)
    print(f"D1 collection plan: {len(rows)} episodes, none in the dev list -> {D / 'plan.csv'}")


def head(kd):
    import torch

    return torch.nn.Sequential(torch.nn.Linear(kd, 256), torch.nn.GELU(), torch.nn.Linear(256, 1))


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    p, n = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None, :]
    return float(((p > n) + 0.5 * (p == n)).mean())


def train():
    import torch
    from safetensors.torch import load_file, save_file

    rows = [r for r in csv.DictReader(open(COLL / "results.csv")) if r["success"] != "error"]
    eps = []  # (episode id, success, X (n, K*d), steps (n,))
    for r in rows:
        f = COLL / r["suite"] / "fslog" / f"c{int(r['chunk']):04d}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if "tgt" not in z.files:
            continue
        s = int(r["slot"])
        tg, step = z["tgt"][:, s], z["step"]
        succ = int(r["success"])
        end = int(step[-1]) + 1
        if "done" in z.files and z["done"][s].any():
            end = int(np.argmax(z["done"][s]))
        keep = step < end
        if keep.sum() < 4:
            continue
        eps.append((len(eps), succ, tg[keep].reshape(keep.sum(), -1).astype(np.float32), step[keep], end))
    assert eps, "no collection logs with targets"
    perm = np.random.default_rng(20261207).permutation(len(eps))
    nval = max(1, len(eps) // 5)
    val, tr = set(perm[:nval].tolist()), set(perm[nval:].tolist())

    def xy(ids):
        X = np.concatenate([eps[i][2] for i in ids])
        Y = np.concatenate([eps[i][1] * GAMMA ** (eps[i][4] - eps[i][3]) for i in ids]).astype(np.float32)
        return X, Y

    Xt, Yt = xy(sorted(tr))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261207)
    h = head(Xt.shape[1]).to(dev)
    opt = torch.optim.Adam(h.parameters(), lr=1e-3, weight_decay=1e-4)
    Xg, Yg = torch.from_numpy(Xt).to(dev), torch.from_numpy(Yt).to(dev)
    g = torch.Generator(device=dev).manual_seed(20261207)
    for it in range(4000):
        i = torch.randint(0, len(Xg), (512,), generator=g, device=dev)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(h(Xg[i]).squeeze(-1), Yg[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 1000 == 0:
            print(f"  step {it}: loss {loss.item():.4f}", flush=True)
    h.eval()
    with torch.no_grad():
        def score(X):
            return torch.sigmoid(h(torch.from_numpy(X).to(dev))).squeeze(-1).cpu().numpy()
        pos, neg, allp, alln = [], [], [], []
        for i in sorted(val):
            e = eps[i]
            sc = score(e[2])
            (pos if e[1] else neg).append(float(sc[3]) if len(sc) > 3 else float(sc[-1]))
            (allp if e[1] else alln).extend(sc.tolist())
    a4, aall = auc(pos, neg), auc(allp, alln)
    # checkpoint: the direction-B checkpoint with the new prog_head
    CK.mkdir(parents=True, exist_ok=True)
    for f in Path(CK_B).iterdir():
        t = CK / f.name
        if f.name != "augur.safetensors" and not t.exists():
            os.symlink(f.resolve(), t)
    sd = load_file(f"{CK_B}/augur.safetensors")
    new = {k: v.detach().cpu() for k, v in h.state_dict().items()}
    for k in new:
        kk = f"prog_head.{k}"
        assert kk in sd and sd[kk].shape == new[k].shape, f"{kk} missing or of another shape in the B checkpoint"
        sd[kk] = new[k].to(sd[kk].dtype).contiguous()
    save_file(sd, str(CK / "augur.safetensors"))
    lines = [f"D1 head: {len(tr)} training and {len(val)} validation episodes "
             f"({sum(eps[i][1] for i in val)} successful in validation); {len(Xt)} training frames",
             f"  descriptive: AUC over all validation frames {aall:.3f}",
             f"(D1-S2) AUC at the 4th call on the validation episodes {a4:.3f} >= 0.60: {'holds' if a4 >= 0.60 else 'not shown'}"]
    (D / "train.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def spec(cdir="ceil", hs=(1, 2, 3), tag="D1"):
    """tag D1: LOG-067 (first ceiling, 1-3 s). tag D1L: LOG-071 (ceil5: 88 fresh episodes, 1-5 s)."""
    import torch
    from safetensors.torch import load_file

    sd = load_file(str(CK / "augur.safetensors"))
    kd = sd["prog_head.0.weight"].shape[1]
    h = head(kd)
    h.load_state_dict({k[len("prog_head."):]: v.float() for k, v in sd.items() if k.startswith("prog_head.")})
    h.eval()
    runs = {}
    for c in CALLS:
        for k in range(4):
            d = R1 / cdir / f"c{c}_k{k}" / "plus"
            if not (d / "results.csv").exists():
                print(f"({tag}-S6) the ceiling is not complete")
                print(f"({tag}-GATE) run: no (no ceiling)")
                return
            res = {}
            logs = {}
            if k == 0:
                for f in glob.glob(f"{d}/*/plog/c*.npz"):
                    z = np.load(f)
                    logs[(f.split("/")[-3], int(os.path.basename(f)[1:5]))] = z if "tgt" in z.files else None
            for r in csv.DictReader(open(d / "results.csv")):
                if r["category"] not in PLUS or r["success"] == "error":
                    continue
                cand = None
                lg = logs.get((r["suite"], int(r["chunk"])))
                if lg is not None:
                    s = int(r["slot"])
                    tg = torch.from_numpy(lg["tgt"][0][s].astype(np.float32))  # (4, M, K, d)
                    with torch.no_grad():
                        p = torch.sigmoid(h(tg.flatten(2))).squeeze(-1).numpy()  # (4, M)
                    cand = {"prog": p, "succ": lg["succ"][0][s]}
                res[tuple(r[q] for q in KEY)] = (int(r["success"]), cand)
            runs[(c, k)] = res
    eps = sorted(set.intersection(*[set(v) for v in runs.values()]))
    G, Gh = [], {hh: [] for hh in hs}
    for e in eps:
        for c in CALLS:
            y = np.array([runs[(c, k)][e][0] for k in range(4)], float)
            G.append(y.max() - y.mean())
            cand = runs[(c, 0)][e][1]
            for hh in hs:
                if cand is None:
                    Gh[hh].append(0.0)
                else:
                    sc = cand["prog"][:, hh - 1] + 10.0 * cand["succ"][:, hh - 1]
                    Gh[hh].append(y[int(np.argmax(sc))] - y.mean())
    g = 100 * np.mean(G)
    preds = {hh: (100 * np.mean(Gh[hh]) / g) * HEADROOM if g > 0 else float("nan") for hh in Gh}
    best = max(preds, key=lambda x: preds[x] if preds[x] == preds[x] else -1e9)
    print(f"  {tag}: {len(eps)} episodes x {len(CALLS)} calls; perfect single-call gain G_step {g:+.1f}")
    for hh in hs:
        print(f"  D1 head at {hh} s: single-call gain {100 * np.mean(Gh[hh]):+.1f}; predicted gate gain {preds[hh]:+.1f}")
    ok6 = preds[best] >= 3
    print(f"({tag}-S6) best horizon {best} s (H={10 * best}): predicted gate gain {preds[best]:+.1f} >= +3: {'holds' if ok6 else 'not shown'}")
    s2 = (D / "train.txt").exists() and "holds" in [l for l in (D / "train.txt").read_text().splitlines() if l.startswith("(D1-S2)")][0]
    print(f"({tag}-GATE) run: yes H={10 * best}" if (ok6 and s2) else f"({tag}-GATE) run: no (D1-S2 {'holds' if s2 else 'not shown'}, D1-S6 {'holds' if ok6 else 'not shown'})")


if __name__ == "__main__":
    {"plan": plan, "train": train, "spec": spec, "spec_long": lambda: spec("ceil5", (1, 2, 3, 4, 5), "D1L")}[sys.argv[1]]()
