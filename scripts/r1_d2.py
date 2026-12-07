"""Design D2 (LOG-069): a success head on richer features of the policy's own representation.
The foresight target pools the policy's 8x8 image-token outputs (EMA LoRA) to 2x2 quadrants. D1 trained a success
head on that target and could not rank the candidates (the trigger of D2, LOG-068). D2 keeps a 4x4 grid of the same
outputs (fs_targets.Targets.frame_both, 16 tokens) and trains the same kind of head on it: if the information that
separates the candidates is lost by the quadrant pooling, this head should recover it.
  python scripts/r1_d2.py train   head on the D1 collection's "rich" logs -> runs/r1/d2/head.safetensors, train.txt
  python scripts/r1_d2.py spec    offline S6 on the ceiling's rich logs (candidate run k = 0) -> stdout
Data, labels, split, optimiser and steps are those of D1 (r1_d1.py): y = success x 0.99^(T - t); BCE; Adam lr 1e-3,
weight decay 1e-4; 4,000 steps of 512; 80/20 episode split with seed 20261207. Head: Linear(16 d, 256), GELU,
Linear(256, 1), from scratch.
(D2-S2) AUC on the validation episodes at the 4th call >= 0.60.
(D2-S6) LOG-066 S6 per horizon with this head; the best horizon's predicted gate gain >= +3.
(D2-GATE) runs iff both hold, with prog:4, that horizon and AUGUR_RICH_HEAD=runs/r1/d2/head.safetensors."""
import csv
import glob
import os
import sys

import numpy as np

from r1_common import CALLS, HEADROOM, KEY, PLUS, R1
from r1_d1 import COLL, GAMMA, auc, head

D = R1 / "d2"
HEAD = D / "head.safetensors"


def train():
    import torch
    from safetensors.torch import save_file

    rows = [r for r in csv.DictReader(open(COLL / "results.csv")) if r["success"] != "error"]
    eps = []
    for r in rows:
        f = COLL / r["suite"] / "fslog" / f"c{int(r['chunk']):04d}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if "rich" not in z.files:
            continue
        s = int(r["slot"])
        rich, step = z["rich"][:, s], z["step"]
        end = int(step[-1]) + 1
        if "done" in z.files and z["done"][s].any():
            end = int(np.argmax(z["done"][s]))
        keep = step < end
        if keep.sum() < 4:
            continue
        eps.append((int(r["success"]), rich[keep].reshape(keep.sum(), -1), step[keep], end))
    assert eps, "no collection logs with rich features"
    perm = np.random.default_rng(20261207).permutation(len(eps))
    nval = max(1, len(eps) // 5)
    val, tr = sorted(perm[:nval].tolist()), sorted(perm[nval:].tolist())
    X = np.concatenate([eps[i][1] for i in tr]).astype(np.float16)
    Y = np.concatenate([eps[i][0] * GAMMA ** (eps[i][3] - eps[i][2]) for i in tr]).astype(np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261207)
    h = head(X.shape[1]).to(dev)
    opt = torch.optim.Adam(h.parameters(), lr=1e-3, weight_decay=1e-4)
    Xg, Yg = torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)
    g = torch.Generator(device=dev).manual_seed(20261207)
    for it in range(4000):
        i = torch.randint(0, len(Xg), (512,), generator=g, device=dev)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(h(Xg[i].float()).squeeze(-1), Yg[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 1000 == 0:
            print(f"  step {it}: loss {loss.item():.4f}", flush=True)
    h.eval()
    pos, neg, allp, alln = [], [], [], []
    with torch.no_grad():
        for i in val:
            sc = torch.sigmoid(h(torch.from_numpy(eps[i][1].astype(np.float32)).to(dev))).squeeze(-1).cpu().numpy()
            (pos if eps[i][0] else neg).append(float(sc[3]) if len(sc) > 3 else float(sc[-1]))
            (allp if eps[i][0] else alln).extend(sc.tolist())
    a4, aall = auc(pos, neg), auc(allp, alln)
    D.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in h.state_dict().items()}, str(HEAD))
    lines = [f"D2 head (4x4-grid features): {len(tr)} training and {len(val)} validation episodes "
             f"({sum(eps[i][0] for i in val)} successful in validation); {len(X)} training frames",
             f"  descriptive: AUC over all validation frames {aall:.3f}",
             f"(D2-S2) AUC at the 4th call on the validation episodes {a4:.3f} >= 0.60: {'holds' if a4 >= 0.60 else 'not shown'}"]
    (D / "train.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def spec():
    import torch
    from safetensors.torch import load_file

    sd = load_file(str(HEAD))
    h = head(sd["0.weight"].shape[1])
    h.load_state_dict({k: v.float() for k, v in sd.items()})
    h.eval()
    runs = {}
    for c in CALLS:
        for k in range(4):
            d = R1 / "ceil" / f"c{c}_k{k}" / "plus"
            if not (d / "results.csv").exists():
                print("(D2-S6) the ceiling is not complete")
                print("(D2-GATE) run: no (no ceiling)")
                return
            logs = {}
            if k == 0:
                for f in glob.glob(f"{d}/*/plog/c*.npz"):
                    z = np.load(f)
                    logs[(f.split("/")[-3], int(os.path.basename(f)[1:5]))] = z if "rich" in z.files else None
            res = {}
            for r in csv.DictReader(open(d / "results.csv")):
                if r["category"] not in PLUS or r["success"] == "error":
                    continue
                cand = None
                lg = logs.get((r["suite"], int(r["chunk"])))
                if lg is not None:
                    s = int(r["slot"])
                    x = torch.from_numpy(lg["rich"][0][s].astype(np.float32))  # (4, 3, 16, d)
                    with torch.no_grad():
                        p = torch.sigmoid(h(x.flatten(2))).squeeze(-1).numpy()  # (4, 3)
                    cand = {"prog": p, "succ": lg["succ"][0][s]}
                res[tuple(r[q] for q in KEY)] = (int(r["success"]), cand)
            runs[(c, k)] = res
    if not any(v[1] is not None for v in runs[(CALLS[0], 0)].values()):
        print("(D2-S6) the ceiling has no rich features (run before LOG-069)")
        print("(D2-GATE) run: no (no rich features in the ceiling)")
        return
    eps = sorted(set.intersection(*[set(v) for v in runs.values()]))
    G, Gh = [], {1: [], 2: [], 3: []}
    for e in eps:
        for c in CALLS:
            y = np.array([runs[(c, k)][e][0] for k in range(4)], float)
            G.append(y.max() - y.mean())
            cand = runs[(c, 0)][e][1]
            for hh in (1, 2, 3):
                if cand is None:
                    Gh[hh].append(0.0)
                else:
                    sc = cand["prog"][:, hh - 1] + 10.0 * cand["succ"][:, hh - 1]
                    Gh[hh].append(y[int(np.argmax(sc))] - y.mean())
    gs = 100 * np.mean(G)
    preds = {hh: (100 * np.mean(Gh[hh]) / gs) * HEADROOM if gs > 0 else float("nan") for hh in Gh}
    best = max(preds, key=lambda x: preds[x] if preds[x] == preds[x] else -1e9)
    for hh in (1, 2, 3):
        print(f"  D2 head at {hh} s: single-call gain {100 * np.mean(Gh[hh]):+.1f}; predicted gate gain {preds[hh]:+.1f}")
    ok6 = preds[best] >= 3
    print(f"(D2-S6) best horizon {best} s (H={10 * best}): predicted gate gain {preds[best]:+.1f} >= +3: {'holds' if ok6 else 'not shown'}")
    t = (D / "train.txt").read_text() if (D / "train.txt").exists() else ""
    s2 = any(l.startswith("(D2-S2)") and "holds" in l for l in t.splitlines())
    print(f"(D2-GATE) run: yes H={10 * best}" if (ok6 and s2) else
          f"(D2-GATE) run: no (D2-S2 {'holds' if s2 else 'not shown'}, D2-S6 {'holds' if ok6 else 'not shown'})")


if __name__ == "__main__":
    {"train": train, "spec": spec}[sys.argv[1]]()
