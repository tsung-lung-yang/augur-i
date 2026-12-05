"""Direction 3 (LOG-059): disagreement between the imagination and what actually happens, as an uncertainty signal.
CPU, seconds; reads only the ruler check-up logs of LOG-054 (runs/eval/rlog/<model>/plus).

At every logged call, the 4 candidates were executed for 1 s in the simulator and each outcome was scored against
the policy's imagination by every ruler (fs: cosine distance; sk: inside S_k; pg: inside the progress basis; rk: inside
a random 10-dimensional subspace, the control). The signal used here is NOT a rank (LOG-054 used ranks): it is the
LEVEL of disagreement, the mean score over the 4 candidates, averaged over the episode's first 4 counted calls (calls
stop at the first one where any candidate's 1 s look reaches success, as in LOG-054).
AUC = P(signal of a failed episode > signal of a successful one), ties 1/2.
Registered (LOG-059), on T3-TT s0, signal fs:
  (D3-a) AUC(fs) >= 0.60
  (D3-b) AUC(fs) >= AUC(rk) + 0.05
Descriptive: sk and pg on T3-TT s0; fs and rk on T2-TT s0; paired bootstrap 90% intervals.
This is a claim about detecting trouble, separate from selection; it does not replace any gate.

LOG-060 (confirmation): --confirm reads the fresh run runs/eval/rlog/t3_tt_s0_c7/plus (44 dev episodes never used by
any ruler or lookahead readout: every 10th row, offset 7) with the same signal and registered bars:
  (D3-c) AUC(fs) >= 0.60        (D3-d) AUC(fs) >= AUC(rk) + 0.05
and, descriptively, the pooled 88 episodes (check-up + confirmation).
"""
import argparse
import csv
import glob
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
ap = argparse.ArgumentParser()
ap.add_argument("--confirm", action="store_true")
A = ap.parse_args()
RUNS = {"T3-TT s0": "runs/eval/rlog/t3_tt_s0/plus", "T2-TT s0": "runs/eval/rlog/t2_tt_s0/plus"}
if A.confirm:
    RUNS = {"T3-TT s0 (fresh, offset 7)": "runs/eval/rlog/t3_tt_s0_c7/plus"}


def auc(score, fail):
    s, f = np.asarray(score, float), np.asarray(fail, bool)
    a, b = s[f], s[~f]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())


def episodes(d):
    if not os.path.exists(f"{d}/results.csv"):
        return None, None
    rows = [r for r in csv.DictReader(open(f"{d}/results.csv")) if r["category"] in PLUS and r["success"] != "error"]
    logs = {(f.split("/")[-3], int(os.path.basename(f)[1:5])): dict(np.load(f)) for f in glob.glob(f"{d}/*/rlog/c*.npz")}
    eps, names = [], None
    for r in rows:
        L = logs.get((r["suite"], int(r["chunk"])))
        if L is None:
            continue
        names = [str(x) for x in L["rulers"]]
        j = int(r["slot"])
        lev = []
        for c in range(L["score"].shape[0]):
            if L["succ"][c, j].any():
                break
            lev.append(L["score"][c, j].mean(0))  # (R,) mean over the 4 candidates
            if len(lev) == 4:
                break
        if lev:
            eps.append({"succ": int(r["success"]), "lev": np.mean(lev, 0)})
    return eps, names


res = {}
for model, d in RUNS.items():
    eps, names = episodes(d)
    if not eps:
        print(f"{model}: no ruler check-up logs")
        continue
    fail = [e["succ"] == 0 for e in eps]
    print(f"{model}: {len(eps)} episodes, success {100 * np.mean([e['succ'] for e in eps]):.1f}%")
    rng = np.random.default_rng(20261205)
    res[model] = {}
    for j, nm in enumerate(names):
        sc = [e["lev"][j] for e in eps]
        a = auc(sc, fail)
        bs = []
        for _ in range(2000):
            s = rng.integers(0, len(eps), len(eps))
            bs.append(auc([sc[i] for i in s], [fail[i] for i in s]))
        lo, hi = np.nanpercentile(bs, [5, 95])
        res[model][nm] = (a, sc)
        print(f"  signal {nm:3s}: AUC {a:.3f} [90% {lo:.3f}, {hi:.3f}]")

if A.confirm:
    t3 = res.get("T3-TT s0 (fresh, offset 7)", {})
    if "fs" in t3 and "rk" in t3:
        a, r = t3["fs"][0], t3["rk"][0]
        print(f"(D3-c) AUC(fs) on fresh episodes {a:.3f} >= 0.60: {'holds' if a >= 0.60 else 'not shown'}")
        print(f"(D3-d) AUC(fs) - AUC(rk) {a - r:+.3f} >= 0.05: {'holds' if a - r >= 0.05 else 'not shown'}")
        print(f"direction 3 confirmation: {'reproduced' if a >= 0.60 and a - r >= 0.05 else 'not reproduced'}")
        e0, n0 = episodes("runs/eval/rlog/t3_tt_s0/plus")
        if e0:
            pooled = e0 + episodes(RUNS["T3-TT s0 (fresh, offset 7)"])[0]
            f = [e["succ"] == 0 for e in pooled]
            for nm in ("fs", "rk"):
                j = n0.index(nm)
                print(f"  descriptive, pooled {len(pooled)} episodes: AUC({nm}) {auc([e['lev'][j] for e in pooled], f):.3f}")
    else:
        print("(D3-c), (D3-d): no confirmation logs")
    raise SystemExit(0)
t3 = res.get("T3-TT s0", {})
if "fs" in t3 and "rk" in t3:
    a, r = t3["fs"][0], t3["rk"][0]
    print(f"(D3-a) AUC(fs, T3-TT) {a:.3f} >= 0.60: {'holds' if a >= 0.60 else 'not shown'}")
    print(f"(D3-b) AUC(fs) - AUC(rk) {a - r:+.3f} >= 0.05: {'holds' if a - r >= 0.05 else 'not shown'}")
    both = a >= 0.60 and a - r >= 0.05
    print(f"direction 3 (T3-TT s0, fs): {'promising' if both else 'not promising'}")
else:
    print("(D3-a), (D3-b): no T3-TT s0 logs")
