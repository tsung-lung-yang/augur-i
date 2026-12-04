"""Ruler check-up report (LOG-054). CPU.

Input: runs/eval/rlog/<model>/plus, eval_plan.py runs with AUGUR_LOOKAHEAD=rlog:4 (lookahead.py): at
every call 4 candidates are scored by every ruler on their simulated 1 s outcome, and one of them,
drawn at random, is executed. Per call and ruler, the executed candidate's normalised rank among the 4
(0 = the ruler's best, 1 = its worst; ties averaged; a candidate whose 1 s look reaches success counts
as best) says whether the random pick happened to be one the ruler would have chosen.
Per episode: the mean rank over its first 4 calls (as err_early), counted only up to the first call
where any candidate's 1 s look reaches success.
AUC = P(rank of a failed episode > rank of a successful one), ties 1/2: above 0.5 means that episodes
whose picks the ruler disliked fail more often, i.e. the ruler carries information about success.
Registered (LOG-054, exploratory, 44 fresh episodes per model, every 10th dev row, offset 2):
  (RC-a) AUC(fs, T2-TT) > AUC(fs, T3-TT)
  (RC-b) AUC(sk, T3-TT) > AUC(fs, T3-TT)
  (RC-c) the random-subspace control rk lies within [0.40, 0.60] for both models
  (RC-d) LOG-055: AUC(pg, T3-TT) > AUC(fs, T3-TT) (the progress-coding subspace as a ruler)
Reading (fixed): a ruler is "promising" if AUC >= 0.60 and AUC - AUC(rk) >= 0.05 on the same model.
Usage: python scripts/rlog_report.py
"""
import csv
import glob
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
RUNS = {"T3-TT s0": "runs/eval/rlog/t3_tt_s0/plus", "T2-TT s0": "runs/eval/rlog/t2_tt_s0/plus"}


def auc(score, fail):
    s, f = np.asarray(score, float), np.asarray(fail, bool)
    a, b = s[f], s[~f]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())


def ranks(score, succ, pick):
    """score (N, R), succ (N,), pick int -> (R,) normalised rank of the pick per ruler."""
    n, r = score.shape
    out = np.zeros(r)
    for j in range(r):
        s = np.where(succ, -np.inf, score[:, j])
        below = (s < s[pick]).sum()
        ties = (s == s[pick]).sum() - 1
        out[j] = (below + 0.5 * ties) / max(n - 1, 1)
    return out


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
        rk = []
        for c in range(L["score"].shape[0]):
            if L["succ"][c, j].any():
                break
            rk.append(ranks(L["score"][c, j], L["succ"][c, j], int(L["pick"][c, j])))
            if len(rk) == 4:
                break
        if rk:
            eps.append({"succ": int(r["success"]), "rank": np.mean(rk, 0)})
    return eps, names


res = {}
for model, d in RUNS.items():
    eps, names = episodes(d)
    if not eps:
        print(f"{model}: not run yet")
        continue
    fail = [e["succ"] == 0 for e in eps]
    print(f"{model}: {len(eps)} episodes, success {100 * np.mean([e['succ'] for e in eps]):.1f}%")
    rng = np.random.default_rng(20261204)
    res[model] = {}
    for j, nm in enumerate(names):
        sc = [e["rank"][j] for e in eps]
        a = auc(sc, fail)
        bs = []
        for _ in range(2000):
            s = rng.integers(0, len(eps), len(eps))
            bs.append(auc([sc[i] for i in s], [fail[i] for i in s]))
        lo, hi = np.nanpercentile(bs, [5, 95])
        res[model][nm] = a
        print(f"  ruler {nm:3s}: AUC {a:.3f} [90% {lo:.3f}, {hi:.3f}]")
    rk = res[model].get("rk", np.nan)
    for nm, a in res[model].items():
        if nm != "rk":
            ok = a >= 0.60 and a - rk >= 0.05
            print(f"  {nm}: {'promising' if ok else 'not promising'} (AUC >= 0.60 and >= rk + 0.05)")

t3, t2 = res.get("T3-TT s0", {}), res.get("T2-TT s0", {})
if t3 and t2:
    print(f"(RC-a) AUC(fs, T2-TT) {t2['fs']:.3f} > AUC(fs, T3-TT) {t3['fs']:.3f}: {'holds' if t2['fs'] > t3['fs'] else 'not'}")
if t3 and "sk" in t3:
    print(f"(RC-b) AUC(sk, T3-TT) {t3['sk']:.3f} > AUC(fs, T3-TT) {t3['fs']:.3f}: {'holds' if t3['sk'] > t3['fs'] else 'not'}")
if t3 and "pg" in t3:
    print(f"(RC-d) AUC(pg, T3-TT) {t3['pg']:.3f} > AUC(fs, T3-TT) {t3['fs']:.3f}: {'holds' if t3['pg'] > t3['fs'] else 'not'}")
if t3 and t2:
    ok = all(0.40 <= m["rk"] <= 0.60 for m in (t3, t2))
    print(f"(RC-c) random control within [0.40, 0.60] for both: {'holds' if ok else 'not'} "
          f"(T3-TT {t3['rk']:.3f}, T2-TT {t2['rk']:.3f})")
