"""S4 (LOG-064): the online version of direction 3, without a simulator. CPU, after the W1 run (LOG-053).

Input: runs/eval/w1/t3_tt_s0/plus (T3-TT s0, full dev list, eval_plan.py --fs_log). Per call, fs_log recorded the
imagination error err: cosine distance between the imagination made at a call and the target of the frame actually
seen 1 s later, along the executed actions (no lookahead, no simulator state). Per episode, err_early = mean err over
the first 4 calls whose 1 s future was seen before the episode ended (as w1_report.py).
Signal = err_early; AUC = P(signal of a failed episode > signal of a successful one), ties 1/2; paired bootstrap 90%.
Registered (LOG-064): S4 holds if AUC >= 0.60 and the lower end of the 90% interval > 0.50.
(The draft's random-subspace control is not in the W1 logs; the interval bound replaces it. Deviation, stated.)
Descriptive: the same with swe_early (the error inside S_k), and per axis.
"""
import csv
import glob
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
D = "runs/eval/w1/t3_tt_s0/plus"


def auc(score, fail):
    s, f = np.asarray(score, float), np.asarray(fail, bool)
    a, b = s[f], s[~f]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())


if not os.path.exists(f"{D}/results.csv"):
    print("S4: the W1 run is not complete")
    raise SystemExit(0)
rows = [r for r in csv.DictReader(open(f"{D}/results.csv")) if r["category"] in PLUS and r["success"] != "error"]
logs = {(f.split("/")[-3], int(os.path.basename(f)[1:5])): dict(np.load(f)) for f in glob.glob(f"{D}/*/fslog/c*.npz")}
eps = []
for r in rows:
    L = logs.get((r["suite"], int(r["chunk"])))
    if L is None:
        continue
    j = int(r["slot"])
    err, step = L["err"][:, j], L["step"]
    swe = L["swe"][:, j] if "swe" in L else np.full_like(err, np.nan)
    end = None
    for k in ("done", "success"):
        if k in L and L[k].shape[0] > j and L[k][j].any():
            end = int(np.argmax(L[k][j]))
            break
    ok = ~np.isnan(err)
    if end is not None:
        ok &= step + 10 <= end
    if ok.sum() == 0:
        continue
    eps.append({"axis": r["category"], "succ": int(r["success"]), "err": float(err[ok][:4].mean()),
                "swe": float(np.nanmean(swe[ok][:4])) if np.isfinite(swe[ok][:4]).any() else np.nan})
fail = [e["succ"] == 0 for e in eps]
a = auc([e["err"] for e in eps], fail)
rng = np.random.default_rng(20261212)
bs = []
for _ in range(4000):
    s = rng.integers(0, len(eps), len(eps))
    bs.append(auc([eps[i]["err"] for i in s], [fail[i] for i in s]))
lo, hi = np.nanpercentile(bs, [5, 95])
print(f"S4 (T3-TT s0, W1 run): {len(eps)} episodes, success {100 * (1 - np.mean(fail)):.1f}%")
print(f"  AUC(err_early) for failure {a:.3f} [90% {lo:.3f}, {hi:.3f}]")
print(f"  descriptive: AUC(swe_early) {auc([e['swe'] for e in eps], fail):.3f}")
for ax in PLUS:
    E = [e for e in eps if e["axis"] == ax]
    if E:
        print(f"    {ax:22s} n {len(E):3d}  AUC(err_early) {auc([e['err'] for e in E], [e['succ'] == 0 for e in E]):.3f}")
print(f"(S4) AUC >= 0.60 and lower end > 0.50: {'holds' if a >= 0.60 and lo > 0.50 else 'not shown'}")
