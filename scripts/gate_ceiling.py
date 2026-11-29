"""B (LOG-019): how much could gating imagination by its error recover? Offline, CPU, existing data.

For T3 and T5 (the targets with a TR dev run), on the LIBERO-Plus dev episodes of the logged TT run
(runs/eval/cond/<t>_tt_s0) and the pilot TR run (runs/eval/pilot/<t>_tr_s0), same episodes:
  switch(q)  episodes whose TT early imagination error err_early is above its q-quantile take the
             TR outcome (as if the gate had fallen back to TR there), the rest keep TT
  perfect    each episode takes max(TT, TR): the ceiling of ANY per-episode switching
All scores are LIBERO-Plus 7-axis means (axis-averaged success, %), with TT, TR and the T0 dev mean.
The median switch (q = 0.5) is the pre-specified readout; other q are descriptive. The error
quantiles come from the same episodes, so every number here is optimistic (in-sample).
Usage: python scripts/gate_ceiling.py
"""
import csv
import glob
import json
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")


def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in PLUS}


def early_errors(t):
    d = f"runs/eval/cond/{t}_tt_s0/plus"
    logs = {(f.split("/")[-3], int(os.path.basename(f)[1:5])): dict(np.load(f)) for f in glob.glob(f"{d}/*/fslog/c*.npz")}
    out = {}
    for r in csv.DictReader(open(f"{d}/results.csv")):
        if r["category"] not in PLUS or r["success"] == "error":
            continue
        L = logs.get((r["suite"], int(r["chunk"])))
        if L is None:
            continue
        j = int(r["slot"])
        err, step = L["err"][:, j], L["step"]
        end = None
        for k in ("done", "success"):
            if k in L and L[k].shape[0] > j and L[k][j].any():
                end = int(np.argmax(L[k][j]))
                break
        ok = ~np.isnan(err)
        if end is not None:
            ok &= step + 10 <= end
        e = err[ok]
        if len(e):
            out[tuple(r[k] for k in KEY)] = (float(e[:4].mean()), int(r["success"]))
    return out


def plus(scores):  # scores: {key: 0/1}
    return 100 * np.mean([np.mean([v for k, v in scores.items() if k[2] == a]) for a in PLUS
                          if any(k[2] == a for k in scores)])


summary = {}
for t in ("t3", "t5"):
    if not os.path.exists(f"runs/eval/cond/{t}_tt_s0/plus/results.csv"):
        print(f"{t}: conditional-analysis run missing")
        continue
    ee = early_errors(t)
    tr = load(f"runs/eval/pilot/{t}_tr_s0/plus/results.csv")
    t0 = [d for d in (load(f"runs/eval/pilot/t0_s{s}/plus/results.csv") for s in (0, 1, 2)) if d]
    keys = sorted(k for k in ee if k in tr and all(k in d for d in t0))
    tt_s = {k: ee[k][1] for k in keys}
    tr_s = {k: tr[k] for k in keys}
    errs = np.array([ee[k][0] for k in keys])
    t0m = np.mean([plus({k: d[k] for k in keys}) for d in t0])
    p_tt, p_tr = plus(tt_s), plus(tr_s)
    perfect = plus({k: max(tt_s[k], tr_s[k]) for k in keys})
    print(f"\n=== {t.upper()} seed 0, {len(keys)} common dev episodes (LIBERO-Plus 7-axis mean, %)")
    print(f"  TT {p_tt:.1f}   TR {p_tr:.1f}   T0 mean {t0m:.1f}")
    print(f"  {'switch above q':>15s} {'score':>7s} {'vs TT':>7s} {'vs TR':>7s} {'vs T0':>7s}  share to TR")
    rec = {"tt": p_tt, "tr": p_tr, "t0": t0m, "perfect": perfect}
    for q in (0.9, 0.75, 0.5, 0.25, 0.0):
        th = np.quantile(errs, q) if q > 0 else -1
        sw = {k: (tr_s[k] if ee[k][0] > th else tt_s[k]) for k in keys}
        sc = plus(sw)
        share = float(np.mean(errs > th))
        mark = "  <- pre-specified (median)" if q == 0.5 else ""
        print(f"  {q:15.2f} {sc:7.1f} {sc - p_tt:+7.1f} {sc - p_tr:+7.1f} {sc - t0m:+7.1f}  {share:.2f}{mark}")
        rec[f"switch_q{q}"] = sc
    print(f"  {'perfect':>15s} {perfect:7.1f} {perfect - p_tt:+7.1f} {perfect - p_tr:+7.1f} {perfect - t0m:+7.1f}  (ceiling of any switch)")
    summary[t] = rec
os.makedirs("runs/gate", exist_ok=True)
json.dump(summary, open("runs/gate/summary.json", "w"), indent=1)
print("\nNotes: q = 0 means every episode takes the TR outcome (TR itself). Thresholds are in-sample, so optimistic.")
print("'perfect' takes the better of two independent runs per episode, so it also contains luck: two runs of the")
print("SAME model would gain too (see d_line_diag.py, luck-corrected excess). Treat it as a loose upper bound only.")
