"""Round-1 remedy screening report (LOG-008, C-line): dev split, LIBERO-Plus pilot list.

Each candidate is compared with the MEAN of the T0 seeds evaluated on the dev list (0, 1 and, once
eval_t0_s2_dev has run, 2): seed noise is not shared between runs (LOG-008 Section 3b, A1), so a
same-seed T0 adds noise without removing any. Also shown: the run it started from.
Screening rule (LOG-008 Section 5): seed 0 >= +3 -> run seed 1; advance only if the mean of the two
seeds is >= +3 and each seed is >= +1. Single seed, dev split: screening only, never a finding.

Usage: python scripts/pilot2_report.py
"""
import csv
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
SHORT = ["Backgr", "Camera", "Lang", "Light", "Layout", "Init", "Noise"]
APPEAR = ["Camera Viewpoints", "Light Conditions", "Background Textures", "Sensor Noise"]
GEOM = ["Robot Initial States", "Objects Layout"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
T0REF = [r for r in ("t0_s0", "t0_s1", "t0_s2") if os.path.exists(f"runs/eval/pilot/{r}/plus/results.csv")]
CAND = {  # name: (reference runs for "T0", start run)
    "w_interp_t3tr_s0_a30": (T0REF, "t3_tr_s0"),
    "w_interp_t3tr_s0_a50": (T0REF, "t3_tr_s0"),
    "w_interp_t3tr_s0_a70": (T0REF, "t3_tr_s0"),
    "w_interp_t3r_s0_a50": (T0REF, "t3_r_s0"),
    "w_ckptavg_t0_s0": (T0REF, "t0_s0"),
    "w_soup_t0": (T0REF, None),
    "m_invar_t3tr_s0": (T0REF, "t3_tr_s0"),
    "m_drift_t3tr_s0": (T0REF, "t3_tr_s0"),
    "m_detach_t3tt_s0": (T0REF, "t3_tt_s0"),
    "m_invarrc_t3tr_s0": (T0REF, "t3_tr_s0"),
}


def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in PLUS}


def pilot(run):
    return load(f"runs/eval/pilot/{run}/plus/results.csv")


def cand(name):
    return load(f"runs/eval/pilot2/{name}/plus/results.csv")


def stats(d, keys):
    ax = {a: 100 * np.mean([d[k] for k in keys if k[2] == a]) for a in PLUS}
    return (np.mean([ax[a] for a in PLUS]), np.mean([ax[a] for a in APPEAR]), np.mean([ax[a] for a in GEOM]), ax)


print(f"T0 reference = mean of {', '.join(T0REF)} on the dev list")
print(f"{'candidate':24s}{'Plus':>7s}{'vs T0':>7s}{'vs start':>9s}{'appear':>8s}{'geom':>7s}  per-axis vs T0  -> screening")
for name, (refs, start) in CAND.items():
    c = cand(name)
    if c is None:
        print(f"{name:24s}   (not evaluated yet)")
        continue
    rs = [pilot(r) for r in refs]
    if any(r is None for r in rs):
        print(f"{name:24s}   (missing T0 dev results)")
        continue
    st = pilot(start) if start else None
    keys = sorted(set(c).intersection(*[set(r) for r in rs]) & (set(st) if st else set(c)))
    pc, ac, gc, axc = stats(c, keys)
    t0 = [stats(r, keys) for r in rs]
    pt, at, gt = (np.mean([t[i] for t in t0]) for i in range(3))
    axt = {a: np.mean([t[3][a] for t in t0]) for a in PLUS}
    vs_start = f"{pc - stats(st, keys)[0]:+9.1f}" if st else f"{'-':>9s}"
    flag = "seed 1 next" if pc - pt >= 3 else "stop"
    axes = " ".join(f"{s} {axc[a] - axt[a]:+.0f}" for s, a in zip(SHORT, PLUS))
    print(f"{name:24s}{pc:7.1f}{pc - pt:+7.1f}{vs_start}{ac - at:+8.1f}{gc - gt:+7.1f}  {axes}  -> {flag}")
print("\nappear / geom = family difference vs T0 (tier 2 looks at a pre-specified family: +5 there, no family below -3).")
