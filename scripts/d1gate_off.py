"""Imagination on vs masked for a model trained WITH conditioning dropout (LOG-035).

d1_gate_t3tt_s0 was trained with AUGUR_COND_DROPOUT=0.5 (half the samples without imagination), so
for it both conditions are in-distribution, unlike T3-TT s0 (LOG-010 Section 5 caveat).

Offline (O1 test on 2,048 validation rows; o1.csv): action MSE own / true / shuffled / off.
  Dependency ratio = MSE(off) / MSE(own).
  (G-a) d1_gate's dependency ratio is below T3-TT s0's.
Closed loop (dev list, LIBERO-Plus 7-axis mean): d1_gate with imagination on (its registered run)
vs masked (AUGUR_TT_OFF=1). Descriptive reading rule:
  masked - on >= +3 -> the imagination harms at test time; <= -3 -> it helps; otherwise no difference.
Usage: python scripts/d1gate_off.py
"""
import csv
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")


def o1(path):
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    return {c: float(np.mean([float(r["mse"]) for r in rows if r["cond"] == c]))
            for c in ("own", "true", "shuffled", "off")}


def plus(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in PLUS}


print("Offline (action MSE, full chunk)")
ratios = {}
for name, path in (("t3_tt_s0", "runs/o1/t3_tt_s0/o1.csv"), ("d1_gate_t3tt_s0", "runs/o1/d1_gate_t3tt_s0/o1.csv")):
    m = o1(path)
    if m is None:
        print(f"  {name:16s} not run yet")
        continue
    ratios[name] = m["off"] / m["own"]
    print(f"  {name:16s} own {m['own']:.4f}  true {m['true']:.4f}  shuffled {m['shuffled']:.4f}  off {m['off']:.4f}"
          f"   dependency off/own {ratios[name]:.3f}")
if len(ratios) == 2:
    ok = ratios["d1_gate_t3tt_s0"] < ratios["t3_tt_s0"]
    print(f"(G-a) d1_gate dependency {ratios['d1_gate_t3tt_s0']:.3f} vs T3-TT {ratios['t3_tt_s0']:.3f} -> "
          f"{'holds' if ok else 'not shown'}")

print("\nClosed loop (dev, LIBERO-Plus 7-axis mean, same episodes)")
on, off = plus("runs/eval/pilot2/d1_gate_t3tt_s0/plus/results.csv"), plus("runs/eval/pilot2/ttoff_d1_gate_t3tt_s0/plus/results.csv")
if on is None or off is None:
    print("  not run yet")
else:
    ks = set(on) & set(off)
    ax = {c: 100 * (np.mean([off[k] for k in ks if k[2] == c]) - np.mean([on[k] for k in ks if k[2] == c])) for c in PLUS}
    d = float(np.mean(list(ax.values())))
    print(f"  masked - on: {d:+.1f}   " + "  ".join(f"{c.split()[0][:6]} {ax[c]:+.0f}" for c in PLUS) + f"   (n {len(ks)})")
    print(f"  reading: {'the imagination harms at test time' if d >= 3 else ('the imagination helps' if d <= -3 else 'no clear difference')}")
