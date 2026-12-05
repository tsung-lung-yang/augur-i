"""Direction-B gate (LOG-059). CPU.

The progress-aware model b_prog_t3tt_s0 on the full dev list, twice, with the dedicated candidate generator of
lookahead.py (as the oracle gate of LOG-022/LOG-053):
  n1   AUGUR_LOOKAHEAD=fs:1    one candidate: the plain policy, equal to a random choice among candidates
  sel  AUGUR_LOOKAHEAD=prog:4  4 candidates, each run 1 s in the simulator; the one whose outcome the model's own
                               progress head reads as furthest along is executed
Gate (registered): success(sel) - success(n1) >= +3 points on the full dev list, as an episode mean.
Also reported: the 7-axis mean, a paired bootstrap 90% interval, and n1 against T3-TT s0 (does the progress objective
change the plain policy?), descriptive. Reported next to the T2 gate (runs/eval/gate/report.txt).
"""
import csv
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
B = "runs/eval/bgate"


def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in PLUS}


n1, sel = load(f"{B}/n1/plus/results.csv"), load(f"{B}/sel/plus/results.csv")
if not n1 or not sel:
    print("direction-B gate: not complete")
    raise SystemExit(0)
keys = sorted(set(n1) & set(sel))
a = np.array([n1[k] for k in keys], float)
b = np.array([sel[k] for k in keys], float)
diff = 100 * (b.mean() - a.mean())
ax = lambda d: np.mean([100 * np.mean([d[k] for k in keys if k[2] == c]) for c in PLUS])  # noqa: E731
rng = np.random.default_rng(20261207)
bs = [100 * (b[i].mean() - a[i].mean()) for i in (rng.integers(0, len(keys), len(keys)) for _ in range(4000))]
lo, hi = np.percentile(bs, [5, 95])
print(f"direction-B gate: {len(keys)} common episodes; n1 {100 * a.mean():.1f}, sel {100 * b.mean():.1f} (episode means)")
print(f"  sel - n1 {diff:+.1f} [90% paired bootstrap {lo:+.1f}, {hi:+.1f}]; 7-axis means n1 {ax(n1):.1f}, sel {ax(sel):.1f}")
t3 = load("runs/eval/pilot/t3_tt_s0/plus/results.csv")
if t3:
    k2 = sorted(set(t3) & set(n1))
    print(f"  descriptive: n1 of the progress model {100 * np.mean([n1[k] for k in k2]):.1f} vs T3-TT s0 "
          f"{100 * np.mean([t3[k] for k in k2]):.1f} ({len(k2)} episodes)")
print(f"(B-gate) sel - n1 >= +3: {'passes' if diff >= 3 else 'does not pass'}")
