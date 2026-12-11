"""LOG-073 report: held-out (588) results of the dev-selected methods against the LOG-007 main matrix.
Plus mean = mean of the 7 axis success rates (as scripts/stage1_report.py). Writes to stdout."""
import csv
import os

import numpy as np

P = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions", "Objects Layout",
     "Robot Initial States", "Sensor Noise"]


def plus(name):
    f = f"runs/eval/main/{name}/plus/results.csv"
    if not os.path.exists(f):
        return None
    r = [x for x in csv.DictReader(open(f)) if x["success"] != "error" and x["category"] in P]
    return float(np.mean([100 * np.mean([int(x["success"]) for x in r if x["category"] == c]) for c in P]))


T0 = [plus(f"t0_s{s}") for s in range(3)]
t0 = float(np.mean(T0))
ref = {"T3-TR": np.mean([plus(f"t3_tr_s{s}") for s in range(3)]), "T3-TT": np.mean([plus(f"t3_tt_s{s}") for s in range(3)])}
print(f"held-out Plus mean: T0 {t0:.1f} (seeds {', '.join(f'{v:.1f}' for v in T0)}); T3-TR {ref['T3-TR']:.1f}; T3-TT {ref['T3-TT']:.1f}")
for tag, base, ctrl in (("HO-m", "m_invar_t3tr", "T3-TR"), ("HO-d", "d1_gate_t3tt", "T3-TT")):
    v = [plus(f"{base}_s{s}") for s in range(2)]
    if v[0] is not None and v[1] is None:  # LOG-078: seed 1 on held-out is deferred
        print(f"({tag}) {base}: not judged (seed 1 deferred, LOG-078). Descriptive, one seed: seed 0 {v[0]:.1f}, "
              f"vs T0 {v[0] - t0:+.1f}; vs {ctrl} {v[0] - ref[ctrl]:+.1f}")
        continue
    if None in v:
        print(f"({tag}) {base}: not complete ({v})")
        continue
    d = [x - t0 for x in v]
    ok = np.mean(d) >= 3 and min(d) >= 1
    print(f"({tag}) {base} s0, s1: {v[0]:.1f}, {v[1]:.1f}; vs T0 {d[0]:+.1f}, {d[1]:+.1f}, mean {np.mean(d):+.1f}; "
          f"mean >= +3 and each >= +1: {'holds' if ok else 'not shown'}")
    print(f"  descriptive: vs {ctrl} (held-out, 3 seeds) {np.mean(v) - ref[ctrl]:+.1f}")
