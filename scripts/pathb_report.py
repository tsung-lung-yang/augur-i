"""Path B direction check, closed loop (LOG-027 Section 5, S_k from LOG-037 Section 4; jobs in LOG-040).

T3-TT s0 on the dev list with its imagination shifted at every call by the same norm, either along a
random unit direction inside its sensitive subspace S_k (pathb_sk) or along a random unit direction of
the whole space (pathb_rand). The norm was calibrated offline (s4_projection.py --calib) so that the
S_k shift raises the action MSE by about 5%.
Registered rule (LOG-027 Section 5): path B's training methods go ahead only if the structured shift
lowers the closed-loop success by at least 3 points more than the random shift, i.e.
    Plus(rand) - Plus(sk) >= 3.
Plus = mean over the 7 LIBERO-Plus axes, on the episodes common to all three runs.

  python scripts/pathb_report.py            # CPU, prints; writes nothing
"""
import csv
import json
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
RUNS = {"unshifted": "runs/eval/pilot/t3_tt_s0/plus/results.csv",
        "sk": "runs/eval/pilot2/pathb_sk_t3tt_s0/plus/results.csv",
        "rand": "runs/eval/pilot2/pathb_rand_t3tt_s0/plus/results.csv"}
CALIB = "runs/pathb/t3_tt_s0/calib.json"


def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in PLUS}


def plus(d, keys):
    return float(np.mean([100 * np.mean([d[k] for k in keys if k[2] == a]) for a in PLUS]))


def main():
    if os.path.exists(CALIB):
        c = json.load(open(CALIB))
        print(f"shift size {c['size']:.4f} ({c['c']:.4f} x mean |z| {c['rms_norm_z']:.4f}); offline target "
              f"+{100 * c['target']:.0f}% action MSE{'' if c.get('reached', True) else ' (NOT reached)'}")
    d = {k: load(v) for k, v in RUNS.items()}
    missing = [k for k, v in d.items() if v is None]
    if missing:
        print(f"not complete; missing: {missing}")
        return
    keys = sorted(set.intersection(*[set(v) for v in d.values()]))
    p = {k: plus(v, keys) for k, v in d.items()}
    for k in RUNS:
        print(f"  {k:10s} Plus {p[k]:5.1f}  ({len(keys)} common episodes)")
    diff = p["rand"] - p["sk"]
    rng = np.random.default_rng(5)
    by = {a: [k for k in keys if k[2] == a] for a in PLUS}
    boot = []
    for _ in range(5000):
        s = {a: [v[i] for i in rng.integers(0, len(v), len(v))] for a, v in by.items()}
        boot.append(np.mean([100 * (np.mean([d["rand"][k] for k in s[a]]) - np.mean([d["sk"][k] for k in s[a]])) for a in PLUS]))
    lo, hi = np.percentile(boot, [5, 95])
    print(f"  rand - sk {diff:+.1f} [90% paired bootstrap {lo:+.1f}, {hi:+.1f}]; "
          f"sk - unshifted {p['sk'] - p['unshifted']:+.1f}; rand - unshifted {p['rand'] - p['unshifted']:+.1f}")
    print(f"(path B gate, LOG-027 Section 5) Plus(rand) - Plus(sk) >= 3 -> "
          f"{'holds: path B training goes ahead' if diff >= 3 else 'not shown: path B training does not go ahead'}")


if __name__ == "__main__":
    main()
