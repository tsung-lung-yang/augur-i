"""Oracle lookahead pilot: readouts (exploratory, direction only; LOG-041).

Success = mean over the episodes common to all available runs (about 44; too few for the 7-axis
Plus mean). Readouts, each printed as "same direction" or "not":
  R1-dir   la_n1 < la_fs2 < la_fs4                       (success rises with N)
  R4-dir   la_fs4 > la_n1 and la_fs4 > la_med4            (selection by imagination beats random choice
                                                          and the likelihood stand-in)
  R2-dir   (la_fs4 - la_n1) on libero_10 + libero_goal > on libero_object + libero_spatial
  gate-dir la_fs4 - la_n1 >= 3                            (direction of the registered oracle gate, LOG-022 2-4)
With about 44 episodes a difference has a 90% interval of roughly +-15 points: these are directions.
The plain T3-TT s0 dev evaluation on the same episodes is printed for reference.
Descriptive (LOG-042): fs4 - n1 and med4 - n1 by perturbation family (appearance: camera, light,
background, noise; geometric: layout, initial state; language), about 6-25 episodes each. The
diagnosis expects selection by imagination to help least on the appearance family, where the
imagined future is most corrupted; no prediction is registered.

  python scripts/la_report.py
"""
import csv
import os

import numpy as np

KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
RUNS = {"n1": "la_n1", "fs2": "la_fs2", "fs4": "la_fs4", "med4": "la_med4"}
LONG, SHORT = {"libero_10", "libero_goal"}, {"libero_object", "libero_spatial"}


def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path)) if r["success"] != "error"}


def main():
    d = {k: load(f"runs/eval/la/{v}_t3tt_s0/plus/results.csv") for k, v in RUNS.items()}
    for k, v in RUNS.items():
        mk = f"runs/eval/la/{v}_t3tt_s0.done"
        status = open(mk).read().strip() if os.path.exists(mk) else "no marker"
        print(f"  {v:8s} {status}{'' if d[k] is not None else ' (no results)'}")
    have = {k: v for k, v in d.items() if v is not None}
    if "n1" not in have or len(have) < 2:
        print("not enough runs for any readout")
        return
    keys = sorted(set.intersection(*[set(v) for v in have.values()]))
    ref = load("runs/eval/pilot/t3_tt_s0/plus/results.csv")
    m = {k: 100 * np.mean([v[x] for x in keys]) for k, v in have.items()}
    print(f"\n{len(keys)} common episodes")
    for k in RUNS:
        if k in m:
            by = {s: 100 * np.mean([have[k][x] for x in keys if x[0] == s]) for s in sorted({x[0] for x in keys})}
            print(f"  {RUNS[k]:8s} {m[k]:5.1f}   " + "  ".join(f"{s.replace('libero_', '')} {v:5.1f}" for s, v in by.items()))
    if ref:
        rk = [x for x in keys if x in ref]
        print(f"  {'plain':8s} {100 * np.mean([ref[x] for x in rk]):5.1f}   (registered dev evaluation of T3-TT s0, {len(rk)} of these episodes)")

    def gain(a, b, subset=None):
        ks = [x for x in keys if subset is None or x[0] in subset]
        return 100 * (np.mean([have[a][x] for x in ks]) - np.mean([have[b][x] for x in ks]))

    def boot(a, b):
        rng, ks, out = np.random.default_rng(7), keys, []
        for _ in range(4000):
            s = [ks[i] for i in rng.integers(0, len(ks), len(ks))]
            out.append(100 * (np.mean([have[a][x] for x in s]) - np.mean([have[b][x] for x in s])))
        return np.percentile(out, [5, 95])

    print()
    if {"fs2", "fs4"} <= set(m):
        print(f"(R1-dir) n1 {m['n1']:.1f} < fs2 {m['fs2']:.1f} < fs4 {m['fs4']:.1f} -> "
              f"{'same direction' if m['n1'] < m['fs2'] < m['fs4'] else 'not'}")
    if {"fs4", "med4"} <= set(m):
        print(f"(R4-dir) fs4 - n1 {m['fs4'] - m['n1']:+.1f}, fs4 - med4 {m['fs4'] - m['med4']:+.1f} -> "
              f"{'same direction' if m['fs4'] > m['n1'] and m['fs4'] > m['med4'] else 'not'}")
    if "fs4" in m:
        gl, gs = gain("fs4", "n1", LONG), gain("fs4", "n1", SHORT)
        print(f"(R2-dir) fs4 - n1 on 10+goal {gl:+.1f} vs object+spatial {gs:+.1f} -> {'same direction' if gl > gs else 'not'}")
        lo, hi = boot("fs4", "n1")
        g = m["fs4"] - m["n1"]
        print(f"(gate-dir) fs4 - n1 {g:+.1f} [90% bootstrap {lo:+.1f}, {hi:+.1f}] -> {'same direction' if g >= 3 else 'not'}")
    fam = {"appearance": {"Camera Viewpoints", "Light Conditions", "Background Textures", "Sensor Noise"},
           "geometric": {"Objects Layout", "Robot Initial States"}, "language": {"Language Instructions"}}
    print("\n(descriptive, LOG-042) by perturbation family:")
    for f, cats in fam.items():
        ks = [x for x in keys if x[2] in cats]
        if not ks:
            continue
        line = f"  {f:10s} n {len(ks):2d}  n1 {100 * np.mean([have['n1'][x] for x in ks]):5.1f}"
        for c in ("fs4", "med4"):
            if c in have:
                line += f"   {c} - n1 {100 * (np.mean([have[c][x] for x in ks]) - np.mean([have['n1'][x] for x in ks])):+6.1f}"
        print(line)
    print("\nExploratory, simulator as an oracle world model; not the registered R1-R4 tests of LOG-022 2-5.")


if __name__ == "__main__":
    main()
