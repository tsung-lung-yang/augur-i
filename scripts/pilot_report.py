"""Pilot report (LOG-001 section 6): per-axis success of every pilot run found, and the gate.

Gate, as registered:
  pass iff  [ T3-TR vs T3-R on the LIBERO-Plus subset: mean delta >= +3 and the same sign in
              both seeds, or at least two axes with delta >= +5 and the same sign in both seeds ]
       and  [ T3-TR vs T0 non-inferior: mean delta > -3 ]
  "LIBERO-Plus subset mean" = unweighted mean of the 7 LIBERO-Plus axis success rates (all axes
  have equal episode counts); deltas in percentage points; seed-level values are averaged.
M1 early evidence (recorded only): T3-TT - T3-TR on LIBERO-PRO Position and on light.
Usage: python scripts/pilot_report.py [--seeds 0,1]
"""
import argparse
import collections
import csv
import os

p = argparse.ArgumentParser()
p.add_argument("--seeds", default="0,1")
p.add_argument("--root", default="runs/eval/pilot")
args = p.parse_args()
SEEDS = [int(s) for s in args.seeds.split(",")]
CONDS = ["t0", "t3_tr", "t3_tt", "t3_r", "t5_tr", "t5_tt"]
PRO = "pro_position"


def rates(run):
    by = collections.defaultdict(list)
    complete = True
    for part in ("plus", "pro"):
        f = f"{args.root}/{run}/{part}/results.csv"
        if not os.path.exists(f):
            complete = False
            continue
        for r in csv.DictReader(open(f)):
            if r["success"] != "error":
                by[r["category"]].append(int(r["success"]))
    return {c: 100 * sum(v) / len(v) for c, v in by.items() if v}, complete


R, done = {}, {}
for s in SEEDS:
    for c in CONDS:
        r, ok = rates(f"{c}_s{s}")
        if r:
            R[(c, s)], done[(c, s)] = r, ok
axes = sorted({a for r in R.values() for a in r})
plus_axes = [a for a in axes if a != PRO]


def plus_mean(c, s):
    r = R.get((c, s))
    if not r or any(a not in r for a in plus_axes):
        return None
    return sum(r[a] for a in plus_axes) / len(plus_axes)


for s in SEEDS:
    cs = [c for c in CONDS if (c, s) in R]
    if not cs:
        continue
    print(f"\n=== seed {s} ===")
    print(f"{'axis':24s}" + "".join(f"{c:>8s}" for c in cs))
    for a in axes:
        print(f"{a:24s}" + "".join(f"{R[(c, s)].get(a, float('nan')):7.1f}%" for c in cs))
    print(f"{'Plus mean (7 axes)':24s}" + "".join(
        f"{plus_mean(c, s):7.1f}%" if plus_mean(c, s) is not None else "     n/a" for c in cs))
    inc = [c for c in cs if not done[(c, s)]]
    if inc:
        print("  (incomplete: " + ", ".join(inc) + ")")

print("\n=== gate (LOG-001 section 6) ===")
both = [s for s in SEEDS if plus_mean("t3_tr", s) is not None and plus_mean("t3_r", s) is not None]
d_main = {s: plus_mean("t3_tr", s) - plus_mean("t3_r", s) for s in both}
for s in both:
    print(f"  seed {s}: T3-TR - T3-R  Plus mean {d_main[s]:+.1f}")
if len(both) == len(SEEDS):
    mean_d = sum(d_main.values()) / len(both)
    same = all(d > 0 for d in d_main.values()) or all(d < 0 for d in d_main.values())
    cond_a = mean_d >= 3 and same and mean_d > 0
    ax_ok = []
    for a in plus_axes:
        ds = [R[("t3_tr", s)][a] - R[("t3_r", s)][a] for s in SEEDS]
        md = sum(ds) / len(ds)
        if md >= 5 and all(d > 0 for d in ds):
            ax_ok.append(f"{a} ({md:+.1f})")
    cond_b = len(ax_ok) >= 2
    print(f"  mean over seeds {mean_d:+.1f}, same sign in both seeds: {same}  -> (a) {'met' if cond_a else 'not met'}")
    print(f"  axes with mean delta >= +5 and positive in both seeds: {len(ax_ok)} {ax_ok}  -> (b) {'met' if cond_b else 'not met'}")
    ni = [plus_mean("t3_tr", s) - plus_mean("t0", s) for s in SEEDS if plus_mean("t0", s) is not None and plus_mean("t3_tr", s) is not None]
    if len(ni) == len(SEEDS):
        mni = sum(ni) / len(ni)
        print(f"  non-inferiority T3-TR - T0: per seed {[round(x, 1) for x in ni]}, mean {mni:+.1f}  -> {'met' if mni > -3 else 'not met'}")
        print("  GATE:", "PASS" if (cond_a or cond_b) and mni > -3 else "FAIL")
    else:
        print("  non-inferiority: waiting for T0 / T3-TR in every seed")
else:
    print(f"  waiting: T3-TR and T3-R needed in seeds {SEEDS} (have {both})")

print("\n=== M1 early evidence (recorded only) ===")
for s in SEEDS:
    for tgt in ("t3", "t5"):
        tr, tt = R.get((f"{tgt}_tr", s)), R.get((f"{tgt}_tt", s))
        if tr and tt:
            vals = [f"{a}: {tt[a] - tr[a]:+.1f}" for a in (PRO, "Light Conditions") if a in tr and a in tt]
            pm = (plus_mean(f"{tgt}_tt", s) or 0) - (plus_mean(f"{tgt}_tr", s) or 0)
            print(f"  seed {s} {tgt.upper()}-TT - {tgt.upper()}-TR: " + ", ".join(vals) + f", Plus mean {pm:+.1f}")
