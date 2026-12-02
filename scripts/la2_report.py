"""Lookahead follow-ups: readouts (exploratory, direction only; LOG-043 Section 3).

  sk-dir     LIBERO-Plus, the pilot's episodes: sk4 - n1 > 0 and sk4 - n1 > fs4 - n1
             (scoring only inside the action-sensitive subspace S_k helps selection, and helps more
             than the full imagined future)
  indist-dir vanilla LIBERO dev, 48 episodes: (fs4 - n1) in distribution > (fs4 - n1) on LIBERO-Plus
             (selection by imagination helps more where the imagination is accurate)
  inv-dir    LIBERO-Plus, the pilot's episodes, m_invarrc_t3tt_s0 (LOG-045): (fs4 - n1) >= 0 and
             > (fs4 - n1) of T3-TT s0 (an appearance-invariant imagination is a better ruler)
  n8-dir     LIBERO-Plus, the pilot's episodes (LOG-046): fs8 - n1 > 0 and > fs4 - n1 (more candidates help)
  t2-dir     LIBERO-Plus, the pilot's episodes, T2-TT s0 (LOG-047): (fs4 - n1) >= 0 and > (fs4 - n1) of
             T3-TT s0 (a DINOv2 imagination is a better ruler)
Ceiling (LOG-046, descriptive): pass@1 = mean success of the four fs:1 runs (the pilot's n1 + three
other noise seeds); pass@4 = share of episodes solved by at least one of them. pass@4 - pass@1 is the
room any selection among 4 candidates could use (an upper bound for whole-episode choices).
Criterion of LOG-045 Section 3 as amended by LOG-046, LOG-047 and LOG-048 ("the reasoning line points up"):
  at least two of the available readouts (sk-dir, indist-dir, inv-dir, n8-dir, t2-dir) hold; or one of
  their gains
  is >= +3 episodes net while none is <= -3 episodes net; and candidate diversity (LOG-043) is not
  "little room to choose"
Each is printed as "same direction" or "not", with a 90% bootstrap interval over episodes. With
about 44-48 episodes an interval is roughly +-12 to 15 points: these are directions, not tests.
In distribution, T3-TT s0 may be near its ceiling, which leaves little room for any gain.

  python scripts/la2_report.py
"""
import csv
import json
import os
from glob import glob

import numpy as np

KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
R = "runs/eval/la2"


def load_plus(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path)) if r["success"] != "error"}


def load_vanilla(out):
    """Per-episode successes of eval_dev_vanilla.py, keyed by (suite, index)."""
    d = {}
    for f in sorted(glob(f"{out}/*_libero_*/lerobot/eval_info.json")):
        suite = "libero_" + os.path.basename(os.path.dirname(os.path.dirname(f))).split("_libero_", 1)[1]
        info = json.load(open(f))
        succ = [s for t in sorted(info["per_task"], key=lambda t: int(t["task_id"])) for s in t["metrics"]["successes"]]
        succ = succ[:12]  # 3 dev tasks x 4 initial states; the rest is batch padding
        for i, s in enumerate(succ):
            d[(suite, i)] = int(bool(s == s and s))
    return d or None


def marker(name):
    f = f"{R}/{name}.done"
    return open(f).read().strip() if os.path.exists(f) else "no marker"


def diff(a, b, keys, seed=7):
    g = 100 * (np.mean([a[x] for x in keys]) - np.mean([b[x] for x in keys]))
    rng, out = np.random.default_rng(seed), []
    for _ in range(4000):
        s = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        out.append(100 * (np.mean([a[x] for x in s]) - np.mean([b[x] for x in s])))
    lo, hi = np.percentile(out, [5, 95])
    return g, lo, hi


def main():
    for n in ("la_sk4_t3tt_s0", "la_in_n1", "la_in_fs4", "la_inv_n1", "la_inv_fs4", "la_p4_s1", "la_p4_s2", "la_p4_s3", "la_fs8", "la_t2_n1", "la_t2_fs4"):
        print(f"  {n:15s} {marker(n)}")
    print()
    # LIBERO-Plus: sk4 against the pilot's n1 and fs4 (same episodes, same candidate noise)
    sk = load_plus(f"{R}/la_sk4_t3tt_s0/plus/results.csv")
    n1 = load_plus("runs/eval/la/la_n1_t3tt_s0/plus/results.csv")
    fs4 = load_plus("runs/eval/la/la_fs4_t3tt_s0/plus/results.csv")
    plus_gap = None
    if n1 and fs4:
        k = sorted(set(n1) & set(fs4))
        plus_gap = diff(fs4, n1, k)
    if sk and n1 and fs4:
        k = sorted(set(sk) & set(n1) & set(fs4))
        g1, lo1, hi1 = diff(sk, n1, k)
        g2, lo2, hi2 = diff(fs4, n1, k)
        g3, lo3, hi3 = diff(sk, fs4, k)
        print(f"LIBERO-Plus, {len(k)} common episodes: n1 {100 * np.mean([n1[x] for x in k]):.1f}  "
              f"fs4 {100 * np.mean([fs4[x] for x in k]):.1f}  sk4 {100 * np.mean([sk[x] for x in k]):.1f}")
        print(f"  sk4 - n1  {g1:+.1f} [90% {lo1:+.1f}, {hi1:+.1f}]")
        print(f"  fs4 - n1  {g2:+.1f} [90% {lo2:+.1f}, {hi2:+.1f}]")
        print(f"  sk4 - fs4 {g3:+.1f} [90% {lo3:+.1f}, {hi3:+.1f}]")
        print(f"(sk-dir) sk4 - n1 > 0 and > fs4 - n1 -> {'same direction' if g1 > 0 and g1 > g2 else 'not'}")
        fam = {"appearance": {"Camera Viewpoints", "Light Conditions", "Background Textures", "Sensor Noise"},
               "geometric": {"Objects Layout", "Robot Initial States"}, "language": {"Language Instructions"}}
        print("  (descriptive) by family:")
        for f, cats in fam.items():
            ks = [x for x in k if x[2] in cats]
            if ks:
                print(f"    {f:10s} n {len(ks):2d}  sk4 - n1 {diff(sk, n1, ks)[0]:+6.1f}   fs4 - n1 {diff(fs4, n1, ks)[0]:+6.1f}")
    else:
        print("LIBERO-Plus sk4: not enough runs")
    print()
    a, b = load_vanilla(f"{R}/la_in_fs4"), load_vanilla(f"{R}/la_in_n1")
    if a and b:
        k = sorted(set(a) & set(b))
        g, lo, hi = diff(a, b, k)
        print(f"Vanilla LIBERO dev, {len(k)} common episodes: n1 {100 * np.mean([b[x] for x in k]):.1f}  "
              f"fs4 {100 * np.mean([a[x] for x in k]):.1f}")
        print(f"  fs4 - n1 in distribution {g:+.1f} [90% {lo:+.1f}, {hi:+.1f}]")
        if plus_gap:
            print(f"  fs4 - n1 on LIBERO-Plus (pilot) {plus_gap[0]:+.1f} [90% {plus_gap[1]:+.1f}, {plus_gap[2]:+.1f}]")
            print(f"(indist-dir) in distribution > LIBERO-Plus -> {'same direction' if g > plus_gap[0] else 'not'}")
    else:
        print("Vanilla LIBERO: not enough runs")
    print()
    ia, ib = load_plus(f"{R}/la_inv_fs4/plus/results.csv"), load_plus(f"{R}/la_inv_n1/plus/results.csv")
    inv = None
    if ia and ib:
        k = sorted(set(ia) & set(ib))
        g, lo, hi = diff(ia, ib, k)
        inv = (g, len(k))
        print(f"LIBERO-Plus, m_invarrc_t3tt_s0, {len(k)} common episodes: n1 {100 * np.mean([ib[x] for x in k]):.1f}  "
              f"fs4 {100 * np.mean([ia[x] for x in k]):.1f}")
        print(f"  fs4 - n1 {g:+.1f} [90% {lo:+.1f}, {hi:+.1f}]")
        if plus_gap:
            print(f"(inv-dir) fs4 - n1 >= 0 and > T3-TT's {plus_gap[0]:+.1f} -> "
                  f"{'same direction' if g >= 0 and g > plus_gap[0] else 'not'}")
    else:
        print("m_invarrc_t3tt lookahead: not enough runs")
    # LOG-046: ceiling and n8-dir
    print()
    seeds = [n1] + [load_plus(f"{R}/la_p4_s{i}/plus/results.csv") for i in (1, 2, 3)]
    if all(seeds):
        kk = sorted(set.intersection(*[set(x) for x in seeds]))
        p1 = 100 * np.mean([np.mean([x[k] for x in seeds]) for k in kk])
        p4 = 100 * np.mean([max(x[k] for x in seeds) for k in kk])
        print(f"Ceiling (descriptive), {len(kk)} episodes: pass@1 {p1:.1f}  pass@4 {p4:.1f}  room {p4 - p1:+.1f}")
    else:
        print("Ceiling: not enough runs")
    f8 = load_plus(f"{R}/la_fs8/plus/results.csv")
    n8 = None
    if f8 and n1 and fs4:
        k8 = sorted(set(f8) & set(n1) & set(fs4))
        g8, lo8, hi8 = diff(f8, n1, k8)
        g4 = diff(fs4, n1, k8)[0]
        n8 = (g8, len(k8), g4)
        print(f"LIBERO-Plus fs8, {len(k8)} common episodes: fs8 - n1 {g8:+.1f} [90% {lo8:+.1f}, {hi8:+.1f}]")
        print(f"(n8-dir) fs8 - n1 > 0 and > fs4 - n1 ({g4:+.1f}) -> {'same direction' if g8 > 0 and g8 > g4 else 'not'}")
    else:
        print(f"fs8: {marker('la_fs8')}")
    # LOG-047: T2-TT as the ruler
    ta, tb = load_plus(f"{R}/la_t2_fs4/plus/results.csv"), load_plus(f"{R}/la_t2_n1/plus/results.csv")
    t2 = None
    if ta and tb:
        kt = sorted(set(ta) & set(tb))
        gt, lot, hit = diff(ta, tb, kt)
        t2 = (gt, len(kt))
        print(f"LIBERO-Plus, T2-TT s0, {len(kt)} common episodes: n1 {100 * np.mean([tb[x] for x in kt]):.1f}  "
              f"fs4 {100 * np.mean([ta[x] for x in kt]):.1f}  fs4 - n1 {gt:+.1f} [90% {lot:+.1f}, {hit:+.1f}]")
        if plus_gap:
            print(f"(t2-dir) fs4 - n1 >= 0 and > T3-TT's {plus_gap[0]:+.1f} -> "
                  f"{'same direction' if gt >= 0 and gt > plus_gap[0] else 'not'}")
    else:
        print(f"T2-TT lookahead: {marker('la_t2_fs4')}")
    # LOG-045 Section 3 criterion, amended by LOG-046 and LOG-047
    print()
    dirs, gains = [], []
    if sk and n1 and fs4:
        dirs.append(g1 > 0 and g1 > g2)
        gains.append((g1, len(sorted(set(sk) & set(n1) & set(fs4)))))
    if a and b and plus_gap:
        kk = sorted(set(a) & set(b))
        gi = diff(a, b, kk)[0]
        dirs.append(gi > plus_gap[0])
        gains.append((gi, len(kk)))
    if inv and plus_gap:
        dirs.append(inv[0] >= 0 and inv[0] > plus_gap[0])
        gains.append(inv)
    if n8:
        dirs.append(n8[0] > 0 and n8[0] > n8[2])
        gains.append(n8[:2])
    if t2 and plus_gap:
        dirs.append(t2[0] >= 0 and t2[0] > plus_gap[0])
        gains.append(t2)
    net = [round(gv * nk / 100) for gv, nk in gains]  # net episodes
    cd = "unknown"
    if os.path.exists("runs/cand_div/report.txt"):
        t = open("runs/cand_div/report.txt").read()
        cd = "little" if "PRIMARY" in t and "little room to choose" in t.split("PRIMARY", 1)[1] else "ok"
    need = 2  # LOG-048
    strict = max(2, -(-len(dirs) // 2))  # the LOG-047 bar, printed as descriptive
    up_strict = (sum(dirs) >= strict or (any(x >= 3 for x in net) and not any(x <= -3 for x in net))) and cd != "little"
    up = (sum(dirs) >= need or (any(x >= 3 for x in net) and not any(x <= -3 for x in net))) and cd != "little"
    print(f"(LOG-048 criterion) readouts available {len(dirs)}/5, same direction {sum(dirs)} (need {need}), net episodes {net}, "
          f"candidate diversity {cd} -> {'points up' if up and dirs else 'does not point up'}")
    print(f"  (descriptive) the stricter LOG-047 bar, {strict} of {len(dirs)}: "
          f"{'points up' if up_strict and dirs else 'does not point up'}")
    print("\nExploratory, simulator as an oracle world model; not the registered R1-R4 tests of LOG-022 2-5.")


if __name__ == "__main__":
    main()
