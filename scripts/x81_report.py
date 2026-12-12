"""LOG-081 registered analysis -> stdout (the queue writes runs/x81/report.txt).  python scripts/x81_report.py
Plus mean = mean of the 7 axis rates (points); all dev comparisons are paired on the episodes both runs have."""
import csv
import os

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
D1 = "runs/eval/pilot2/d1_gate_t3tt_s0/plus/results.csv"
NOFS = "runs/eval/pilot2/gcon_nofs_t3tt_s0/plus/results.csv"
REP2 = "runs/eval/pilot2/d1_gate_t5tt_s0/plus/results.csv"
REP2_H1 = "runs/eval/pilot2/d1_gate_t5tt_s0/half1/results.csv"
T0 = [f"runs/eval/pilot/t0_s{s}/plus/results.csv" for s in (0, 1, 2)]
T5TT = [f"runs/eval/pilot/t5_tt_s{s}/plus/results.csv" for s in (0, 1)]


def rows(f):
    if not os.path.exists(f):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(f))
            if r["success"] != "error" and r["category"] in PLUS}


def plus(rs, keys):
    v = [[rs[k] for k in keys if k[2] == c] for c in PLUS]
    v = [x for x in v if x]
    return 100 * sum(sum(x) / len(x) for x in v) / len(v)


def mean_of(files, keys):
    rs = [rows(f) for f in files]
    rs = [r for r in rs if r]
    return sum(plus(r, keys) for r in rs) / len(rs) if rs else float("nan"), len(rs)


def common(*rss):
    rss = [r for r in rss if r]
    return sorted(set(rss[0]).intersection(*[set(r) for r in rss[1:]]))


def dep(path):
    if not os.path.exists(path):
        return float("nan")
    m = {}
    for r in csv.DictReader(open(path)):
        m.setdefault(r["cond"], []).append(float(r["mse"]))
    return (sum(m["off"]) / len(m["off"])) / (sum(m["own"]) / len(m["own"]))


def show(f):
    if os.path.exists(f):
        print(open(f).read().rstrip())


t0rows = [rows(f) for f in T0]
print("== generalization-line diagnostic: d1_gate recipe without the foresight loss (gcon_nofs_t3tt_s0)")
show("runs/x81/nofs.txt")
d1, nf = rows(D1), rows(NOFS)
if d1 and nf:
    k = common(d1, nf, *t0rows)
    a, b = plus(d1, k), plus(nf, k)
    t0, _ = mean_of(T0, k)
    d = a - b
    verdict = ("the foresight target contributes" if d >= 2 else "the foresight target does not contribute" if d <= 0
               else "unclear (between 0 and +2)")
    print(f"(X81-NOFS) d1_gate s0 {a:.1f} - no-foresight {b:.1f} = {d:+.1f} (paired n {len(k)}; T0 dev {t0:.1f}: "
          f"d1_gate {a - t0:+.1f}, no-foresight {b - t0:+.1f}); registered >= +2 / <= 0 -> {verdict}")
    print(f"  offline dependency off/own: no-foresight {dep('runs/o1/gcon_nofs_t3tt_s0/o1.csv'):.3f}, "
          f"d1_gate {dep('runs/o1/d1_gate_t3tt_s0/o1.csv'):.3f} (descriptive)")
else:
    print("(X81-NOFS) not judged: results missing")

print("\n== rep-v2: d1_gate recipe on the T5 target (d1_gate_t5tt_s0)")
show("runs/x81/rep2.txt")
dr, dt = dep("runs/o1/d1_gate_t5tt_s0/o1.csv"), dep("runs/o1/t5_tt_s0/o1.csv")
print(f"(M-REP2) offline dependency off/own: rep-v2 {dr:.3f} vs T5-TT s0 {dt:.3f}; registered rep-v2 < T5-TT -> "
      f"{'holds' if dr == dr and dt == dt and dr < dt else 'not shown'}")
r2 = rows(REP2)
if r2:
    t5 = [rows(f) for f in T5TT]
    k = common(r2, *t0rows, *[r for r in t5 if r])
    g = plus(r2, k) - mean_of(T0, k)[0]
    rep, n5 = (plus(r2, k) - mean_of(T5TT, k)[0]), mean_of(T5TT, k)[1]
    print(f"(X81-REP2) Plus gain vs T0 dev {g:+.1f} (paired n {len(k)}); registered >= +3 -> "
          f"{'ADVANCES (seed 1 next)' if g >= 3 else 'does not advance'}")
    print(f"(X81-REP2-R) repair: vs T5-TT dev ({n5} seeds) {rep:+.1f}; registered >= +3 -> {'holds' if rep >= 3 else 'not shown'}")
elif rows(REP2_H1):
    print("(X81-REP2) stopped at half or second half missing: see the (HALF) line above; does not advance")
else:
    print("(X81-REP2) not judged: results missing")
