"""LOG-082 registered analysis -> stdout (the queue writes runs/x82/report.txt).  python scripts/x82_report.py
Plus mean = mean of the 7 axis rates (points); every comparison is paired on the episodes both runs have.
Gains vs T0 use the mean of the three T0 dev seeds on the same episodes."""
import csv
import os

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
E = "runs/eval/pilot2/{}/plus/results.csv"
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


def vs(f, refs):
    r = rows(f)
    rr = [x for x in (rows(g) for g in refs) if x]
    if not r or not rr:
        return None
    k = sorted(set(r).intersection(*[set(x) for x in rr]))
    return plus(r, k) - sum(plus(x, k) for x in rr) / len(rr)


def diff(fa, fb):
    return vs(fa, [fb])


def fmt(x):
    return "missing" if x is None else f"{x:+.1f}"


def show(f):
    if os.path.exists(f):
        print(open(f).read().rstrip())


print("== attribution (no-foresight control)")
att = [diff(E.format(f"d1_gate_t3tt_s{s}"), E.format(f"gcon_nofs_t3tt_s{s}")) for s in (0, 1)]
print(f"(X81-NOFS) d1_gate - no-foresight, seed 0 {fmt(att[0])}, seed 1 {fmt(att[1])} (seed 1 only when seed 0 was unclear)")
show("runs/x82/nofs_s1.txt")
att_ok = att[0] is not None and att[0] >= 2

print("\n== gen-v5: d1_gate recipe, foresight weight 0.3")
for j in ("gen5_s0", "gen5_s1"):
    show(f"runs/x82/{j}.txt")
g = [vs(E.format(f"gen5_fs03_t3tt_s{s}"), T0) for s in (0, 1)]
over = [diff(E.format(f"gen5_fs03_t3tt_s{s}"), E.format(f"d1_gate_t3tt_s{s}")) for s in (0, 1)]
print(f"gen-v5 vs T0: seed 0 {fmt(g[0])}, seed 1 {fmt(g[1])}; vs d1_gate (same seed): {fmt(over[0])}, {fmt(over[1])}")
for s in (0, 1):
    dose = [vs(E.format(n), T0) for n in (f"gcon_nofs_t3tt_s{s}", f"d1_gate_t3tt_s{s}", f"gen5_fs03_t3tt_s{s}")]
    print(f"  dose, seed {s} (vs T0): weight 0 {fmt(dose[0])}, 0.1 {fmt(dose[1])}, 0.3 {fmt(dose[2])} (descriptive)")
cand = all(x is not None for x in g) and sum(g) / 2 >= 3 and min(g) >= 1
print(f"(X82-CAND) two seeds mean >= +3 and each >= +1 vs T0 -> {'CANDIDATE' if cand else 'not a candidate'}")
rel = cand and att_ok
print(f"(X82-REL) candidate and (X81-NOFS) seed 0 >= +2 -> {'generalization-line candidate (related success)' if rel else 'no'}")
ind = rel and all(x is not None for x in over) and sum(over) / 2 >= 1
print(f"(X82-IND) and gen-v5 - d1_gate mean over the two seeds >= +1 -> "
      f"{'generalization-line candidate (independent success)' if ind else 'no'}")

print("\n== rep-v2 seed 1 (d1_gate recipe on T5)")
show("runs/x82/rep2_s1.txt")
r = [vs(E.format(f"d1_gate_t5tt_s{s}"), T0) for s in (0, 1)]
rr = [vs(E.format(f"d1_gate_t5tt_s{s}"), T5TT) for s in (0, 1)]
rc = all(x is not None for x in r) and sum(r) / 2 >= 3 and min(r) >= 1
print(f"rep-v2 vs T0: seed 0 {fmt(r[0])}, seed 1 {fmt(r[1])}; vs T5-TT dev mean: {fmt(rr[0])}, {fmt(rr[1])}")
print(f"(X82-REP2-CAND) two seeds mean >= +3 and each >= +1 vs T0 -> {'CANDIDATE' if rc else 'not a candidate'}")
