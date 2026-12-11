"""Round-1 gates (LOG-066). CPU. Each gate: success(sel) - success(n1) >= +3 points on the full dev list (episode
mean), as the direction-B gate; 90% paired bootstrap interval (seed 20261209) descriptive.
  (R1-BCONF gate) seed 1 of direction B: runs/r1/b1/sel vs runs/r1/b1/n1.
  (REASONING) the reasoning line is confirmed iff the direction-B gate (seed 0) and (R1-BCONF gate) both pass.
  (R1-D3 gate) runs/r1/d3/sel vs the direction-B gate's n1 (same model, same candidate generator).
  (R1-BD3 gate) runs/r1/bd3/sel vs the same n1.
A design gate that passes is "passed, pending confirmation" (a second seed is registered separately)."""
import numpy as np

from r1_common import line_has, load


def gate(tag, sel_p, n1_p):
    a, b = load(n1_p), load(sel_p)
    if not a or not b:
        print(f"({tag}) not run or not complete")
        return None
    k = sorted(set(a) & set(b))
    x = np.array([a[i] for i in k], float)
    y = np.array([b[i] for i in k], float)
    d = 100 * (y.mean() - x.mean())
    rng = np.random.default_rng(20261209)
    bs = [100 * (y[i].mean() - x[i].mean()) for i in (rng.integers(0, len(k), len(k)) for _ in range(4000))]
    lo, hi = np.percentile(bs, [5, 95])
    print(f"({tag}) {len(k)} episodes; n1 {100 * x.mean():.1f}, sel {100 * y.mean():.1f}; sel - n1 {d:+.1f} "
          f"[90% {lo:+.1f}, {hi:+.1f}] >= +3: {'passes' if d >= 3 else 'does not pass'}")
    return d >= 3


BN1 = "runs/eval/bgate/n1/plus/results.csv"
c1 = gate("R1-BCONF gate", "runs/r1/b1/sel/plus/results.csv", "runs/r1/b1/n1/plus/results.csv")
b0 = line_has("runs/eval/bgate/report.txt", "(B-gate)", "passes") and not line_has("runs/eval/bgate/report.txt", "(B-gate)", "does not pass")
print(f"(REASONING) direction B confirmed (seed 0 and seed 1 pass): {'yes' if (b0 and c1) else 'no'}")
# LOG-070: R1-R4 (LOG-022) on the direction-B gate model, run only if seeds 0 and 1 pass
from r1_common import r_checks  # noqa: E402

for _l in r_checks()[1]:
    print(_l)
gate("R1-D3 gate", "runs/r1/d3/sel/plus/results.csv", BN1)
gate("R1-BD3 gate", "runs/r1/bd3/sel/plus/results.csv", BN1)
# LOG-067
d4 = gate("R1-D4 gate", "runs/r1/d4/sel/plus/results.csv", "runs/r1/d4/never/plus/results.csv")
nv, w1 = load("runs/r1/d4/never/plus/results.csv"), load("runs/eval/w1/t3_tt_s0/plus/results.csv")
if nv and w1:
    k = sorted(set(nv) & set(w1))
    dd = 100 * (np.mean([nv[i] for i in k]) - np.mean([w1[i] for i in k]))
    print(f"(R1-D4 check) the D4 code with theta = inf vs the W1 run of the same model: {dd:+.1f} "
          f"({'within' if abs(dd) <= 5 else 'OUTSIDE'} +/-5; outside means the D4 code itself changes the policy)")
gate("R1-D4 control", "runs/r1/d4/ctrl/plus/results.csv", "runs/r1/d4/never/plus/results.csv")
if d4:
    a, b = load("runs/r1/d4/sel/plus/results.csv"), load("runs/r1/d4/ctrl/plus/results.csv")
    if a and b:
        k = sorted(set(a) & set(b))
        dd = 100 * (np.mean([a[i] for i in k]) - np.mean([b[i] for i in k]))
        print(f"(R1-D4 detection) D4 - always-short {dd:+.1f} >= +2: {'holds' if dd >= 2 else 'not shown'} "
              "(the gain needs the detection, not only more replanning)")
gate("R1-D1 gate", "runs/r1/d1/sel/plus/results.csv", BN1)
gate("R1-D2 gate", "runs/r1/d2/sel/plus/results.csv", BN1)  # LOG-069
gate("R1-D1L gate", "runs/r1/d1l/sel/plus/results.csv", BN1)  # LOG-071: D1 head, longer lookahead


def _rate(p):  # LOG-071
    d = load(p)
    return 100.0 * sum(d.values()) / len(d) if d else None


T3TT = 26.4  # T3-TT s0 dev success (LOG-064 S5 reference)
p0, p1 = _rate(BN1), _rate("runs/r1/p1/n1/plus/results.csv")
print("(P1) not complete" if p1 is None else
      f"(P1) progress model seed 1 n1 {p1:.1f} >= T3-TT s0 + 2 ({T3TT + 2:.1f}): {'holds' if p1 >= T3TT + 2 else 'not shown'}"
      f"; seed 0 {p0:.1f}; mean {(p0 + p1) / 2:.1f}")
for s_, on, msk in (("0", BN1, "runs/r1/p/mask0/plus/results.csv"), ("1", "runs/r1/p1/n1/plus/results.csv", "runs/r1/p/mask1/plus/results.csv")):
    a_, m_ = _rate(on), _rate(msk)
    print(f"(P-MASK{s_}) not complete" if a_ is None or m_ is None else
          f"(P-MASK{s_}) progress model seed {s_}: masked {m_:.1f} - on {a_:.1f} = {m_ - a_:+.1f} <= -3 (uses its imagination): "
          f"{'holds' if m_ - a_ <= -3 else 'not shown'}")
# LOG-068: whether D2 is indicated (registered before any of its inputs is seen; D2 itself is designed on 2026-12-11)
import json  # noqa: E402
import re  # noqa: E402

try:
    cj = json.load(open("runs/r1/ceiling.json"))
except (OSError, ValueError):
    cj = {"complete": False}
sb = "runs/spec/b_report.txt"
s3 = line_has(sb, "(S3a)", "holds") and not line_has(sb, "(S3b)", "not shown")
preds, src = [], ""
try:
    txt = open("runs/r1/d1/spec.txt").read()
    preds = [float(m) for m in re.findall(r"D1 head at \d s: .*predicted gate gain ([+-][\d.]+|nan)", txt)]
    src = "D1 head"
except OSError:
    pass
if not preds and cj.get("complete"):
    preds, src = [cj[f"S6_prog{h}"]["pred"] for h in (1, 2, 3)], "direction-B head (D1 not run)"
if not cj.get("complete") or not preds:
    print("(R1-D2) D2 indicated: unknown (no ceiling or no S6)")
else:
    ok = cj["G_step"] >= 3 and not s3 and all(not (p >= 3) for p in preds)
    print(f"(R1-D2) D2 indicated: {'yes' if ok else 'no'} (G_step {cj['G_step']:+.1f}; S3 {'holds' if s3 else 'not shown'}; "
          f"S6 of the {src} at 1/2/3 s: {', '.join(f'{p:+.1f}' for p in preds)})")
