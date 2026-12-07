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
gate("R1-D3 gate", "runs/r1/d3/sel/plus/results.csv", BN1)
gate("R1-BD3 gate", "runs/r1/bd3/sel/plus/results.csv", BN1)
