"""O2 report (LOG-016): value of accurate foresight once the action expert has learned to use it.

Input: runs/o2/t5mix_s0/o1.csv (o1_test.py on the T5-TT model trained with AUGUR_MIX_TRUE=0.5;
same 2,048 validation rows, same fixed noise and the same four conditionings as O1), and, for
context, runs/o1/t5_tt_s0/o1.csv (O1 on the registered T5-TT model).
Registered predictions (LOG-016; full-chunk action MSE, primary):
  (a) true <= 0.9 x own      accurate foresight beats the model's own imagination by >= 10%
  (b) true <= 0.9 x off      accurate foresight beats no foresight by >= 10%
  (c) own  <= off            mixed training did not make the model's own imagination useless
Usage: python scripts/o2_report.py [--seed 1]   (seed 1: LOG-024; seed 0 output unchanged)
"""
import argparse
import csv
import json
import os

import numpy as np

CONDS = ["own", "true", "shuffled", "off"]


def table(path):
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    out = {}
    for key in ("mse", "mse5"):
        for s in [None] + sorted({r["suite"] for r in rows}):
            out[(s or "all", key)] = {c: np.mean([float(r[key]) for r in rows if r["cond"] == c and (s is None or r["suite"] == s)])
                                      for c in CONDS}
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
SEED = ap.parse_args().seed
o2, o1 = table(f"runs/o2/t5mix_s{SEED}/o1.csv"), table(f"runs/o1/t5_tt_s{SEED}/o1.csv")
if o2 is None:
    print("O2 not run yet")
    raise SystemExit(0)
print(f"{'':18s}" + "".join(f"{c:>10s}" for c in CONDS) + "   true/own  true/off")
for (s, key), m in o2.items():
    print(f"{s[:12]:12s}{key:>6s}" + "".join(f"{m[c]:10.4f}" for c in CONDS) + f"   {m['true'] / m['own']:8.3f}  {m['true'] / m['off']:8.3f}")
m = o2[("all", "mse")]
a, b, c = m["true"] <= 0.9 * m["own"], m["true"] <= 0.9 * m["off"], m["own"] <= m["off"]
print(f"\n(a) true <= 0.9 x own: {m['true']:.4f} vs {0.9 * m['own']:.4f} -> {'holds' if a else 'not shown'}")
print(f"(b) true <= 0.9 x off: {m['true']:.4f} vs {0.9 * m['off']:.4f} -> {'holds' if b else 'not shown'}")
print(f"(c) own <= off:        {m['own']:.4f} vs {m['off']:.4f} -> {'holds' if c else 'not shown'}")
if o1:
    p = o1[("all", "mse")]
    print(f"\ncontext, O1 on the registered T5-TT: own {p['own']:.4f}, true {p['true']:.4f}, off {p['off']:.4f}")
    print(f"O2 own vs O1 own: {m['own']:.4f} vs {p['own']:.4f} (mixed training's cost to the model's own imagination)")
os.makedirs("runs/o2", exist_ok=True)
json.dump({"a": bool(a), "b": bool(b), "c": bool(c), **{k: float(v) for k, v in m.items()}},
          open("runs/o2/summary.json" if SEED == 0 else f"runs/o2/summary_s{SEED}.json", "w"), indent=1)
