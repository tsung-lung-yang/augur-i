"""In-distribution cost of the invariance remedies (LOG-034).

Vanilla LIBERO goal + spatial, real instruction, 10 tasks x 5 initial states each (eval_lang_removal.py
--modes real), compared with the same episodes of the instruction test (LOG-009) for T0 s0 and T3-TR s0.
Registered prediction (exploratory, one seed): each of m_invar_t3tr_s0 and m_invarrc_t3tr_s0 is
>= T3-TR s0 - 5 points.  Usage: python scripts/indist_invar.py
"""
import csv
import json
import os

SUITES = ("libero_goal", "libero_spatial")


def succ(path):
    if not os.path.exists(path):
        return None
    r = [x for x in csv.DictReader(open(path)) if x["mode"] == "real" and x["suite"] in SUITES]
    n = sum(int(x["episodes"]) for x in r)
    return (100 * sum(int(x["successes"]) for x in r) / n, n) if n else None


rows = {"t0_s0": "runs/eval/lang/t0_s0/lang.csv", "t3_tr_s0": "runs/eval/lang/t3_tr_s0/lang.csv",
        "m_invar_t3tr_s0": "runs/eval/indist/m_invar_t3tr_s0/lang.csv",
        "m_invarrc_t3tr_s0": "runs/eval/indist/m_invarrc_t3tr_s0/lang.csv"}
res = {k: succ(v) for k, v in rows.items()}
print("vanilla LIBERO goal + spatial, real instruction (success %, episodes)")
for k, v in res.items():
    print(f"  {k:20s} " + (f"{v[0]:5.1f}  (n {v[1]})" if v else "missing"))
base = res["t3_tr_s0"]
out = {k: (v[0] if v else None) for k, v in res.items()}
for k in ("m_invar_t3tr_s0", "m_invarrc_t3tr_s0"):
    if base and res[k]:
        d = res[k][0] - base[0]
        out[k + "_vs_t3tr"] = d
        print(f"(ID) {k}: {d:+.1f} vs T3-TR s0 -> {'holds' if d >= -5 else 'not shown'} (>= -5)")
    else:
        print(f"(ID) {k}: missing input")
os.makedirs("runs/eval/indist", exist_ok=True)
json.dump(out, open("runs/eval/indist/invar_summary.json", "w"), indent=1)
