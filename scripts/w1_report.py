"""W1 and W2 (LOG-029 Section 3; implementation LOG-053). CPU, after the logged W1 run.

Input: runs/eval/w1/t3_tt_s0/plus, a closed-loop dev run of T3-TT s0 with eval_plan.py --fs_log and
AUGUR_SWE_BASIS=runs/pathb/t3_tt_s0/basis.npy (fs_log.py then also writes swe per call).
Per episode, over the calls whose 1 s future was seen before the episode ended (as cond_report.py):
  err_early  mean registered imagination error (cosine distance) over the first 4 such calls
  swe_early  mean SWE over the same calls (lookahead.sk_error: error inside S_k)
W1 (registered): AUC(swe_early) - AUC(err_early) >= 0.05, where AUC = P(score of a failed episode >
  score of a successful one) (ties count 1/2). A paired bootstrap 90% interval is descriptive.
W2 (registered): gating ceiling B (gate_ceiling.py) with swe_early in place of err_early: episodes
  above the median swe_early take the TR outcome (runs/eval/pilot/t3_tr_s0, same episodes), the rest
  keep this run's TT outcome; 7-axis mean >= 32.4 + 2. Also against TR (33.3). In-sample, optimistic.
Usage: python scripts/w1_report.py
"""
import csv
import glob
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
D = "runs/eval/w1/t3_tt_s0/plus"
TR = "runs/eval/pilot/t3_tr_s0/plus/results.csv"


def auc(score, fail):
    s, f = np.asarray(score, float), np.asarray(fail, bool)
    a, b = s[f], s[~f]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    gt = (a[:, None] > b[None]).mean()
    eq = (a[:, None] == b[None]).mean()
    return float(gt + 0.5 * eq)


def episodes():
    rows = [r for r in csv.DictReader(open(f"{D}/results.csv")) if r["category"] in PLUS and r["success"] != "error"]
    logs = {(f.split("/")[-3], int(os.path.basename(f)[1:5])): dict(np.load(f)) for f in glob.glob(f"{D}/*/fslog/c*.npz")}
    eps, miss = [], 0
    for r in rows:
        L = logs.get((r["suite"], int(r["chunk"])))
        if L is None or "swe" not in L:
            miss += 1
            continue
        j = int(r["slot"])
        err, swe, step = L["err"][:, j], L["swe"][:, j], L["step"]
        end = None
        for k in ("done", "success"):
            if k in L and L[k].shape[0] > j and L[k][j].any():
                end = int(np.argmax(L[k][j]))
                break
        ok = ~np.isnan(err) & ~np.isnan(swe)
        if end is not None:
            ok &= step + 10 <= end
        e, s = err[ok], swe[ok]
        if len(e) == 0:
            miss += 1
            continue
        eps.append({"key": tuple(r[k] for k in KEY), "axis": r["category"], "succ": int(r["success"]),
                    "err_early": float(e[:4].mean()), "swe_early": float(s[:4].mean())})
    return eps, miss


def axis_mean(d):
    return np.mean([100 * np.mean([v for k, v in d.items() if k[2] == a]) for a in PLUS if any(k[2] == a for k in d)])


if not os.path.exists(f"{D}/results.csv"):
    print("W1: not run yet")
    raise SystemExit
eps, miss = episodes()
fail = [e["succ"] == 0 for e in eps]
a_err, a_swe = auc([e["err_early"] for e in eps], fail), auc([e["swe_early"] for e in eps], fail)
rng, bs = np.random.default_rng(20261204), []
idx = np.arange(len(eps))
for _ in range(2000):
    s = rng.choice(idx, len(idx))
    bs.append(auc([eps[i]["swe_early"] for i in s], [fail[i] for i in s]) - auc([eps[i]["err_early"] for i in s], [fail[i] for i in s]))
lo, hi = np.nanpercentile(bs, [5, 95])
print(f"W1 (LOG-029, LOG-053): T3-TT s0 closed loop, {len(eps)} episodes ({miss} without a usable log), "
      f"success {100 * np.mean([e['succ'] for e in eps]):.1f}%")
print(f"  AUC for failure: err_early {a_err:.3f}, swe_early {a_swe:.3f}; difference {a_swe - a_err:+.3f} [90% {lo:+.3f}, {hi:+.3f}]")
print(f"(W1) AUC(SWE) - AUC(err_early) >= 0.05: {'holds' if a_swe - a_err >= 0.05 else 'not shown'}")

tr = {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(TR))
      if r["success"] != "error" and r["category"] in PLUS} if os.path.exists(TR) else {}
both = [e for e in eps if e["key"] in tr]
if both:
    med = np.median([e["swe_early"] for e in both])
    sw = {e["key"]: (tr[e["key"]] if e["swe_early"] > med else e["succ"]) for e in both}
    tt = {e["key"]: e["succ"] for e in both}
    trd = {e["key"]: tr[e["key"]] for e in both}
    medE = np.median([e["err_early"] for e in both])
    swE = {e["key"]: (tr[e["key"]] if e["err_early"] > medE else e["succ"]) for e in both}
    s_sw, s_tt, s_tr, s_e = axis_mean(sw), axis_mean(tt), axis_mean(trd), axis_mean(swE)
    print(f"W2: {len(both)} episodes with a TR outcome; 7-axis means: TT (this run) {s_tt:.1f}, TR {s_tr:.1f}, "
          f"median switch by err_early (this run) {s_e:.1f}, by SWE {s_sw:.1f}")
    print(f"(W2) SWE switch {s_sw:.1f} >= 32.4 + 2: {'holds' if s_sw >= 34.4 else 'not shown'}; vs TR (33.3): {s_sw - 33.3:+.1f}")
else:
    print("W2: no TR outcomes for these episodes")
