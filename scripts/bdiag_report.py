"""Diagnostics of the direction-B gate (LOG-062). CPU; reads the per-call logs that prog:4 writes in the gate's sel run
(runs/eval/bgate/sel/plus/<suite>/plog/c*.npz: prog, succ, pick, zprog, fsd) and both gate runs' results.csv.

Counted calls, as in LOG-054: an episode's calls up to (not including) the first call where any candidate's 1 s look
reaches success.
  (1) Differences too small. spread = max - min of the 4 candidates' predicted progress at a counted call; step = the
      executed candidate's predicted progress at the next counted call minus at this one. ratio = median spread /
      median step. Registered: ratio < 0.25 -> "(1) holds: the candidates' progress differences are small against
      what one call adds"; v2 looks further ahead (2-3 s) or uses more candidates.
  (2) A timer, not task progress. At the 4th counted call (the same time in every episode that has one), the AUC of the
      executed candidate's predicted progress for later success. Registered: AUC < 0.55 -> "(2) holds: the head does
      not separate episodes that will succeed at the same time"; v2 trains the head on the policy's own rollouts with
      success labels. Descriptive: Spearman rho of predicted progress with the call index.
  (3) Select only where the imagination and the world disagree. Per episode, the direction-3 signal of LOG-059
      (mean imagination-outcome disagreement over the 4 candidates, mean over the first 4 counted calls). Episodes in the
      top third of this signal against the rest: gain = success(sel) - success(n1) on the same episodes. Registered:
      gain(top third) - gain(rest) >= +5 points -> "(3) holds"; v2 combines direction B with direction 3.
Each that holds points to its v2 change; none changes the gate's verdict.
"""
import csv
import glob
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
B = "runs/eval/bgate"


def auc(score, pos):
    s, p = np.asarray(score, float), np.asarray(pos, bool)
    a, b = s[p], s[~p]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())


def rows(path):
    if not os.path.exists(path):
        return None
    return [r for r in csv.DictReader(open(path)) if r["success"] != "error" and r["category"] in PLUS]


sel, n1 = rows(f"{B}/sel/plus/results.csv"), rows(f"{B}/n1/plus/results.csv")
if not sel:
    print("direction-B diagnostics: the sel run is not complete")
    raise SystemExit(0)
logs = {(f.split("/")[-3], int(os.path.basename(f)[1:5])): dict(np.load(f))
        for f in glob.glob(f"{B}/sel/plus/*/plog/c*.npz")}
eps = []
for r in sel:
    L = logs.get((r["suite"], int(r["chunk"])))
    if L is None:
        continue
    j = int(r["slot"])
    cnt = []
    for c in range(L["prog"].shape[0]):
        if L["succ"][c, j].any():
            break
        cnt.append(c)
    if not cnt:
        continue
    P = L["prog"][cnt, j]                     # (calls, N)
    ex = P[np.arange(len(cnt)), L["pick"][cnt, j]]
    eps.append({"key": tuple(r[k] for k in KEY), "succ": int(r["success"]), "spread": P.max(1) - P.min(1),
                "ex": ex, "d3": float(L["fsd"][cnt[:4], j].mean())})
print(f"direction-B diagnostics: {len(eps)} episodes with counted calls (of {len(sel)})")

spread = np.concatenate([e["spread"] for e in eps])
step = np.concatenate([np.diff(e["ex"]) for e in eps if len(e["ex"]) > 1])
ratio = np.median(spread) / max(abs(np.median(step)), 1e-9) if len(step) else np.nan
print(f"(1) median spread {np.median(spread):.4f}, median step {np.median(step):.4f}, ratio {ratio:.2f} < 0.25: "
      f"{'holds' if ratio < 0.25 else 'not shown'}")

e4 = [e for e in eps if len(e["ex"]) >= 4]
a2 = auc([e["ex"][3] for e in e4], [e["succ"] == 1 for e in e4])
ci = np.concatenate([np.arange(len(e["ex"])) for e in eps])
pv = np.concatenate([e["ex"] for e in eps])
rk = lambda x: np.argsort(np.argsort(x))  # noqa: E731
rho = np.corrcoef(rk(ci), rk(pv))[0, 1] if len(ci) > 2 else np.nan
print(f"(2) AUC of progress at the 4th counted call for success {a2:.3f} ({len(e4)} episodes) < 0.55: "
      f"{'holds' if a2 < 0.55 else 'not shown'}; descriptive rho(progress, call index) {rho:.2f}")

if n1:
    n1s = {tuple(r[k] for k in KEY): int(r["success"]) for r in n1}
    m = [e for e in eps if e["key"] in n1s]
    th = np.quantile([e["d3"] for e in m], 2 / 3)
    hi = [e for e in m if e["d3"] >= th]
    lo = [e for e in m if e["d3"] < th]
    g = lambda E: 100 * np.mean([e["succ"] - n1s[e["key"]] for e in E])  # noqa: E731
    d = g(hi) - g(lo)
    print(f"(3) gain on the high-disagreement third {g(hi):+.1f} ({len(hi)} episodes), on the rest {g(lo):+.1f} "
          f"({len(lo)}); difference {d:+.1f} >= +5: {'holds' if d >= 5 else 'not shown'}")
    print(f"    descriptive: direction-3 AUC for failure inside the sel run {auc([e['d3'] for e in m], [e['succ'] == 0 for e in m]):.3f}")
else:
    print("(3) the n1 run is not complete")
