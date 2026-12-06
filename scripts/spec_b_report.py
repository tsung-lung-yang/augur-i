"""Specs S2, S3 and S5 for direction B, version 1 (LOG-064). CPU; reads the logs of the direction-B gate (LOG-062):
runs/eval/bgate/sel/plus/<suite>/plog/c*.npz (prog = raw predicted progress per candidate, succ, pick) and both gate
runs' results.csv. Counted calls as in LOG-054 (calls before the first one where any candidate's 1 s look succeeds).
  S2  AUC, at the 4th counted call, of the executed candidate's predicted progress for later success   >= 0.60
  S3a median (max - min of the 4 candidates' progress) / median (one-call increase of the executed one)  >= 0.25
  S3b at calls where the 4 candidates' 1 s looks differ in success, the share where the candidate with the highest
      raw predicted progress is a successful one                                                       >= 0.65
      (fewer than 30 such calls: reported, not judged)
  S5  success of the plain policy (n1) of the progress model >= T3-TT s0 dev success - 2 (same episodes)
S2 and S3a are the quantities of LOG-062 diagnostics (2) and (1); here they are judged against the spec bars.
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


sel = rows(f"{B}/sel/plus/results.csv")
if not sel:
    print("specs of direction B v1: the sel run is not complete")
    raise SystemExit(0)
logs = {(f.split("/")[-3], int(os.path.basename(f)[1:5])): dict(np.load(f)) for f in glob.glob(f"{B}/sel/plus/*/plog/c*.npz")}
ex4, succ4, spread, step, hit = [], [], [], [], []
for r in sel:
    L = logs.get((r["suite"], int(r["chunk"])))
    if L is None:
        continue
    j = int(r["slot"])
    ex = []
    for c in range(L["prog"].shape[0]):
        P, S = L["prog"][c, j], L["succ"][c, j]
        if S.any():
            if not S.all():
                hit.append(bool(S[int(np.argmax(P))]))
            break
        spread.append(P.max() - P.min())
        ex.append(P[int(L["pick"][c, j])])
    step += list(np.diff(ex))
    if len(ex) >= 4:
        ex4.append(ex[3])
        succ4.append(int(r["success"]) == 1)
s2 = auc(ex4, succ4)
s3a = np.median(spread) / max(abs(np.median(step)), 1e-9) if step else np.nan
print(f"(S2) AUC at the 4th counted call {s2:.3f} ({len(ex4)} episodes) >= 0.60: {'holds' if s2 >= 0.60 else 'not shown'}")
print(f"(S3a) ratio {s3a:.2f} >= 0.25: {'holds' if s3a >= 0.25 else 'not shown'}")
if len(hit) >= 30:
    print(f"(S3b) share {np.mean(hit):.3f} ({len(hit)} calls) >= 0.65: {'holds' if np.mean(hit) >= 0.65 else 'not shown'}")
else:
    print(f"(S3b) {len(hit)} calls with differing looks (< 30): reported only, share {np.mean(hit) if hit else float('nan'):.3f}")
n1 = rows(f"{B}/n1/plus/results.csv")
t3 = rows("runs/eval/pilot/t3_tt_s0/plus/results.csv")
if n1 and t3:
    a = {tuple(r[k] for k in KEY): int(r["success"]) for r in n1}
    b = {tuple(r[k] for k in KEY): int(r["success"]) for r in t3}
    k = sorted(set(a) & set(b))
    sa, sb = 100 * np.mean([a[x] for x in k]), 100 * np.mean([b[x] for x in k])
    print(f"(S5) n1 of the progress model {sa:.1f} >= T3-TT s0 {sb:.1f} - 2 ({len(k)} episodes): {'holds' if sa >= sb - 2 else 'not shown'}")
else:
    print("(S5) not complete")
