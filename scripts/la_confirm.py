"""Confirmation of the chosen ruler on episodes not used to choose it (LOG-051).

  python scripts/la_confirm.py --decide      # CPU, after la2_report: writes runs/eval/la2/confirm/choice.json
  python scripts/la_confirm.py --exec n1     # GPU: the chosen policy with one candidate, fresh episodes
  python scripts/la_confirm.py --exec sel    # GPU: the chosen ruler, fresh episodes
  python scripts/la_confirm.py --report      # CPU

Choice rule (registered before any lookahead readout exists):
  configurations, each read as its gain over its own n1 on the pilot's LIBERO-Plus episodes
  (every 10th dev row of each suite, offset 0):
    fs4_t3tt  (la/la_fs4_t3tt_s0 - la/la_n1_t3tt_s0)       simplest; the default
    fs4_t2    (la2/la_t2_fs4 - la2/la_t2_n1)
    fs4_inv   (la2/la_inv_fs4 - la2/la_inv_n1)
    sk4_t3tt  (la2/la_sk4_t3tt_s0 - la/la_n1_t3tt_s0)
    fs8_t3tt  (la2/la_fs8 - la/la_n1_t3tt_s0)
  the configuration with the largest gain is chosen; ties go to the earlier one in this list; if no
  gain is above 0, fs4_t3tt is chosen. The same choice is the ruler of the oracle gate (LOG-051).
Run rule: the confirmation runs if the LOG-048 criterion in runs/eval/la2/report.txt "points up", or
  the chosen gain is >= +3 points. Otherwise both GPU jobs write "not-run" and end at once.
Fresh episodes: every 10th dev row of each suite at offset 5 (same size as the pilot's, none of them
  used by any lookahead readout). The result is descriptive; it changes no registered criterion.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--decide", action="store_true")
p.add_argument("--exec", choices=["n1", "sel"])
p.add_argument("--report", action="store_true")
args = p.parse_args()
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
LA, R = "runs/eval/la", "runs/eval/la2"
OUT = Path(f"{R}/confirm")
CK_T3 = "runs/train/pilot/t3_tt_s0/checkpoints/030000/pretrained_model"
CK_T2 = "runs/train/stage1/t2_tt_s0/checkpoints/030000/pretrained_model"
CK_INV = "runs/train/pilot2/m_invarrc_t3tt_s0/checkpoints/030000/pretrained_model"
BASIS = "runs/pathb/t3_tt_s0/basis.npy"
CONFIGS = [  # name, selection run, its n1 run, checkpoint, lookahead spec, extra env
    ("fs4_t3tt", f"{LA}/la_fs4_t3tt_s0", f"{LA}/la_n1_t3tt_s0", CK_T3, "fs:4", {}),
    ("fs4_t2", f"{R}/la_t2_fs4", f"{R}/la_t2_n1", CK_T2, "fs:4", {}),
    ("fs4_inv", f"{R}/la_inv_fs4", f"{R}/la_inv_n1", CK_INV, "fs:4", {}),
    ("sk4_t3tt", f"{R}/la_sk4_t3tt_s0", f"{LA}/la_n1_t3tt_s0", CK_T3, "sk:4", {"AUGUR_LA_BASIS": BASIS}),
    ("fs8_t3tt", f"{R}/la_fs8", f"{LA}/la_n1_t3tt_s0", CK_T3, "fs:8", {}),
]
EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}


def load(run):
    f = f"{run}/plus/results.csv"
    if not os.path.exists(f):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(f)) if r["success"] != "error"}


def gain(a, b, seed=7):
    k = sorted(set(a) & set(b))
    g = 100 * (np.mean([a[x] for x in k]) - np.mean([b[x] for x in k]))
    rng, bs = np.random.default_rng(seed), []
    for _ in range(4000):
        s = [k[i] for i in rng.integers(0, len(k), len(k))]
        bs.append(100 * (np.mean([a[x] for x in s]) - np.mean([b[x] for x in s])))
    lo, hi = np.percentile(bs, [5, 95])
    return float(g), float(lo), float(hi), len(k)


def decide():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, sel, n1, ck, spec, env in CONFIGS:
        a, b = load(sel), load(n1)
        g = gain(a, b)[0] if a and b else None
        rows.append((name, g))
        print(f"  {name:9s} gain over its n1: {'missing' if g is None else f'{g:+.1f}'}")
    avail = [(n, g) for n, g in rows if g is not None]
    best = max(avail, key=lambda x: x[1], default=("fs4_t3tt", None))  # max keeps the first on ties
    chosen = best[0] if best[1] is not None and best[1] > 0 else "fs4_t3tt"
    cg = dict(rows).get(chosen)
    rep = Path(f"{R}/report.txt").read_text() if Path(f"{R}/report.txt").exists() else ""
    crit = [l for l in rep.splitlines() if l.startswith("(LOG-048 criterion)")]
    up = bool(crit) and crit[0].rstrip().endswith("-> points up")
    run = up or (cg is not None and cg >= 3)
    reason = (f"LOG-048 criterion {'points up' if up else 'does not point up' if crit else 'missing'}; "
              f"chosen {chosen} gain {'missing' if cg is None else f'{cg:+.1f}'}")
    c = {n: (s, n1, ck, spec, env) for n, s, n1, ck, spec, env in CONFIGS}[chosen]
    json.dump({"chosen": chosen, "gain": None if cg is None else round(cg, 2), "run": run, "reason": reason, "gains": {n: None if g is None else round(g, 2) for n, g in rows},
               "ckpt": c[2], "spec": c[3], "env": c[4]}, open(OUT / "choice.json", "w"), indent=1)
    print(f"RUN {'yes' if run else 'no'}: chosen {chosen} ({reason})")


def execute(which):
    ch = json.load(open(OUT / "choice.json"))
    if not ch["run"]:
        print(f"not-run: {ch['reason']}")
        return 0
    spec = "fs:1" if which == "n1" else ch["spec"]
    env = {**os.environ, **EVAL_ENV, "AUGUR_LOOKAHEAD": spec, **({} if which == "n1" else ch["env"])}
    out = OUT / which / "plus"
    if (out / "results.csv").exists():
        return 0
    if out.exists():
        import time
        out.rename(str(out) + time.strftime(".partial_%m%d_%H%M%S"))
    cmd = ["python", "scripts/eval_plan.py", "--policy", ch["ckpt"], "--phase", "pilot", "--every", "10",
           "--offset", "5", "--batch", "11", "--out", str(out)]
    print("$ " + " ".join(cmd) + f"   (AUGUR_LOOKAHEAD={spec})", flush=True)
    return subprocess.run(cmd, env=env).returncode


def report():
    if not (OUT / "choice.json").exists():
        print("no choice yet")
        return
    ch = json.load(open(OUT / "choice.json"))
    print(f"choice: {ch['chosen']} (gain on the pilot episodes {ch['gain']}); run {ch['run']}; {ch['reason']}")
    print(f"  gains on the pilot episodes: {ch['gains']}")
    if not ch["run"]:
        print("confirmation: not run (run rule not met)")
        return
    a, b = load(str(OUT / "sel")), load(str(OUT / "n1"))
    if not (a and b):
        print("confirmation: results missing")
        return
    g, lo, hi, n = gain(a, b)
    print(f"confirmation on {n} fresh episodes (every 10th dev row, offset 5): n1 {100 * np.mean(list(b.values())):.1f}  "
          f"{ch['chosen']} {100 * np.mean(list(a.values())):.1f}  gain {g:+.1f} [90% {lo:+.1f}, {hi:+.1f}]")
    print(f"(descriptive) same direction as on the pilot episodes (gain > 0): {'reproduced' if g > 0 else 'not reproduced'}")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent.parent)
    if args.decide:
        decide()
    elif args.exec:
        sys.exit(execute(args.exec))
    elif args.report:
        report()
    else:
        sys.exit("--decide, --exec n1|sel or --report")
