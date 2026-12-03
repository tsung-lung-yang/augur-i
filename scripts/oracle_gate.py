"""Registered oracle gate of the reasoning line (LOG-022 Section 2-4; ruler by LOG-051; implementation LOG-053).

  python scripts/oracle_gate.py --exec n1     # GPU: the chosen policy, one candidate, full dev list
  python scripts/oracle_gate.py --exec sel    # GPU: the chosen ruler (choice.json), full dev list
  python scripts/oracle_gate.py --report      # CPU

The ruler, its policy and its lookahead spec come from runs/eval/la2/confirm/choice.json, written by
la_confirm.py --decide under the rule of LOG-051 (registered before any readout).
Control: the same policy with N = 1 (AUGUR_LOOKAHEAD=fs:1): one candidate drawn from the same
dedicated generator. The N candidates of the selection run are independent draws, so this equals
choosing one of them at random (the registered random-choice control).
Episodes: the whole dev list (eval plan phase "pilot", every row; LIBERO-Plus, 4 suites).
Gate (LOG-022): success(sel) - success(n1) >= +3 points on the full dev list (episode mean).
Also reported (registered, LOG-053): the same difference without the pilot episodes used to choose
the ruler (every 10th dev row, offset 0), and, descriptive, without the confirmation episodes too
(offset 5); the 7-axis mean; a paired bootstrap 90% interval.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--exec", choices=["n1", "sel"])
p.add_argument("--report", action="store_true")
args = p.parse_args()
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
CHOICE = Path("runs/eval/la2/confirm/choice.json")
OUT = Path("runs/eval/gate")
PILOT = "runs/eval/la/la_n1_t3tt_s0/plus/results.csv"            # the pilot's episodes (offset 0)
FRESH = "runs/eval/la2/confirm/n1/plus/results.csv"              # the confirmation's episodes (offset 5)
EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}


def load(f):
    if not os.path.exists(f):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(f))
            if r["success"] != "error" and r["category"] in PLUS}


def keys_of(f):
    return set(load(f) or {})


def diff(a, b, keys, seed=7):
    k = sorted(set(a) & set(b) & keys)
    if not k:
        return None
    g = 100 * (np.mean([a[x] for x in k]) - np.mean([b[x] for x in k]))
    rng, bs = np.random.default_rng(seed), []
    for _ in range(4000):
        s = [k[i] for i in rng.integers(0, len(k), len(k))]
        bs.append(100 * (np.mean([a[x] for x in s]) - np.mean([b[x] for x in s])))
    lo, hi = np.percentile(bs, [5, 95])
    ax = lambda d: np.mean([100 * np.mean([d[x] for x in k if x[2] == c]) for c in PLUS if any(x[2] == c for x in k)])
    return {"gain": float(g), "lo": float(lo), "hi": float(hi), "n": len(k),
            "sel": float(100 * np.mean([a[x] for x in k])), "n1": float(100 * np.mean([b[x] for x in k])),
            "axis_gain": float(ax(a) - ax(b))}


def execute(which):
    ch = json.load(open(CHOICE))
    spec = "fs:1" if which == "n1" else ch["spec"]
    env = {**os.environ, **EVAL_ENV, "AUGUR_LOOKAHEAD": spec, **({} if which == "n1" else ch["env"])}
    out = OUT / which / "plus"
    if (out / "results.csv").exists():
        return 0
    if out.exists():
        out.rename(str(out) + time.strftime(".partial_%m%d_%H%M%S"))
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"which": which, "chosen": ch["chosen"], "ckpt": ch["ckpt"], "spec": spec, "env": ch["env"] if which == "sel" else {}},
              open(OUT / f"{which}.json", "w"), indent=1)
    cmd = ["python", "scripts/eval_plan.py", "--policy", ch["ckpt"], "--phase", "pilot", "--batch", "10", "--out", str(out)]
    print("$ " + " ".join(cmd) + f"   (AUGUR_LOOKAHEAD={spec})", flush=True)
    return subprocess.run(cmd, env=env).returncode


def report():
    if not CHOICE.exists():
        print("no choice yet")
        return
    ch = json.load(open(CHOICE))
    a, b = load(str(OUT / "sel/plus/results.csv")), load(str(OUT / "n1/plus/results.csv"))
    print(f"oracle gate (LOG-022, LOG-053): ruler {ch['chosen']} ({ch['spec']}), policy {ch['ckpt']}")
    if not (a and b):
        print("results missing")
        return
    allk = set(a) & set(b)
    pilot, fresh = keys_of(PILOT), keys_of(FRESH)
    res = {"full": diff(a, b, allk), "no_pilot": diff(a, b, allk - pilot), "no_pilot_no_fresh": diff(a, b, allk - pilot - fresh)}
    for name, label in (("full", "full dev list"), ("no_pilot", "without the pilot episodes"),
                        ("no_pilot_no_fresh", "without pilot and confirmation episodes (descriptive)")):
        r = res[name]
        if r is None:
            print(f"  {label}: no episodes")
            continue
        print(f"  {label}: n {r['n']}, n1 {r['n1']:.1f}, sel {r['sel']:.1f}, gain {r['gain']:+.1f} "
              f"[90% {r['lo']:+.1f}, {r['hi']:+.1f}]; 7-axis mean gain {r['axis_gain']:+.1f}")
    ok = res["full"] is not None and res["full"]["gain"] >= 3
    print(f"(gate) full dev gain {res['full']['gain']:+.1f} >= +3: {'holds' if ok else 'not shown'}")
    if res["no_pilot"] is not None:
        ok2 = res["no_pilot"]["gain"] >= 3
        print(f"(gate, without pilot episodes) {res['no_pilot']['gain']:+.1f} >= +3: {'holds' if ok2 else 'not shown'}"
              + ("" if ok2 == ok else "  -> the two readings differ: reported as selection-sensitive"))
    json.dump({"choice": ch["chosen"], "gate": ok, **res}, open(OUT / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent.parent)
    if args.exec:
        sys.exit(execute(args.exec))
    elif args.report:
        report()
    else:
        sys.exit("--exec n1|sel or --report")
