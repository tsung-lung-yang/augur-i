"""Round-1 job runner (LOG-066): python scripts/r1_run.py b1_train | b1_n1 | b1_sel | bd3_sel | d3_sel
Runs only if runs/r1/choice.txt (r1_decide.py) and, for the new lookahead uses, runs/r1/smoke.txt allow it; writes
runs/r1/<what>.done ("ok", "failed ..." or "not-run (...)") and always exits 0, so the queue moves on. A failed
evaluation is retried once at batch 5 (partial output moved aside)."""
import os
import subprocess
import sys
import time
from pathlib import Path

from r1_common import CHOICE, CK_B, CK_B1, EVAL_ENV, R1, SMOKE, line_has, line_value

what = sys.argv[1]
R1.mkdir(parents=True, exist_ok=True)
marker = R1 / f"{what}.done"


def finish(text):
    marker.write_text(text + "\n")
    print(f"{marker}: {text}", flush=True)
    sys.exit(0)


def evaluate(policy, out, env_extra):
    for bsz in ("10", "5"):
        o = Path(out)
        if (o / "results.csv").exists():
            return 0
        if o.exists():
            o.rename(str(o) + time.strftime(".partial_%m%d_%H%M%S"))
        env = dict(os.environ, **EVAL_ENV, **env_extra)
        print(f"[{time.strftime('%m-%d %H:%M')}] {what}: {env_extra} batch {bsz} -> {out}", flush=True)
        rc = subprocess.run([sys.executable, "scripts/eval_plan.py", "--policy", policy, "--phase", "pilot", "--batch", bsz,
                             "--out", out], env=env).returncode
        if rc == 0 and (o / "results.csv").exists():
            return 0
    return rc or 1


if what.startswith("b1_"):
    if not line_has(CHOICE, "(R1-BCONF)", "run: yes"):
        finish("not-run (R1-BCONF: no)")
    if what == "b1_train":
        rc = subprocess.run([sys.executable, "scripts/batch3.py", "--item", "b_prog_t3tt_s1", "--train_only"]).returncode
        ok = rc == 0 and os.path.exists(f"{CK_B1}/model.safetensors")
        finish("ok" if ok else f"failed rc={rc}")
    if not os.path.exists(f"{CK_B1}/model.safetensors"):
        finish("not-run (no seed-1 checkpoint)")
    spec = "fs:1" if what == "b1_n1" else "prog:4"
    rc = evaluate(CK_B1, f"runs/r1/b1/{what[3:]}/plus", {"AUGUR_LOOKAHEAD": spec})
    finish("ok" if rc == 0 else f"failed rc={rc}")
if what == "bd3_sel":
    v = line_value(CHOICE, "(R1-BD3)") or ""
    if not v.startswith("run: yes"):
        finish(f"not-run (R1-BD3: {v or 'no choice file'})")
    if not line_has(SMOKE, "(smoke-bd3)", "ok"):
        finish("not-run (the bd3 smoke test did not pass)")
    theta = v.split("theta=")[1].split()[0]
    rc = evaluate(CK_B, "runs/r1/bd3/sel/plus", {"AUGUR_LOOKAHEAD": "bdir3:4", "AUGUR_BDIR3_THETA": theta})
    finish("ok" if rc == 0 else f"failed rc={rc}")
if what == "d3_sel":
    v = line_value(CHOICE, "(R1-D3)") or ""
    if not v.startswith("run: yes"):
        finish(f"not-run (R1-D3: {v or 'no choice file'})")
    if not line_has(SMOKE, "(smoke-d3)", "ok"):
        finish("not-run (the d3 smoke test did not pass)")
    h = v.split("H=")[1].split()[0]
    rc = evaluate(CK_B, "runs/r1/d3/sel/plus", {"AUGUR_LOOKAHEAD": "prog:4", "AUGUR_LA_H": h})
    finish("ok" if rc == 0 else f"failed rc={rc}")
sys.exit(f"unknown job {what}")
