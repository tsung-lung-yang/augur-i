"""Held-out evaluation of a dev-selected method (LOG-073): the newest checkpoint of runs/train/*/NAME on the LIBERO-Plus
held-out split (env/eval_plan_plus.csv phase main, 588 episodes), with the same script and settings as the dev
evaluations of batch 3 (eval_plan.py, batch 8) -> runs/eval/main/NAME/plus. LIBERO-PRO is not run (at the floor, 0-0.4%).
  python scripts/ho_eval.py NAME [OUT]   (LOG-075: OUT for a re-run that must not overwrite the main matrix)"""
import glob
import os
import subprocess
import sys
import time

name = sys.argv[1]
allc = [c for c in glob.glob(f"runs/train/*/{name}/checkpoints/*/pretrained_model") if os.path.exists(f"{c}/model.safetensors")]
num = [c for c in allc if c.split("/")[-2].isdigit()]  # LOG-074: skip "last" (a copy or link of the newest step)
cks = sorted(num, key=lambda c: int(c.split("/")[-2])) or [c for c in allc if c.split("/")[-2] == "last"]
if not cks:
    sys.exit(f"no checkpoint for {name}")
out = sys.argv[2] if len(sys.argv) > 2 else f"runs/eval/main/{name}/plus"
if os.path.exists(f"{out}/results.csv"):
    print(f"{out}: exists")
    sys.exit(0)
if os.path.exists(out):
    os.rename(out, out + time.strftime(".partial_%m%d_%H%M%S"))
env = dict(os.environ, HF_HUB_OFFLINE="1", MUJOCO_GL="egl", GALLIUM_DRIVER="d3d12")
env.pop("AUGUR_LOOKAHEAD", None)
print(f"[{time.strftime('%m-%d %H:%M')}] held-out: {cks[-1]} -> {out}", flush=True)
rc = 1
for b in (8, 4):
    rc = subprocess.run([sys.executable, "scripts/eval_plan.py", "--policy", cks[-1], "--phase", "main", "--batch", str(b),
                         "--out", out], env=env).returncode
    if rc == 0 and os.path.exists(f"{out}/results.csv"):
        break
    if os.path.exists(out):
        os.rename(out, out + time.strftime(".partial_%m%d_%H%M%S"))
sys.exit(rc)
