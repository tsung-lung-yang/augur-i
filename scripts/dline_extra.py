"""Conditional D-line job before the freeze (LOG-034).

  python scripts/dline_extra.py --ttinv1    # seed 1 of m_invarrc_t3tt, only if its seed 0 met both
                                            # registered predictions (LOG-032 Section 3-3)
Condition: m_invarrc_t3tt_s0 vs T3-TT s0 on the same dev episodes has appearance family >= +3 and
geometric family >= -2, and at least 17 h remain before the freeze. Otherwise it writes
runs/pilot2/cslots/ttinv1.done with "not-run: <reason>". Safe to rerun: finished steps are skipped.
"""
import argparse
import csv
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--ttinv1", action="store_true")
p.add_argument("--S", type=int, default=30000)
p.add_argument("--freeze", default=os.environ.get("AUGUR_FREEZE", "2026-12-04 18:00"))
p.add_argument("--hours", type=float, default=17.0)
p.add_argument("--dry", action="store_true")
args = p.parse_args()
REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
APPEAR = ["Background Textures", "Camera Viewpoints", "Light Conditions", "Sensor Noise"]  # LOG-001
GEOM = ["Objects Layout", "Robot Initial States"]
TRAIN = ("python scripts/train_augur.py --policy.type=smolvla --policy.load_vlm_weights=true "
         "--policy.push_to_hub=false --policy.use_amp=true --dataset.repo_id=lerobot/libero "
         "--dataset.video_backend=torchcodec --batch_size=32 --log_freq=100 --num_workers=8 "
         "--wandb.enable=false")
MARK = Path("runs/pilot2/cslots")


def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in APPEAR + GEOM + ["Language Instructions"]}


def family_diff(a, b):
    ks = set(a) & set(b)
    ax = {c: 100 * (np.mean([a[k] for k in ks if k[2] == c]) - np.mean([b[k] for k in ks if k[2] == c]))
          for c in APPEAR + GEOM}
    return float(np.mean([ax[c] for c in APPEAR])), float(np.mean([ax[c] for c in GEOM])), len(ks)


def finish(text):
    MARK.mkdir(parents=True, exist_ok=True)
    (MARK / "ttinv1.done").write_text(f"{time.strftime('%Y-%m-%d %H:%M')} {text}\n")
    print(f"ttinv1: {text}", flush=True)
    sys.exit(0)


def conda(env, cmd):
    exe = os.environ.get("CONDA_EXE")
    base = str(Path(exe).resolve().parent.parent) if exe else \
        subprocess.run(["conda", "info", "--base"], capture_output=True, text=True).stdout.strip()
    return f"source {base}/etc/profile.d/conda.sh && conda activate {env} && cd {shlex.quote(str(REPO))} && {cmd}"


def run(line):
    print(f"[{time.strftime('%m-%d %H:%M')}] $ {line[-300:]}", flush=True)
    if subprocess.run(["bash", "-c", line]).returncode:
        sys.exit("step failed")


if not args.ttinv1:
    sys.exit("--ttinv1")
a = load("runs/eval/pilot2/m_invarrc_t3tt_s0/plus/results.csv")
b = load("runs/eval/pilot/t3_tt_s0/plus/results.csv")
if a is None or b is None:
    finish("not-run: m_invarrc_t3tt_s0 or T3-TT s0 dev results missing")
ap, ge, n = family_diff(a, b)
if not (ap >= 3 and ge >= -2):
    finish(f"not-run: seed 0 appearance {ap:+.1f}, geometric {ge:+.1f} vs T3-TT s0 (needs >= +3 and >= -2; n {n})")
left = (datetime.strptime(args.freeze, "%Y-%m-%d %H:%M") - datetime.now()).total_seconds() / 3600
if left < args.hours:
    finish(f"not-run: {left:.1f} h to the freeze, {args.hours} h needed (seed 0 appearance {ap:+.1f}, geometric {ge:+.1f})")
if args.dry:
    finish(f"dry: would run seed 1 (seed 0 appearance {ap:+.1f}, geometric {ge:+.1f})")
out = "runs/train/pilot2/m_invarrc_t3tt_s1"
ck = f"{out}/checkpoints/{args.S:06d}/pretrained_model"
if not os.path.exists(f"{ck}/model.safetensors"):
    if os.path.exists(out):
        os.rename(out, out + time.strftime(".partial_%m%d_%H%M"))
    C = os.path.expanduser("~/augur/data/foresight_cache")
    run(conda("augur", f"AUGUR_TARGET=t3 AUGUR_MODE=tt AUGUR_CACHE={C} AUGUR_INIT=runs/pretrain/t3_hr_s0/final.pt "
                       f"AUGUR_INVAR=1.0 AUGUR_INVAR_VIEW=randconv env -u HF_HUB_OFFLINE {TRAIN} "
                       f"--steps={args.S} --save_freq={args.S} --seed=1 --output_dir={out}"))
ev = "runs/eval/pilot2/m_invarrc_t3tt_s1/plus"
if not os.path.exists(f"{ev}/results.csv"):
    if os.path.exists(ev):
        os.rename(ev, ev + time.strftime(".partial_%m%d_%H%M"))
    run(conda("augur-plus", f"HF_HUB_OFFLINE=1 MUJOCO_GL=egl GALLIUM_DRIVER=d3d12 python scripts/eval_plan.py "
                            f"--policy {ck} --phase pilot --batch 8 --out {ev}"))
finish(f"ran m_invarrc_t3tt_s1 (seed 0 appearance {ap:+.1f}, geometric {ge:+.1f})")
