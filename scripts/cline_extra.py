"""Conditional C-line jobs before the freeze (LOG-030).

  python scripts/cline_extra.py --slot2early   # run slot 2 now if it holds the seed-1 replication of a
                                               # second C-line remedy with a real seed-0 gain
  python scripts/cline_extra.py --t0c1         # train and evaluate T0-C seed 1 if a C-line remedy is
                                               # ADVANCED (LOG-008 Section 5)
Each writes runs/pilot2/cslots/<slot2early|t0c1>.done ("ran ..." or "not-run: <reason>") and is safe to
rerun: finished steps are skipped. Neither starts unless it can end before the freeze.
"""
import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--slot2early", action="store_true")
p.add_argument("--t0c1", action="store_true")
p.add_argument("--S", type=int, default=30000)
p.add_argument("--freeze", default=os.environ.get("AUGUR_FREEZE", "2026-12-04 18:00"))
p.add_argument("--min_gain_vs_start", type=float, default=1.5)
p.add_argument("--dry", action="store_true", help="decide and print only (tests)")
args = p.parse_args()
REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
CLINE = ("m_invar_t3tr", "m_invarrc_t3tr", "m_drift_t3tr")
HOURS = {"slot2early": 16.0, "t0c1": 15.0}
CDIR = Path("runs/pilot2/cslots")
TRAIN = ("python scripts/train_augur.py --policy.type=smolvla --policy.load_vlm_weights=true "
         "--policy.push_to_hub=false --policy.use_amp=true --dataset.repo_id=lerobot/libero "
         "--dataset.video_backend=torchcodec --batch_size=32 --log_freq=100 --num_workers=8 "
         "--wandb.enable=false")


def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in PLUS}


def plus(d, keys):
    return 100 * np.mean([np.mean([d[k] for k in keys if k[2] == a]) for a in PLUS])


def gain(name):  # as decide_round1.gain: dev Plus mean minus the mean of the T0 dev seeds
    t0 = [d for d in (load(f"runs/eval/pilot/t0_s{s}/plus/results.csv") for s in (0, 1, 2)) if d]
    d = load(f"runs/eval/pilot2/{name}/plus/results.csv")
    if d is None or not t0:
        return None
    keys = sorted(set(d).intersection(*[set(x) for x in t0]))
    return plus(d, keys) - np.mean([plus(x, keys) for x in t0])


def vs_start(name, start="t3_tr_s0"):  # as decide_round1.vs_start
    d, st = load(f"runs/eval/pilot2/{name}/plus/results.csv"), load(f"runs/eval/pilot/{start}/plus/results.csv")
    if d is None or st is None:
        return None
    keys = sorted(set(d) & set(st))
    return plus(d, keys) - plus(st, keys)


def advanced(base):
    g0, g1 = gain(base + "_s0"), gain(base + "_s1")
    return g0 is not None and g1 is not None and (g0 + g1) / 2 >= 3 and g0 >= 1 and g1 >= 1


def conda(env, cmd):
    exe = os.environ.get("CONDA_EXE")
    base = str(Path(exe).resolve().parent.parent) if exe else \
        subprocess.run(["conda", "info", "--base"], capture_output=True, text=True).stdout.strip()
    return f"source {base}/etc/profile.d/conda.sh && conda activate {env} && cd {shlex.quote(str(REPO))} && {cmd}"


def run(line):
    print(f"[{time.strftime('%m-%d %H:%M')}] $ {line[-300:]}", flush=True)
    if subprocess.run(["bash", "-c", line]).returncode:
        sys.exit("step failed")


def finish(tag, text):
    CDIR.mkdir(parents=True, exist_ok=True)
    (CDIR / f"{tag}.done").write_text(f"{time.strftime('%Y-%m-%d %H:%M')} {text}\n")
    print(f"{tag}: {text}", flush=True)
    sys.exit(0)


def time_ok(tag):
    left = (datetime.strptime(args.freeze, "%Y-%m-%d %H:%M") - datetime.now()).total_seconds() / 3600
    return left >= HOURS[tag], left


if args.slot2early:
    tag = "slot2early"
    alloc = json.load(open("runs/pilot2/allocation.json")) if os.path.exists("runs/pilot2/allocation.json") else None
    if alloc is None or not Path("runs/pilot2/slots/slot1.done").exists():
        finish(tag, "not-run: slot 1 has not decided")
    items = alloc.get("items", [])
    it = items[1] if len(items) > 1 else None
    if not it or not it.endswith("_s1") or it[:-3] not in CLINE:
        finish(tag, f"not-run: slot 2 holds {it}, not the seed-1 replication of a C-line remedy")
    vs = vs_start(it[:-1] + "0")
    if vs is None or vs < args.min_gain_vs_start:
        finish(tag, f"not-run: {it[:-1]}0 is {vs} over T3-TR s0, below +{args.min_gain_vs_start}")
    ok, left = time_ok(tag)
    if not ok:
        finish(tag, f"not-run: {left:.1f} h to the freeze, {HOURS[tag]} h needed")
    if Path("runs/pilot2/slots/slot2.done").exists():
        finish(tag, "not-run: slot 2 already finished")
    print(f"{tag}: running slot 2 now ({it}; seed 0 {vs:+.1f} over T3-TR s0)", flush=True)
    if args.dry:
        finish(tag, f"dry: would run slot 2 ({it})")
    run(f"python scripts/decide_round1.py --slot 2 --S {args.S}")
    finish(tag, f"ran slot 2 ({it})")

if args.t0c1:
    tag = "t0c1"
    adv = [b for b in CLINE if advanced(b)]
    if not adv:
        finish(tag, "not-run: no C-line remedy is ADVANCED")
    ok, left = time_ok(tag)
    if not ok:
        finish(tag, f"not-run: {left:.1f} h to the freeze, {HOURS[tag]} h needed")
    print(f"{tag}: T0-C seed 1 (ADVANCED: {adv})", flush=True)
    if args.dry:
        finish(tag, f"dry: would run T0-C seed 1 ({adv})")
    out = "runs/train/pilot2/t0c_s1"
    ck = f"{out}/checkpoints/{args.S:06d}/pretrained_model"
    if not os.path.exists(f"{ck}/model.safetensors"):
        if os.path.exists(out):
            os.rename(out, out + time.strftime(".partial_%m%d_%H%M"))
        C = os.path.expanduser("~/augur/data/foresight_cache")
        run(conda("augur", f"AUGUR_TARGET=none AUGUR_T0C=1.0 AUGUR_CACHE={C} env -u HF_HUB_OFFLINE {TRAIN} "
                           f"--steps={args.S} --save_freq={args.S} --seed=1 --output_dir={out}"))
    ev = "runs/eval/pilot2/t0c_s1/plus"
    if not os.path.exists(f"{ev}/results.csv"):
        if os.path.exists(ev):
            os.rename(ev, ev + time.strftime(".partial_%m%d_%H%M"))
        run(conda("augur-plus", f"HF_HUB_OFFLINE=1 MUJOCO_GL=egl GALLIUM_DRIVER=d3d12 python scripts/eval_plan.py "
                                f"--policy {ck} --phase pilot --batch 8 --out {ev}"))
    finish(tag, f"ran T0-C seed 1 ({adv})")
sys.exit("--slot2early or --t0c1")
