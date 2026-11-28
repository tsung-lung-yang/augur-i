"""Jobs registered in LOG-009, to be inserted into the round-1 queue after eval_m_invarrc_t3tr_s0:

  python scripts/make_p041a_jobs.py                     # writes runs/queue/pilot2/p041a.jsonl
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl runs/queue/pilot2/p041a.jsonl \
      --after eval_m_invarrc_t3tr_s0

Order (LOG-009 Section 3):
  slot1                 freed slot 1 (decide_round1.py: allocation decided here, once)
  lang_<model>          instruction-removal test, vanilla LIBERO goal + spatial, T0 / T2-TR / T3-TR / T5-TR s0
  lang_report           summary of the four
  video_t3_tr_s0 / video_t3_tt_s0   demonstration videos, initial-state and camera axes, 10 per suite
  train_t0c_s0 + eval_t0c_s0        T0-C (consistency control, no foresight target), seed 0, dev
  slot2, slot3          freed slots 2 and 3
p041b (conditional analysis, perfect-foresight test O1, drift analysis) is inserted after the
videos by a later file.
"""
import argparse
import json
import os
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--S", type=int, default=30000)
p.add_argument("--cache", default="~/augur/data/foresight_cache")
p.add_argument("--out", default="runs/queue/pilot2/p041a.jsonl")
args = p.parse_args()
S = args.S
C = os.path.expanduser(args.cache)
TRAIN = ("python scripts/train_augur.py --policy.type=smolvla --policy.load_vlm_weights=true "
         "--policy.push_to_hub=false --policy.use_amp=true --dataset.repo_id=lerobot/libero "
         "--dataset.video_backend=torchcodec --batch_size=32 --log_freq=100 --num_workers=8 "
         "--wandb.enable=false")
EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}
jobs = []


def add(name, conda, cmd, done, after=(), **kw):
    j = {"name": name, "conda": conda, "cmd": cmd, "done": done}
    if after:
        j["after"] = list(after)
    j.update(kw)
    jobs.append(j)
    return name


def ckpt(run):
    return f"{run}/checkpoints/{S:06d}/pretrained_model"


def slot(k):
    # the slot job activates augur / augur-plus itself for each step; stall_h 4 covers the dev eval
    return add(f"slot{k}", "augur", f"python scripts/decide_round1.py --slot {k} --S {S}",
               f"runs/pilot2/slots/slot{k}.done", stall_h=4)


slot(1)
LANG = {"t0_s0": "runs/train/t0_curve_s0", "t2_tr_s0": "runs/train/stage1/t2_tr_s0",
        "t3_tr_s0": "runs/train/pilot/t3_tr_s0", "t5_tr_s0": "runs/train/pilot/t5_tr_s0"}
for name, run in LANG.items():
    out = f"runs/eval/lang/{name}"
    add(f"lang_{name}", "augur", f"python scripts/eval_lang_removal.py --ckpt {ckpt(run)} --out {out}",
        f"{out}/done", env=EVAL_ENV, stall_h=4)
add("lang_report", "augur", "python scripts/lang_report.py > runs/eval/lang/report.txt",
    "runs/eval/lang/report.txt", [f"lang_{n}" for n in LANG])
for name, run in (("t3_tr_s0", "runs/train/pilot/t3_tr_s0"), ("t3_tt_s0", "runs/train/pilot/t3_tt_s0")):
    out = f"runs/eval/videos/{name}"
    add(f"video_{name}", "augur-plus",
        f"python scripts/eval_plan.py --policy {ckpt(run)} --phase pilot "
        f"--categories 'Robot Initial States,Camera Viewpoints' --limit 10 --videos --batch 10 --out {out}",
        f"{out}/results.csv", env=EVAL_ENV, clean=out)
t0c = "runs/train/pilot2/t0c_s0"
add("train_t0c_s0", "augur",
    f"env -u HF_HUB_OFFLINE {TRAIN} --steps={S} --save_freq={S} --seed=0 --output_dir={t0c}",
    f"{ckpt(t0c)}/model.safetensors", env={"AUGUR_TARGET": "none", "AUGUR_T0C": "1.0", "AUGUR_CACHE": C}, clean=t0c)
_o = "runs/eval/pilot2/t0c_s0/plus"
_c = f"python scripts/eval_plan.py --policy {ckpt(t0c)} --phase pilot --batch 8 --out {_o}"
add("eval_t0c_s0", "augur-plus", _c, f"{_o}/results.csv", ["train_t0c_s0"], env=EVAL_ENV, clean=_o,
    retry_cmd=_c.replace("--batch 8", "--batch 4"))
slot(2)
slot(3)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(f"wrote {args.out}: {len(jobs)} jobs")
for j in jobs:
    print(f"  {j['name']:18s} {str(j['conda']):10s} after {','.join(j.get('after', [])) or '-'}")
