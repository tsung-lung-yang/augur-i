"""Write the stage-1 job queue (LOG-007) for scripts/run_queue.py --keep_going / scripts/autopilot.sh.

Runs after the pilot (LOG-005/006) and after LOG-007 is committed. One job at a time (LOG-005).
Order (most important first, so a late finish still leaves the core results):
  0. log007_committed: refuses to go on unless log/007_*.md is committed in git; every
     held-out evaluation depends on it (held-out data is not touched before LOG-007, LOG-001)
  1. vanilla LIBERO dev check of the 11 pilot checkpoints not yet checked (T0 seed 0 is the
     curve checkpoint at S) -- sanity check that foresight does not hurt in-distribution
  2. DINOv2 cache: LIBERO, then the rest of SSv2 (needed by T2)
  3. held-out evaluation (LIBERO-Plus 588 episodes + LIBERO-PRO 84, phase main) of the 12 pilot
     checkpoints: T0, T3-TR, T3-TT, T3-R, T5-TR, T5-TT x seeds 0, 1
  4. T2 (DINOv2 target): smoke fine-tune + 8-episode eval, pretraining t2 human+robot (P steps,
     runs/pretrain/P.txt), then T2-TR and T2-TT x seeds 0, 1: fine-tune, vanilla check, held-out
  5. third seed (seed 2) of the 8 conditions: fine-tune, vanilla check, held-out evaluation;
     order T0, T3-TR, T3-R, T3-TT, T2-TR, T2-TT, T5-TR, T5-TT
Each job lists the jobs it needs (`after`), so with --keep_going a failure only skips what
depends on it. Evaluations retry once more at batch 4 on their last attempt.
Usage
  python scripts/make_stage1_queue.py --S 30000
  python scripts/run_queue.py runs/queue/stage1/stage1.jsonl --dry_run
  bash scripts/autopilot.sh start runs/queue/stage1/stage1.jsonl
"""
import argparse
import json
import os
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--S", type=int, default=30000)
p.add_argument("--cache", default="~/augur/data/foresight_cache")
p.add_argument("--frames", default="~/augur/data/ssv2_frames")
p.add_argument("--t0_curve", default="runs/train/t0_curve_s0")
p.add_argument("--out", default="runs/queue/stage1/stage1.jsonl")
args = p.parse_args()
C = os.path.expanduser(args.cache)
F = os.path.expanduser(args.frames)
S = args.S

TRAIN = ("python scripts/train_augur.py --policy.type=smolvla --policy.load_vlm_weights=true "
         "--policy.push_to_hub=false --policy.use_amp=true --dataset.repo_id=lerobot/libero "
         "--dataset.video_backend=torchcodec --batch_size=32 --log_freq=100 --num_workers=8 "
         "--wandb.enable=false")
EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}
PRO_SUITES = "libero_spatial_swap,libero_object_swap,libero_goal_swap,libero_10_swap"
COND = {  # name: (target, mode, pretraining run or None)
    "t0": ("none", "tr", None),
    "t3_tr": ("t3", "tr", "t3_hr"),
    "t3_tt": ("t3", "tt", "t3_hr"),
    "t3_r": ("t3", "tr", "t3_r"),
    "t5_tr": ("t5", "tr", "t5_hr"),
    "t5_tt": ("t5", "tt", "t5_hr"),
    "t2_tr": ("t2", "tr", "t2_hr"),
    "t2_tt": ("t2", "tt", "t2_hr"),
}
PILOT = ["t0", "t3_tr", "t3_tt", "t3_r", "t5_tr", "t5_tt"]
SEED2 = ["t0", "t3_tr", "t3_r", "t3_tt", "t2_tr", "t2_tt", "t5_tr", "t5_tt"]
jobs = []


def add(name, conda, cmd, done, after=(), **kw):
    j = {"name": name, "conda": conda, "cmd": cmd, "done": done}
    if after:
        j["after"] = list(after)
    j.update(kw)
    jobs.append(j)
    return name


def ckpt(run, step):
    return f"{run}/checkpoints/{step:06d}/pretrained_model"


def run_dir(cond, seed):
    if cond == "t0" and seed == 0:
        return args.t0_curve
    sub = "pilot" if (cond in PILOT and seed in (0, 1)) else "stage1"
    return f"runs/train/{sub}/{cond}_s{seed}"


def train(cond, seed, after=()):
    target, mode, pre = COND[cond]
    out = run_dir(cond, seed)
    env = {"AUGUR_TARGET": target, "AUGUR_MODE": mode, "AUGUR_CACHE": C}
    if pre:
        env["AUGUR_INIT"] = f"runs/pretrain/{pre}_s0/final.pt"
    return add(f"train_{cond}_s{seed}", "augur",
               f"env -u HF_HUB_OFFLINE {TRAIN} --steps={S} --save_freq={S} --seed={seed} --output_dir={out}",
               f"{ckpt(out, S)}/model.safetensors", after, env=env, clean=out)


def vanilla(cond, seed, after=()):
    out = f"runs/eval/vanilla/{cond}_s{seed}"
    cmd = (f"python scripts/eval_dev_vanilla.py --ckpt {ckpt(run_dir(cond, seed), S)} --out {out} "
           f"&& test $(tail -n +2 {out}/curve.csv | wc -l) -eq 4 && touch {out}/complete")
    # no `clean`: eval_dev_vanilla.py skips suites already in curve.csv, so a retry resumes
    return add(f"vanilla_{cond}_s{seed}", "augur", cmd, f"{out}/complete", after,
               env=EVAL_ENV, retry_cmd=cmd.replace("--out", "--batch 5 --out", 1))


def heldout(cond, seed, after=()):
    pol = ckpt(run_dir(cond, seed), S)
    out = f"runs/eval/main/{cond}_s{seed}"
    plus = f"python scripts/eval_plan.py --policy {pol} --phase main --batch 8 --out {out}/plus"
    pro = (f"python scripts/eval_plan.py --policy {pol} --phase main --batch 8 --plan env/eval_plan_pro.csv "
           f"--env_type libero --suites {PRO_SUITES} --out {out}/pro")
    a = add(f"main_{cond}_s{seed}_plus", "augur-plus", plus, f"{out}/plus/results.csv", after,
            env=EVAL_ENV, clean=f"{out}/plus", retry_cmd=plus.replace("--batch 8", "--batch 4"))
    b = add(f"main_{cond}_s{seed}_pro", "augur-pro", pro, f"{out}/pro/results.csv", after,
            env=EVAL_ENV, clean=f"{out}/pro", retry_cmd=pro.replace("--batch 8", "--batch 4"))
    return a, b


# 0. LOG-007 must be committed before anything touches the held-out split
GATE = add("log007_committed", None,
           "mkdir -p runs/queue/stage1 && git ls-files --error-unmatch log/007_*.md > /dev/null "
           "&& git diff --quiet HEAD -- log/ && git log -1 --format='%h %cd' -- log/ > runs/queue/stage1/log007.ok",
           "runs/queue/stage1/log007.ok")
# 1. vanilla check of the pilot checkpoints (dev split only: does not need LOG-007)
for seed in (0, 1):
    for cond in PILOT:
        if cond == "t0" and seed == 0:
            continue  # = the T0 learning-curve point at S (runs/eval/t0_curve_s0/curve.csv)
        vanilla(cond, seed)
# 2. DINOv2 cache
dino_l = add("dino_libero", "augur", f"env -u HF_HUB_OFFLINE python scripts/dino_cache.py --source libero --out {C}",
             f"{C}/libero_dino.complete")
dino_s = add("dino_ssv2", "augur", f"env -u HF_HUB_OFFLINE python scripts/dino_cache.py --source ssv2 --out {C} --frames {F}",
             f"{C}/ssv2_dino.complete")
# 3. held-out evaluation of the pilot checkpoints (seed 0 first, then seed 1)
for seed in (0, 1):
    for cond in PILOT:
        heldout(cond, seed, after=[GATE])
# 4. T2
smoke = add("smoke_ft_t2_tt", "augur",
            f"env -u HF_HUB_OFFLINE {TRAIN} --steps=100 --save_freq=100 --seed=0 --output_dir=runs/train/smoke_ft_t2_tt",
            f"{ckpt('runs/train/smoke_ft_t2_tt', 100)}/model.safetensors", [dino_l],
            env={"AUGUR_TARGET": "t2", "AUGUR_MODE": "tt", "AUGUR_CACHE": C}, clean="runs/train/smoke_ft_t2_tt")
smoke_e = add("smoke_eval_t2_tt", "augur-plus",
              f"python scripts/eval_plan.py --policy {ckpt('runs/train/smoke_ft_t2_tt', 100)} --phase pilot --batch 8 "
              f"--out runs/eval/smoke_ft_t2_tt/plus --limit 8 --suites libero_spatial",
              "runs/eval/smoke_ft_t2_tt/plus/results.csv", [smoke], env=EVAL_ENV, clean="runs/eval/smoke_ft_t2_tt/plus")
pre_t2 = add("pretrain_t2_hr", "augur",
             f"env -u HF_HUB_OFFLINE python scripts/pretrain_foresight.py --target t2 --data hr --out runs/pretrain/t2_hr_s0 "
             f"--steps $(cat runs/pretrain/P.txt) --cache {C} --frames {F} --seed 0",
             "runs/pretrain/t2_hr_s0/final.pt", [dino_l, dino_s, smoke_e], clean="runs/pretrain/t2_hr_s0")
for seed in (0, 1):
    for cond in ("t2_tr", "t2_tt"):
        t = train(cond, seed, after=[pre_t2])
        vanilla(cond, seed, after=[t])
        heldout(cond, seed, after=[GATE, t])
# 5. third seed
for cond in SEED2:
    need = [pre_t2] if cond.startswith("t2") else []
    t = train(cond, 2, after=need)
    vanilla(cond, 2, after=[t])
    heldout(cond, 2, after=[GATE, t])

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
H = {"train": 8.6, "vanilla": 0.42, "main": None, "dino": 0.6, "smoke": 0.1, "pretrain": 5.2, "log007": 0}
est = 0.0
for j in jobs:
    n = j["name"]
    est += (4.8 if n.endswith("_plus") and n.startswith("main") else 0.4 if n.startswith("main") else
            next((v for k, v in H.items() if n.startswith(k) and v is not None), 0))
print(f"wrote {args.out}: {len(jobs)} jobs, about {est:.0f} h ({est / 24:.1f} days) on one GPU")
for j in jobs:
    print(f"  {j['name']:26s} {str(j['conda']):10s} after {','.join(j.get('after', [])) or '-'}")
