"""Write the round-1 remedy queue (LOG-008, C-line) for scripts/run_queue.py --keep_going / autopilot.sh.

Screening only: dev split (pilot list, LIBERO-Plus 420 episodes; PRO Position is 0% on dev and is
skipped), single seed, compared with T0 of the same seed on the same episodes (pilot results).
One job at a time. Order (most important first):
  0. log008_committed: refuses to go on unless the formal LOG-008 (English and Chinese) is committed
     eval_t0_s2_dev: T0 seed 2 on the dev list (reference = mean of T0 seeds 0, 1, 2)
  1. weight-space, no training:
       w_sim            CPU: expert-weight similarity between runs (shared initialisation check)
       w_interp_t3tr_s0_a{30,50,70}   T3-TR s0 moved toward T0 s0 (weight on T0 = 0.3 / 0.5 / 0.7)
       w_interp_t3r_s0_a50            T3-R s0 halfway to T0 s0 (repairing the weak seed)
       w_ckptavg_t0_s0                T0 s0 checkpoints 20k, 25k, 30k averaged (no extra training)
       w_soup_t0                      T0 seeds 0, 1, 2 averaged (control; expected to fail)
  2. training-based remedies, seed 0, from the T3 human+robot pretraining, S steps:
       m_invar_t3tr_s0    appearance-invariant foresight (AUGUR_INVAR=1.0)
       m_drift_t3tr_s0    drift penalty (AUGUR_DRIFT=0.1, reference T3-TR s0)
       m_detach_t3tt_s0   foresight does not update the backbone, in TT mode (AUGUR_FS_DETACH=1)
       m_invarrc_t3tr_s0  appearance-invariant foresight with a random-convolution view (textures too)
     each followed by its dev evaluation.
Seed-1 replications and diagnosis-driven new versions are appended later (LOG-008 rules), with
`--append`.
Usage
  python scripts/make_pilot2_queue.py --S 30000
  python scripts/run_queue.py runs/queue/pilot2/pilot2.jsonl --dry_run
  bash scripts/autopilot.sh start runs/queue/pilot2/pilot2.jsonl
"""
import argparse
import json
import os
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--S", type=int, default=30000)
p.add_argument("--cache", default="~/augur/data/foresight_cache")
p.add_argument("--t0_curve", default="runs/train/t0_curve_s0")
p.add_argument("--out", default="runs/queue/pilot2/pilot2.jsonl")
args = p.parse_args()
C = os.path.expanduser(args.cache)
S = args.S

TRAIN = ("python scripts/train_augur.py --policy.type=smolvla --policy.load_vlm_weights=true "
         "--policy.push_to_hub=false --policy.use_amp=true --dataset.repo_id=lerobot/libero "
         "--dataset.video_backend=torchcodec --batch_size=32 --log_freq=100 --num_workers=8 "
         "--wandb.enable=false")
EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}
W = "runs/pilot2/weights"
jobs = []


def add(name, conda, cmd, done, after=(), **kw):
    j = {"name": name, "conda": conda, "cmd": cmd, "done": done}
    if after:
        j["after"] = list(after)
    j.update(kw)
    jobs.append(j)
    return name


def ckpt(run, step=S):
    return f"{run}/checkpoints/{step:06d}/pretrained_model"


def run(cond, seed):
    if cond == "t0" and seed == 0:
        return args.t0_curve
    sub = "pilot" if seed in (0, 1) and cond in ("t0", "t3_tr", "t3_tt", "t3_r", "t5_tr", "t5_tt") else "stage1"
    return f"runs/train/{sub}/{cond}_s{seed}"


def dev_eval(name, policy, after):
    out = f"runs/eval/pilot2/{name}/plus"
    cmd = f"python scripts/eval_plan.py --policy {policy} --phase pilot --batch 8 --out {out}"
    return add(f"eval_{name}", "augur-plus", cmd, f"{out}/results.csv", after,
               env=EVAL_ENV, clean=out, retry_cmd=cmd.replace("--batch 8", "--batch 4"))


def weights(name, inputs, w, after):
    out = f"{W}/{name}"
    cmd = f"python scripts/weight_avg.py --force --out {out} --inputs {' '.join(inputs)} --weights {','.join(str(x) for x in w)}"
    a = add(f"make_{name}", "augur", cmd, f"{out}/model.safetensors", after, clean=out)
    return dev_eval(name, out, [a])


def remedy(name, cond, seed, env, after):
    target, mode = {"t3_tr": ("t3", "tr"), "t3_tt": ("t3", "tt")}[cond]
    out = f"runs/train/pilot2/{name}"
    e = {"AUGUR_TARGET": target, "AUGUR_MODE": mode, "AUGUR_CACHE": C,
         "AUGUR_INIT": "runs/pretrain/t3_hr_s0/final.pt", **env}
    t = add(f"train_{name}", "augur",
            f"env -u HF_HUB_OFFLINE {TRAIN} --steps={S} --save_freq={S} --seed={seed} --output_dir={out}",
            f"{ckpt(out)}/model.safetensors", after, env=e, clean=out)
    return dev_eval(name, ckpt(out), [t])


GATE = add("log008_committed", None,
           "mkdir -p runs/queue/pilot2 && git ls-files --error-unmatch log/008_remedy_registration.md "
           "log/en/008_remedy_registration.md > /dev/null && git diff --quiet HEAD -- log/ "
           "&& git log -1 --format='%h %cd' -- log/ > runs/queue/pilot2/log008.ok",
           "runs/queue/pilot2/log008.ok")
T0 = [ckpt(run("t0", s)) for s in (0, 1, 2)]
# T0 seed 2 on the dev list, so that candidates are compared with the mean of three T0 seeds
# (LOG-008 Section 3b, A1: seed noise dominates single-seed screening)
_o = "runs/eval/pilot/t0_s2/plus"
_c = f"python scripts/eval_plan.py --policy {T0[2]} --phase pilot --batch 8 --out {_o}"
add("eval_t0_s2_dev", "augur-plus", _c, f"{_o}/results.csv", [GATE], env=EVAL_ENV, clean=_o,
    retry_cmd=_c.replace("--batch 8", "--batch 4"))
sim = add("w_sim", "augur",
          f"mkdir -p runs/pilot2 && python scripts/weight_similarity.py {T0[0]} {T0[1]} {T0[2]} "
          f"{ckpt(run('t3_tr', 0))} {ckpt(run('t3_r', 0))} > runs/pilot2/weight_similarity.txt",
          "runs/pilot2/weight_similarity.txt", [GATE])
for a in (30, 50, 70):
    weights(f"w_interp_t3tr_s0_a{a}", [ckpt(run("t3_tr", 0)), T0[0]], [1 - a / 100, a / 100], [GATE])
weights("w_interp_t3r_s0_a50", [ckpt(run("t3_r", 0)), T0[0]], [0.5, 0.5], [GATE])
weights("w_ckptavg_t0_s0", [ckpt(args.t0_curve, s) for s in (S - 10000, S - 5000, S)], [1 / 3] * 3, [GATE])
weights("w_soup_t0", T0, [1 / 3] * 3, [GATE])
remedy("m_invar_t3tr_s0", "t3_tr", 0, {"AUGUR_INVAR": "1.0"}, [GATE])
remedy("m_drift_t3tr_s0", "t3_tr", 0,
       {"AUGUR_DRIFT": "0.1", "AUGUR_DRIFT_REF": f"{ckpt(run('t3_tr', 0))}/augur_lora.safetensors"}, [GATE])
remedy("m_detach_t3tt_s0", "t3_tt", 0, {"AUGUR_FS_DETACH": "1"}, [GATE])
remedy("m_invarrc_t3tr_s0", "t3_tr", 0, {"AUGUR_INVAR": "1.0", "AUGUR_INVAR_VIEW": "randconv"}, [GATE])

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
est = sum(3.5 if j["name"].startswith("eval_") else 9.5 if j["name"].startswith("train_") else 0.05 for j in jobs)
print(f"wrote {args.out}: {len(jobs)} jobs, about {est:.0f} h ({est / 24:.1f} days) on one GPU")
for j in jobs:
    print(f"  {j['name']:28s} {str(j['conda']):10s} after {','.join(j.get('after', [])) or '-'}")
