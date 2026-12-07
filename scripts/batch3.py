"""Batch 3 (LOG-059): train and evaluate the registered items, one per queue job.

  python scripts/batch3.py --item c_actinv_t3tr_s0          # train (S steps) + dev evaluation
  python scripts/batch3.py --item b_prog_t3tt_s0 --train_only
  python scripts/batch3.py --smoke                           # ~10 min: every new switch for 10 steps, then prog:2
  python scripts/batch3.py --report                          # CPU: every registered bar of LOG-059

Items (all from runs/pretrain/t3_hr_s0, S = 30,000 steps, the LOG-004/005 recipe; switches in train_augur.py):
  c_actinv_t3tr_s0        C line: m_invar + action-space invariance (AUGUR_INVAR=1, AUGUR_ACTINV=1)
  d_twopath_sk_t3tt_s0    D line: both paths guarded inside S_k (AUGUR_TWOPATH=1, basis = S_k of T3-TT s0)
  d_twopath_rand_t3tt_s0  D-line control: the same with a random orthonormal 10 x D basis (seed 20261205)
  m_invar_sg_t3tr_s0      mechanism: m_invar whose invariance term does not update LoRA (AUGUR_INVAR_DETACH=1)
  b_prog_t3tt_s0          direction B: progress-aware foresight (AUGUR_PROG=10); evaluated by its gate only
  pathb_zpert_t3tt_s0     path B training (only if the path B gate holds): conditioning shifted inside S_k
  m_invarrc_t3tr_s1       seed 1 of the RandConv variant (its rule is LOG-053's)
  m_invar_t3tr_s2, _s3    seeds 2 and 3 of m_invar (LOG-059 rule 6)
"""
import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--item")
p.add_argument("--train_only", action="store_true")
p.add_argument("--smoke", action="store_true")
p.add_argument("--report", action="store_true")
p.add_argument("--smoke_prog", action="store_true", help="LOG-061: only the prog:2 lookahead on the smoke checkpoint")
p.add_argument("--S", type=int, default=30000)
p.add_argument("--cache", default="~/augur/data/foresight_cache")
args = p.parse_args()
REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
C = os.path.expanduser(args.cache)
BASIS = "runs/pathb/t3_tt_s0/basis.npy"
CALIB = "runs/pathb/t3_tt_s0/calib.json"
TRAIN = ("python scripts/train_augur.py --policy.type=smolvla --policy.load_vlm_weights=true "
         "--policy.push_to_hub=false --policy.use_amp=true --dataset.repo_id=lerobot/libero "
         "--dataset.video_backend=torchcodec --batch_size=32 --log_freq=100 --num_workers=8 "
         "--wandb.enable=false")
PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")


def zpert_size():
    return f"{json.load(open(CALIB))['size']:.6f}" if os.path.exists(CALIB) else "0"


ITEMS = {  # name: (mode, seed, switches)
    "c_actinv_t3tr_s0": ("tr", 0, {"AUGUR_INVAR": "1.0", "AUGUR_ACTINV": "1.0"}),
    "d_twopath_sk_t3tt_s0": ("tt", 0, {"AUGUR_TWOPATH": "1.0", "AUGUR_TWOPATH_BASIS": BASIS}),
    "d_twopath_rand_t3tt_s0": ("tt", 0, {"AUGUR_TWOPATH": "1.0", "AUGUR_TWOPATH_BASIS": "random:10:20261205"}),
    "m_invar_sg_t3tr_s0": ("tr", 0, {"AUGUR_INVAR": "1.0", "AUGUR_INVAR_DETACH": "1"}),
    "b_prog_t3tt_s0": ("tt", 0, {"AUGUR_PROG": "10"}),
    "b_prog_t3tt_s1": ("tt", 1, {"AUGUR_PROG": "10"}),  # LOG-066: second seed, only if the direction-B gate passes
    "pathb_zpert_t3tt_s0": ("tt", 0, {"AUGUR_ZPERT_BASIS": BASIS, "AUGUR_ZPERT_SIZE": None}),
    "m_invarrc_t3tr_s1": ("tr", 1, {"AUGUR_INVAR": "1.0", "AUGUR_INVAR_VIEW": "randconv"}),  # LOG-053 rule
    "m_invar_t3tr_s2": ("tr", 2, {"AUGUR_INVAR": "1.0"}),
    "m_invar_t3tr_s3": ("tr", 3, {"AUGUR_INVAR": "1.0"}),
    "m_invar_t3tr_s4": ("tr", 4, {"AUGUR_INVAR": "1.0"}),  # LOG-067: the fourth seed promised in Stage 1
}


def conda(env, cmd):
    exe = os.environ.get("CONDA_EXE")
    base = str(Path(exe).resolve().parent.parent) if exe else \
        subprocess.run(["conda", "info", "--base"], capture_output=True, text=True).stdout.strip()
    return f"source {base}/etc/profile.d/conda.sh && conda activate {env} && cd {shlex.quote(str(REPO))} && {cmd}"


def run(line, check=True):
    print(f"[{time.strftime('%m-%d %H:%M')}] $ {line[-300:]}", flush=True)
    rc = subprocess.run(["bash", "-c", line]).returncode
    if rc and check:
        sys.exit(f"step failed (rc {rc})")
    return rc


def ckpt(out, steps):
    return f"{out}/checkpoints/{steps:06d}/pretrained_model"


def train(name, mode, seed, sw, steps, out, extra_args=""):
    if os.path.exists(f"{ckpt(out, steps)}/model.safetensors"):
        return out
    if os.path.exists(out):
        os.rename(out, out + time.strftime(".partial_%m%d_%H%M"))
    env = {"AUGUR_TARGET": "t3", "AUGUR_MODE": mode, "AUGUR_CACHE": C, "AUGUR_INIT": "runs/pretrain/t3_hr_s0/final.pt"}
    env.update({k: (zpert_size() if v is None else v) for k, v in sw.items()})
    e = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    return run(conda("augur", f"{e} env -u HF_HUB_OFFLINE {TRAIN} --steps={steps} --save_freq={steps} --seed={seed} "
                              f"--output_dir={out} {extra_args}"), check=False) == 0 and out


def dev_eval(name, policy):
    out = f"runs/eval/pilot2/{name}/plus"
    if os.path.exists(f"{out}/results.csv"):
        return
    if os.path.exists(out):
        os.rename(out, out + time.strftime(".partial_%m%d_%H%M"))
    env = "HF_HUB_OFFLINE=1 MUJOCO_GL=egl GALLIUM_DRIVER=d3d12"
    run(conda("augur-plus", f"{env} python scripts/eval_plan.py --policy {policy} --phase pilot --batch 8 --out {out}"))


def smoke():
    """Every new switch for 10 steps (batch 8), then the prog lookahead on 2 episodes. Never blocks the queue."""
    out = Path("runs/b3/smoke")
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, (mode, seed, sw) in ITEMS.items():
        if name.startswith("m_invar_t3tr_s"):
            continue
        sw = dict(sw)
        if name == "pathb_zpert_t3tt_s0":
            sw["AUGUR_ZPERT_SIZE"] = "0.1"
        o = f"runs/b3/smoke/{name}"
        if os.path.exists(o):
            os.rename(o, o + time.strftime(".old_%m%d_%H%M%S"))
        env = {"AUGUR_TARGET": "t3", "AUGUR_MODE": mode, "AUGUR_CACHE": C, "AUGUR_INIT": "runs/pretrain/t3_hr_s0/final.pt", **sw}
        e = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        cmd = TRAIN.replace("--batch_size=32", "--batch_size=8").replace("--log_freq=100", "--log_freq=2")
        rc = run(conda("augur", f"{e} env -u HF_HUB_OFFLINE {cmd} --steps=10 --save_freq=10 --seed=0 --output_dir={o} "
                                f"> {o}.log 2>&1"), check=False)
        ok = rc == 0 and os.path.exists(f"{ckpt(o, 10)}/model.safetensors")
        info = {}
        if ok:
            j = Path(ckpt(o, 10)) / "augur_train.json"
            info = json.load(open(j)) if j.exists() else {}
            info = info.get("remedy") or info  # LOG-061: the batch-3 switches are recorded under "remedy"
        lines.append(f"{name}: {'ok' if ok else f'FAILED rc={rc} (see {o}.log)'}"
                     + (f"; augur_train.json actinv={info.get('actinv')} twopath={info.get('twopath')} "
                        f"invar_detach={info.get('invar_detach')} prog={info.get('prog')} zpert={info.get('zpert_size')}" if ok else ""))
        print(lines[-1], flush=True)
    lines.append(smoke_prog())
    print(lines[-1], flush=True)
    (out / "report.txt").write_text("\n".join(lines) + "\n")


def smoke_prog():
    pc = ckpt("runs/b3/smoke/b_prog_t3tt_s0", 10)
    o = "runs/b3/smoke/prog_eval"
    if os.path.exists(o):
        os.rename(o, o + time.strftime(".old_%m%d_%H%M%S"))
    if os.path.exists(f"{pc}/model.safetensors"):
        env = "HF_HUB_OFFLINE=1 MUJOCO_GL=egl GALLIUM_DRIVER=d3d12 AUGUR_LOOKAHEAD=prog:2"
        rc = run(conda("augur-plus", f"{env} python scripts/eval_plan.py --policy {pc} --phase pilot --every 10 --offset 2 "
                                     f"--batch 11 --suites libero_spatial --limit 2 --out runs/b3/smoke/prog_eval/plus "
                                     f"> runs/b3/smoke/prog_eval.log 2>&1"), check=False)
        ok = rc == 0 and os.path.exists("runs/b3/smoke/prog_eval/plus/results.csv")
        return f"prog:2 lookahead: {'ok' if ok else f'FAILED rc={rc} (see runs/b3/smoke/prog_eval.log)'}"
    return "prog:2 lookahead: not run (no smoke checkpoint)"


# ------------------------------------------------------------------ report (CPU)
def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in PLUS}


def plus(d, keys=None):
    keys = keys or list(d)
    return 100 * np.mean([np.mean([d[k] for k in keys if k[2] == a]) for a in PLUS if any(k[2] == a for k in keys)])


def dev(name):
    for d in (f"runs/eval/pilot2/{name}/plus/results.csv", f"runs/eval/pilot/{name}/plus/results.csv"):
        r = load(d)
        if r:
            return r
    return None


def t0_mean():
    t0 = [load(f"runs/eval/pilot/t0_s{s}/plus/results.csv") for s in (0, 1, 2)]
    t0 = [d for d in t0 if d]
    return np.mean([plus(d) for d in t0]) if t0 else None


def fmt(x):
    return "n/a" if x is None else f"{x:.1f}"


def report():
    T0 = t0_mean()
    S = {n: (plus(dev(n)) if dev(n) else None) for n in
         ["c_actinv_t3tr_s0", "m_invar_t3tr_s0", "m_invar_t3tr_s1", "m_invar_t3tr_s2", "m_invar_t3tr_s3",
          "d_twopath_sk_t3tt_s0", "d_twopath_rand_t3tt_s0", "m_invar_sg_t3tr_s0", "pathb_zpert_t3tt_s0",
          "m_invarrc_t3tr_s0", "m_invarrc_t3tr_s1"]}
    tr0 = dev("t3_tr_s0")
    TR = plus(tr0) if tr0 else 33.3
    print(f"T0 dev mean {fmt(T0)}; T3-TR s0 {fmt(TR)}")
    for n, v in S.items():
        print(f"  {n:24s} {fmt(v)}")
    c = S["c_actinv_t3tr_s0"]
    if c is not None and T0 is not None:
        print(f"(C-1) c_actinv >= T0 + 3: {c - T0:+.1f} -> {'holds' if c - T0 >= 3 else 'not shown'}")
        if S["m_invar_t3tr_s0"] is not None:
            g = c - S["m_invar_t3tr_s0"]
            print(f"(C-2) c_actinv >= m_invar s0 + 2: {g:+.1f} -> {'holds' if g >= 2 else 'not shown'}")
    d, r = S["d_twopath_sk_t3tt_s0"], S["d_twopath_rand_t3tt_s0"]
    if d is not None:
        print(f"(D-1) two paths in S_k >= TR - 1 ({TR - 1:.1f}): {d:.1f} -> {'holds (stops the harm)' if d >= TR - 1 else 'not shown'}")
        print(f"(D-2, gain, draft) two paths in S_k > TR ({TR:.1f}): {'holds' if d > TR else 'not shown'}")
    if d is not None and r is not None:
        print(f"(D-3) S_k version >= random version + 3: {d - r:+.1f} -> {'holds' if d - r >= 3 else 'not shown'}")
    sg = S["m_invar_sg_t3tr_s0"]
    if sg is not None and S["m_invar_t3tr_s0"] is not None:
        print(f"(M-1) stop-gradient m_invar within T3-TR s0 +/- 2: {sg - TR:+.1f} -> {'holds' if abs(sg - TR) <= 2 else 'not shown'}")
        print(f"(M-2) stop-gradient m_invar <= m_invar s0 - 2: {sg - S['m_invar_t3tr_s0']:+.1f} -> "
              f"{'holds' if sg <= S['m_invar_t3tr_s0'] - 2 else 'not shown'}")
    rc = [S["m_invarrc_t3tr_s0"], S["m_invarrc_t3tr_s1"]]
    if T0 is not None and None not in rc:
        g = [x - T0 for x in rc]
        print(f"(RC-seeds, LOG-053) m_invarrc two seeds: mean {np.mean(g):+.1f}, each {g[0]:+.1f}, {g[1]:+.1f}; "
              f"mean >= +3 and each >= +1 -> {'holds' if np.mean(g) >= 3 and min(g) >= 1 else 'not shown'}")
    zp, tt0 = S["pathb_zpert_t3tt_s0"], dev("t3_tt_s0")
    if zp is not None and tt0:
        g = zp - plus(tt0)
        print(f"(P-1) path B training >= T3-TT s0 + 3: {g:+.1f} -> {'holds' if g >= 3 else 'not shown'}")
    seeds = [S[f"m_invar_t3tr_s{i}"] for i in range(4) if S[f"m_invar_t3tr_s{i}"] is not None]
    if T0 is not None and len(seeds) >= 3:
        g = [x - T0 for x in seeds]
        print(f"(C-seeds) m_invar seeds {len(seeds)}: mean {np.mean(g):+.1f} over T0, each seed {', '.join(f'{x:+.1f}' for x in g)}; "
              f"rule mean >= +3 and each >= +1 -> {'holds' if np.mean(g) >= 3 and min(g) >= 1 else 'not shown'}")


if args.smoke_prog:
    r = smoke_prog()
    print(r, flush=True)
    Path("runs/b3/smoke/prog_report.txt").write_text(r + "\n")
elif args.smoke:
    smoke()
elif args.report:
    report()
elif args.item:
    assert args.item in ITEMS, f"unknown item {args.item}"
    mode, seed, sw = ITEMS[args.item]
    if args.item == "pathb_zpert_t3tt_s0":
        assert os.path.exists(CALIB), f"{CALIB} missing: the path B size is not calibrated"
    out = train(args.item, mode, seed, sw, args.S, f"runs/train/pilot2/{args.item}")
    if not out:
        sys.exit("training failed")
    if not args.train_only:
        dev_eval(args.item, ckpt(out, args.S))
else:
    sys.exit("--item NAME, --smoke or --report")
