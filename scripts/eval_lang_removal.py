"""Instruction-removal test (E7 (c) and E9, LOG-008 Sections 2b and 4; LOG-009).

Vanilla LIBERO (no perturbation), all 10 tasks of each suite (tasks seen in training; not the
LIBERO-Plus/PRO held-out evaluation), n_init initial states per task. Every episode is run twice:
with the real instruction, and with an uninformative one ("complete the task", through
eval_mixed.py's AUGUR_DIAG_LANG). Registered settings otherwise (256 px, n_action_steps 5, bf16).

Prediction (registered): the success drop when the instruction is removed is at least 10 points
smaller than T0's for at least two of the three foresight models, per suite and over both suites.

Writes <out>/lang.csv: ckpt, suite, mode, task, successes, episodes. Resumable.
Usage:
  python scripts/eval_lang_removal.py --ckpt <pretrained_model> --out runs/eval/lang/<name>
  LOG-014 in-distribution check (TT, real instruction only, imagination error logged):
  python scripts/eval_lang_removal.py --ckpt <tt pretrained_model> --out runs/eval/indist/<name> --modes real --fs_log
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--out", required=True)
p.add_argument("--suites", default="libero_goal,libero_spatial")
p.add_argument("--n_init", type=int, default=5)
p.add_argument("--batch", type=int, default=10)
p.add_argument("--n_action_steps", type=int, default=5)
p.add_argument("--obs", type=int, default=256)
p.add_argument("--seed", type=int, default=1000)
p.add_argument("--blank", default="complete the task")
p.add_argument("--modes", default="real,blank", help="LOG-014 in-distribution check: real only")
p.add_argument("--fs_log", action="store_true", help="LOG-014: log the imagination error (fs_log.py), TT checkpoints")
args = p.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
csv_path = out / "lang.csv"
done = set()
if csv_path.exists():
    done = {(r["suite"], r["mode"]) for r in csv.DictReader(open(csv_path))}
here = Path(__file__).resolve().parent
new_file = not csv_path.exists()
with open(csv_path, "a", newline="") as fcsv:
    w = csv.writer(fcsv)
    if new_file:
        w.writerow(["ckpt", "suite", "mode", "task", "successes", "episodes"])
    for suite in args.suites.split(","):
        for mode in args.modes.split(","):
            if (suite, mode) in done:
                continue
            spec = [[t, e] for t in range(10) for e in range(args.n_init)]
            n_real = len(spec)
            while len(spec) % args.batch:
                spec.append(spec[-1])
            sdir = out / f"{suite}_{mode}"
            sdir.mkdir(exist_ok=True)
            json.dump(spec, open(sdir / "spec.json", "w"))
            env = dict(os.environ, PYTHONUNBUFFERED="1", AUGUR_MIXED_SPEC=str(sdir / "spec.json"), AUGUR_EVAL_VIDEOS="0")
            env.pop("AUGUR_DIAG_LANG", None)
            env.pop("AUGUR_FS_LOG", None)
            if args.fs_log:
                env["AUGUR_FS_LOG"] = str(sdir / "fslog")
            if mode == "blank":
                env["AUGUR_DIAG_LANG"] = args.blank
            cmd = [sys.executable, str(here / "eval_mixed.py"),
                   f"--policy.path={args.ckpt}", "--env.type=libero", f"--env.task={suite}",
                   f"--eval.batch_size={args.batch}", f"--eval.n_episodes={args.batch}",
                   f"--policy.n_action_steps={args.n_action_steps}", "--policy.use_amp=true",
                   f"--env.observation_height={args.obs}", f"--env.observation_width={args.obs}",
                   f"--seed={args.seed}", f"--output_dir={sdir / 'lerobot'}"]
            with open(sdir / "log.txt", "w") as log:
                rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc:
                sys.exit(f"{suite} {mode}: FAILED (see {sdir / 'log.txt'})")
            info = json.load(open(sdir / "lerobot" / "eval_info.json"))
            # eval_mixed reports one "task" per chunk: successes of chunk c, slot j = spec[c * batch + j]
            succ = {}
            for t in info["per_task"]:
                for j, v in enumerate(t["metrics"]["successes"]):
                    succ[int(t["task_id"]) * args.batch + j] = v
            per = {}
            for kk in range(n_real):
                tk = spec[kk][0]
                v = succ.get(kk)
                per.setdefault(tk, []).append(None if v is None or v != v else int(bool(v)))
            tot = 0
            for t in range(10):
                s = [v for v in per.get(t, []) if v is not None]
                k = sum(s)
                tot += k
                w.writerow([args.ckpt, suite, mode, t, k, len(s)])
            fcsv.flush()
            print(f"{suite} {mode}: {tot}/{n_real}", flush=True)
(out / "done").write_text("ok\n")
print("done", flush=True)
