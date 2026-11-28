"""Jobs registered in LOG-010. Two files, inserted at two places of the round-1 queue:

  python scripts/make_p041b_jobs.py
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl runs/queue/pilot2/p041b.jsonl --after video_t3_tt_s0
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl runs/queue/pilot2/p041b_late.jsonl --after slot2

p041b.jsonl (after the demonstration videos):
  cond_{t2,t3,t5}_tt_s0   dev pilot list with imagination-error logging (eval_plan.py --fs_log)
  cond_report
  o1_{t2,t3,t5}_tt_s0     perfect-foresight test O1 (offline, demonstration validation rows)
  o1_report
  e1_run, e1_report       drift and appearance sensitivity of the 24 stage-1 models
p041b_late.jsonl (after slot2):
  eval_ttoff_t3_tt_s0     T3-TT seed 0 on the dev list with imagination masked (AUGUR_TT_OFF=1)
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--S", type=int, default=30000)
p.add_argument("--out", default="runs/queue/pilot2/p041b.jsonl")
p.add_argument("--out_late", default="runs/queue/pilot2/p041b_late.jsonl")
args = p.parse_args()
EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}
TT = {"t2": "runs/train/stage1/t2_tt_s0", "t3": "runs/train/pilot/t3_tt_s0", "t5": "runs/train/pilot/t5_tt_s0"}


def ckpt(run):
    return f"{run}/checkpoints/{args.S:06d}/pretrained_model"


def job(name, conda, cmd, done, after=(), **kw):
    j = {"name": name, "conda": conda, "cmd": cmd, "done": done}
    if after:
        j["after"] = list(after)
    j.update(kw)
    return j


jobs, late = [], []
for t, run in TT.items():
    out = f"runs/eval/cond/{t}_tt_s0/plus"
    c = f"python scripts/eval_plan.py --policy {ckpt(run)} --phase pilot --batch 8 --fs_log --out {out}"
    jobs.append(job(f"cond_{t}_tt_s0", "augur-plus", c, f"{out}/results.csv", env=EVAL_ENV, clean=out,
                    retry_cmd=c.replace("--batch 8", "--batch 4")))
jobs.append(job("cond_report", "augur", "python scripts/cond_report.py > runs/eval/cond/report.txt",
                "runs/eval/cond/report.txt", [f"cond_{t}_tt_s0" for t in TT]))
for t, run in TT.items():
    out = f"runs/o1/{t}_tt_s0"
    jobs.append(job(f"o1_{t}_tt_s0", "augur", f"python scripts/o1_test.py --ckpt {ckpt(run)} --out {out}",
                    f"{out}/done", env={"HF_HUB_OFFLINE": "1"}, clean=out))
jobs.append(job("o1_report", "augur", "python scripts/o1_test.py --report > runs/o1/report.txt",
                "runs/o1/report.txt", [f"o1_{t}_tt_s0" for t in TT]))
jobs.append(job("e1_run", "augur", f"python scripts/e1_drift.py --run --S {args.S}", "runs/e1/done",
                env={"HF_HUB_OFFLINE": "1"}))
jobs.append(job("e1_report", "augur", "python scripts/e1_drift.py --report > runs/e1/report.txt",
                "runs/e1/report.txt", ["e1_run"]))
out = "runs/eval/pilot2/ttoff_t3_tt_s0/plus"
c = f"python scripts/eval_plan.py --policy {ckpt(TT['t3'])} --phase pilot --batch 8 --out {out}"
late.append(job("eval_ttoff_t3_tt_s0", "augur-plus", c, f"{out}/results.csv", env={**EVAL_ENV, "AUGUR_TT_OFF": "1"},
                clean=out, retry_cmd=c.replace("--batch 8", "--batch 4")))

for path, js in ((args.out, jobs), (args.out_late, late)):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for j in js:
            f.write(json.dumps(j) + "\n")
    print(f"wrote {path}: {len(js)} jobs")
    for j in js:
        print(f"  {j['name']:22s} {str(j['conda']):10s} after {','.join(j.get('after', [])) or '-'}")
