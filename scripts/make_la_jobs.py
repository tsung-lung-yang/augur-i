"""Jobs of the oracle lookahead pilot (exploratory; LOG-041).

  python scripts/make_la_jobs.py > runs/queue/pilot2/la_jobs.jsonl
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl runs/queue/pilot2/la_jobs.jsonl --after eval_t0c_s0

First a smoke test (fs:2, the first 2 of those rows of libero_spatial, about 10 min), then T3-TT s0 on
every 10th row of each suite of the dev list (eval_plan.py --every 10), four conditions:
  la_n1     AUGUR_LOOKAHEAD=fs:1   the plain policy with the generator's noise (= random choice)
  la_fs4    AUGUR_LOOKAHEAD=fs:4   4 candidates, simulator lookahead, closest to the imagined future
  la_med4   AUGUR_LOOKAHEAD=med:4  4 candidates, the medoid (stand-in for the policy's likelihood)
  la_fs2    AUGUR_LOOKAHEAD=fs:2   2 candidates, as la_fs4
Each starts only before 2026-12-03 18:00 (la_guard.py) and never blocks the queue.
"""
import json

S = 30000
CK = f"runs/train/pilot/t3_tt_s0/checkpoints/{S:06d}/pretrained_model"
EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}
UNTIL = "2026-12-03 18:00"
CONDS = [("la_smoke", "fs:2", " --suites libero_spatial --limit 2"),
         ("la_n1", "fs:1", ""), ("la_fs4", "fs:4", ""), ("la_med4", "med:4", ""), ("la_fs2", "fs:2", "")]
jobs = []
for name, spec, extra in CONDS:
    out = f"runs/eval/la/{name}_t3tt_s0/plus"
    mk = f"runs/eval/la/{name}_t3tt_s0.done"
    cmd = (f'python scripts/la_guard.py --until "{UNTIL}" --marker {mk} -- '
           f"python scripts/eval_plan.py --policy {CK} --phase pilot --every 10 --batch 11{extra} --out {out}")
    jobs.append({"name": f"{name}_t3tt_s0", "conda": "augur-plus", "cmd": cmd,
                 "env": {**EVAL_ENV, "AUGUR_LOOKAHEAD": spec}, "done": mk, "clean": out})
jobs.append({"name": "la_report", "conda": "augur", "cmd": "python scripts/la_report.py > runs/eval/la/report.txt",
             "done": "runs/eval/la/report.txt"})
for j in jobs:
    print(json.dumps(j))
