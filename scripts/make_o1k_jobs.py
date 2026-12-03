"""Jobs of O1-k (LOG-052): is the harm of the true future in S_k?

  python scripts/make_o1k_jobs.py > runs/queue/pilot2/o1k_jobs.jsonl
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl runs/queue/pilot2/o1k_jobs.jsonl --after la_fs8

No training; o1k_t3tt_s0 takes about 10 min (O1 took 5 min for four conditions). It starts only
before 2026-12-05 05:00 (la_guard.py) and never blocks the queue. o1k_report is CPU (seconds).
"""
import json

UNTIL = "2026-12-05 05:00"
CK = "runs/train/pilot/t3_tt_s0/checkpoints/030000/pretrained_model"
BASIS = "runs/pathb/t3_tt_s0/basis.npy"

jobs = [
    {"name": "o1k_t3tt_s0", "conda": "augur", "done": "runs/o1k/t3_tt_s0.done",
     "cmd": f'env -u HF_HUB_OFFLINE python scripts/la_guard.py --until "{UNTIL}" --marker runs/o1k/t3_tt_s0.done -- '
            f"python scripts/o1k.py --ckpt {CK} --basis {BASIS} --out runs/o1k/t3_tt_s0"},
    {"name": "o1k_report", "conda": "augur", "done": "runs/o1k/report.txt", "after": ["o1k_t3tt_s0"],
     "cmd": "mkdir -p runs/o1k && python scripts/o1k.py --report > runs/o1k/report.txt"},
]
for j in jobs:
    print(json.dumps(j))
