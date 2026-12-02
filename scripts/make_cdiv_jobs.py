"""Jobs of the candidate-diversity check (LOG-043).

  python scripts/make_cdiv_jobs.py > runs/queue/pilot2/cdiv_jobs.jsonl
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl runs/queue/pilot2/cdiv_jobs.jsonl --after e1_report

cand_div_run starts only before 2026-12-04 23:00 (la_guard.py) and never blocks the queue; about
10-30 min of GPU. cand_div_report then writes runs/cand_div/report.txt (CPU, seconds).
"""
import json

UNTIL = "2026-12-04 23:00"
MK = "runs/cand_div/job.done"
jobs = [
    {"name": "cand_div_run", "conda": "augur",
     "cmd": f'python scripts/la_guard.py --until "{UNTIL}" --marker {MK} -- python scripts/cand_div.py --run',
     "env": {"HF_HUB_OFFLINE": "1"}, "done": MK},
    {"name": "cand_div_report", "conda": "augur",
     "cmd": "python scripts/cand_div.py --report > runs/cand_div/report.txt",
     "done": "runs/cand_div/report.txt", "after": ["cand_div_run"]},
]
for j in jobs:
    print(json.dumps(j))
