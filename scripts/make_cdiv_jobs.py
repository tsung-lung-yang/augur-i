"""Jobs of the candidate-diversity check (LOG-043; rerun after a fault, LOG-049).

  python scripts/make_cdiv_jobs.py > runs/queue/pilot2/cdiv2_jobs.jsonl
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl runs/queue/pilot2/cdiv2_jobs.jsonl --after slot2

LOG-049: the first run (cand_div_run, 2026-12-03 04:22) set HF_HUB_OFFLINE=1; the dataset loader asked
the Hub for the dataset version and stopped. The rerun runs online, as training does. The measurement,
the registered thresholds and the prediction are unchanged.

cand_div_run2 starts only before 2026-12-04 23:00 (la_guard.py) and never blocks the queue; about
10-30 min of GPU. cand_div_report2 then writes runs/cand_div/report.txt (CPU, seconds), which the
skip rule of la_fs8 reads (LOG-046).
"""
import json

UNTIL = "2026-12-04 23:00"
MK = "runs/cand_div/job.done"
jobs = [
    {"name": "cand_div_run2", "conda": "augur",
     "cmd": f'env -u HF_HUB_OFFLINE python scripts/la_guard.py --until "{UNTIL}" --marker {MK} -- '
            'python scripts/cand_div.py --run',
     "done": MK},
    {"name": "cand_div_report2", "conda": "augur",
     "cmd": "python scripts/cand_div.py --report > runs/cand_div/report.txt",
     "done": "runs/cand_div/report.txt", "after": ["cand_div_run2"]},
]
for j in jobs:
    print(json.dumps(j))
