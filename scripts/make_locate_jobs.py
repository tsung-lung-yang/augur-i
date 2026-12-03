"""Jobs of L1-L3 (LOG-050 Section 3): where the test-time harm sits in m_invarrc_t3tt_s0.

  python scripts/make_locate_jobs.py > runs/queue/pilot2/locate_jobs.jsonl
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl runs/queue/pilot2/locate_jobs.jsonl --after cand_div_report2

No training. loc_s2 (s2_paths.py, ~15 min) and loc_o1 (o1_test.py, ~20-30 min) start only before
2026-12-04 12:00 (la_guard.py) and never block the queue. loc_report is CPU (seconds).
"""
import json

UNTIL = "2026-12-04 12:00"
CK = "runs/train/pilot2/m_invarrc_t3tt_s0/checkpoints/030000/pretrained_model"
N = "m_invarrc_t3tt_s0"


def guard(marker, cmd):
    return f'env -u HF_HUB_OFFLINE python scripts/la_guard.py --until "{UNTIL}" --marker {marker} -- {cmd}'


jobs = [
    {"name": "loc_s2", "conda": "augur", "done": "runs/locate/s2.done",
     "cmd": guard("runs/locate/s2.done", f"python scripts/s2_paths.py --ckpt {CK} --out runs/s2/{N}")},
    {"name": "loc_o1", "conda": "augur", "done": "runs/locate/o1.done",
     "cmd": guard("runs/locate/o1.done", f"python scripts/o1_test.py --ckpt {CK} --out runs/o1/{N}")},
    {"name": "loc_report", "conda": "augur", "done": "runs/locate/report.txt", "after": ["loc_s2", "loc_o1"],
     "cmd": "mkdir -p runs/locate && python scripts/locate_tt.py --report > runs/locate/report.txt"},
]
for j in jobs:
    print(json.dumps(j))
