"""Jobs of the confirmation on fresh episodes (LOG-051).

  python scripts/make_confirm_jobs.py > runs/queue/pilot2/confirm_jobs.jsonl
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl runs/queue/pilot2/confirm_jobs.jsonl --after la2_report

la_cf_decide (CPU) applies the registered choice and run rules. la_cf_n1 and la_cf_sel (GPU, about
2-3 h together) start only before 2026-12-05 05:00, so that they end before the freeze; if the run rule
is not met they end at once. la_cf_report (CPU) writes runs/eval/la2/confirm/report.txt.
"""
import json

C = "runs/eval/la2/confirm"
UNTIL = "2026-12-05 05:00"


def guarded(name, which):
    return {"name": name, "conda": "augur-plus", "done": f"{C}/{which}.done",
            "cmd": f'python scripts/la_guard.py --until "{UNTIL}" --marker {C}/{which}.done -- '
                   f"python scripts/la_confirm.py --exec {which}"}


jobs = [
    {"name": "la_cf_decide", "conda": "augur", "done": f"{C}/choice.json", "after": ["la2_report"],
     "cmd": f"mkdir -p {C} && python scripts/la_confirm.py --decide > {C}/decide.txt"},
    {**guarded("la_cf_n1", "n1"), "after": ["la_cf_decide"]},
    {**guarded("la_cf_sel", "sel"), "after": ["la_cf_n1"]},
    {"name": "la_cf_report", "conda": "augur", "done": f"{C}/report.txt", "after": ["la_cf_n1", "la_cf_sel"],
     "cmd": f"python scripts/la_confirm.py --report > {C}/report.txt"},
]
for j in jobs:
    print(json.dumps(j))
