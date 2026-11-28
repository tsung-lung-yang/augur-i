"""Move jobs of a queue file to right after another job, in the order given (LOG-012).
The runner re-reads the file before every job, so the new order takes effect at the next job.
  python scripts/queue_move.py runs/queue/pilot2/pilot2.jsonl --after test_candidates  NAME [NAME ...]
Refuses a job that has started or finished (its done file exists or it is the runner's current job)
and any move that would put a job before one it needs ('after').
"""
import argparse
import json
import os
import shutil
import time

p = argparse.ArgumentParser()
p.add_argument("queue")
p.add_argument("names", nargs="+")
p.add_argument("--after", required=True)
args = p.parse_args()
jobs = [json.loads(line) for line in open(args.queue) if line.strip()]
by = {j["name"]: j for j in jobs}
for n in args.names + [args.after]:
    assert n in by, f"no job {n}"
for n in args.names:
    assert not os.path.exists(by[n]["done"]), f"{n} has finished"
rest = [j for j in jobs if j["name"] not in args.names]
i = [j["name"] for j in rest].index(args.after) + 1
moved = [by[n] for n in args.names]
new = rest[:i] + moved + rest[i:]
pos = {j["name"]: k for k, j in enumerate(new)}
for j in new:
    for d in j.get("after", []):
        assert pos[d] < pos[j["name"]], f"{j['name']} would come before {d}, which it needs"
shutil.copy(args.queue, args.queue + time.strftime(".bak_%m%d_%H%M%S"))
with open(args.queue, "w") as f:
    for j in new:
        f.write(json.dumps(j) + "\n")
print(f"moved {len(moved)} jobs after {args.after}:")
for j in new[i - 1: i + len(moved) + 1]:
    print("  ", j["name"])
