"""Take jobs out of a queue file and keep their definitions in a side file (LOG-040).
The runner re-reads the queue before every job, so a deferred job simply does not run. To bring one
back later: python scripts/queue_insert.py <queue> <side file lines you want> [--after NAME].

  python scripts/queue_defer.py runs/queue/pilot2/pilot2.jsonl --to runs/queue/pilot2/deferred.jsonl NAME [NAME ...]
  python scripts/queue_defer.py runs/queue/pilot2/pilot2.jsonl --list      # pending jobs, in order
Refuses a job that has finished, and any job another remaining job needs ('after').
"""
import argparse
import json
import os
import shutil
import time

p = argparse.ArgumentParser()
p.add_argument("queue")
p.add_argument("names", nargs="*")
p.add_argument("--to", default=None)
p.add_argument("--list", action="store_true")
args = p.parse_args()
jobs = [json.loads(line) for line in open(args.queue) if line.strip()]
if args.list:
    k = 0
    for j in jobs:
        if not os.path.exists(j["done"]):
            k += 1
            print(f"{k:3d}  {j['name']}")
    print(f"{k} pending of {len(jobs)}")
    raise SystemExit(0)
assert args.to and args.names, "give --to FILE and at least one NAME"
by = {j["name"]: j for j in jobs}
for n in args.names:
    assert n in by, f"no job {n}"
    assert not os.path.exists(by[n]["done"]), f"{n} has finished"
keep = [j for j in jobs if j["name"] not in args.names]
for j in keep:
    need = [a for a in j.get("after", []) if a in args.names]
    assert not need, f"{j['name']} needs {need}; defer it too or keep them"
shutil.copy(args.queue, args.queue + time.strftime(".bak_%m%d_%H%M%S"))
with open(args.to, "a") as f:
    for n in args.names:
        f.write(json.dumps(by[n]) + "\n")
tmp = args.queue + ".tmp"
with open(tmp, "w") as f:
    for j in keep:
        f.write(json.dumps(j) + "\n")
os.replace(tmp, args.queue)
print(f"{args.queue}: {len(jobs)} -> {len(keep)} jobs; deferred to {args.to}:")
for n in args.names:
    print(f"  - {n}")
