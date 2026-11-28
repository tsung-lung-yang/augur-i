"""Insert jobs into a queue file (the runner re-reads the file before every job, so inserted jobs
run in file order without stopping anything).

Usage
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl new_jobs.jsonl            # append
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl new_jobs.jsonl --after NAME
Refuses duplicate names and 'after' dependencies that would not be earlier in the file.
Inserting before a job that has already started or finished has no effect on it.
"""
import argparse
import json
import shutil
import time

p = argparse.ArgumentParser()
p.add_argument("queue")
p.add_argument("new")
p.add_argument("--after", default=None, help="insert right after this job (default: append)")
args = p.parse_args()

old = [json.loads(line) for line in open(args.queue) if line.strip()]
new = [json.loads(line) for line in open(args.new) if line.strip()]
names = [j["name"] for j in old]
dup = [j["name"] for j in new if j["name"] in names]
assert not dup, f"already in the queue: {dup}"
if args.after:
    assert args.after in names, f"no job {args.after}"
    i = names.index(args.after) + 1
    merged = old[:i] + new + old[i:]
else:
    merged = old + new
ns = [j["name"] for j in merged]
assert len(ns) == len(set(ns)), "duplicate names among the new jobs"
for j in merged:
    for a in j.get("after", []):
        assert a in ns[:ns.index(j["name"])], f"{j['name']}: 'after' job {a} is not earlier in the queue"
shutil.copy(args.queue, args.queue + time.strftime(".bak_%m%d_%H%M%S"))
tmp = args.queue + ".tmp"
with open(tmp, "w") as f:
    for j in merged:
        f.write(json.dumps(j) + "\n")
import os  # noqa: E402

os.replace(tmp, args.queue)
print(f"{args.queue}: {len(old)} -> {len(merged)} jobs" + (f" (inserted after {args.after})" if args.after else " (appended)"))
for j in new:
    print(f"  + {j['name']}")
