"""How many LIBERO-Plus variants are still unused, per (task, axis) cell, by split? (LOG-008:
every remedy version after round 1 is evaluated on a fresh pool of variants.) Prints only.

Usage: python scripts/variant_pool.py
"""
import collections
import csv

idx = list(csv.DictReader(open("env/libero_plus_index.csv")))
plan = list(csv.DictReader(open("env/eval_plan_plus.csv")))
used = collections.defaultdict(set)
for r in plan:
    used[(r["suite"], r["orig_task"], r["category"])].add(r["task_ids_index"])
tot = collections.defaultdict(set)
split = {}
for r in idx:
    tot[(r["suite"], r["orig_task"], r["category"])].add(r["task_ids_index"])
    split[(r["suite"], r["orig_task"])] = r["split"]
for sp in sorted(set(split.values())):
    cells = [k for k in tot if split[(k[0], k[1])] == sp]
    un = sorted(len(tot[k] - used[k]) for k in cells)
    per_axis = collections.defaultdict(list)
    for k in cells:
        per_axis[k[2]].append(len(tot[k] - used[k]))
    print(f"{sp}: {len(cells)} cells; unused variants total {sum(un)}, per cell min {un[0]}, "
          f"median {un[len(un) // 2]}, max {un[-1]}; cells with 0 unused: {sum(1 for x in un if x == 0)}")
    for a, v in sorted(per_axis.items()):
        print(f"    {a:24s} total {sum(v):5d}  min {min(v):3d}  cells with >= 3 unused: {sum(1 for x in v if x >= 3)}/{len(v)}")
