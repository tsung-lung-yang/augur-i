"""Longer-horizon per-step ceiling (LOG-071): as r1_ceiling.py (LOG-066), but each candidate is run open loop for
5 s with outcome marks at 1..5 s (AUGUR_CEIL_M=5), on 88 fresh dev episodes (every 5th row of each suite, offset 2;
disjoint from the first ceiling's rows, offset 4 of every 10th). 3 probe calls x 4 candidates = 12 runs.
  python scripts/r1_ceil5.py smoke   2 episodes, call 2, candidate 0; checks that the logs hold 5 marks
                                     -> runs/r1/ceil5_smoke.txt "(smoke-ceil5) ok" or FAILED; always exits 0
  python scripts/r1_ceil5.py         the 12 runs -> runs/r1/ceil5/done.txt (exit 1 while incomplete, so the runner
                                     retries); not run if the smoke test failed."""
import glob
import os
import subprocess
import sys
import time

import numpy as np

from r1_common import CALLS, CK_B, EVAL_ENV, R1, line_has

OUT = R1 / "ceil5"
SM = R1 / "ceil5_smoke.txt"
OUT.mkdir(parents=True, exist_ok=True)
BASE = dict(os.environ, **EVAL_ENV, AUGUR_LOOKAHEAD="ceil:4", AUGUR_CEIL_M="5")


def run(o, call, k, every, offset, extra=()):
    if o.exists():
        o.rename(str(o) + time.strftime(".partial_%m%d_%H%M%S"))
    env = dict(BASE, AUGUR_CEIL_CALL=str(call), AUGUR_CEIL_K=str(k))
    print(f"[{time.strftime('%m-%d %H:%M')}] ceil5: call {call}, candidate {k} -> {o}", flush=True)
    return subprocess.run([sys.executable, "scripts/eval_plan.py", "--policy", CK_B, "--phase", "pilot", "--every",
                           str(every), "--offset", str(offset), "--batch", "11", "--out", str(o), *extra],
                          env=env).returncode


if len(sys.argv) > 1 and sys.argv[1] == "smoke":
    o = R1 / "smoke" / "ceil5" / "plus"
    rc = run(o, 2, 0, 10, 2, ("--suites", "libero_spatial", "--limit", "2"))
    logs = sorted(glob.glob(f"{o}/*/plog/c*.npz"))
    ok = rc == 0 and (o / "results.csv").exists() and len(logs) > 0
    if ok:
        z = np.load(logs[0])
        ok = "tgt" in z.files and z["prog"].shape[-2:] == (4, 5) and z["tgt"].shape[3] == 5
    SM.write_text(f"(smoke-ceil5) {'ok' if ok else f'FAILED rc={rc} (see {o})'}\n")
    print(SM.read_text(), end="")
    sys.exit(0)

if not line_has(SM, "(smoke-ceil5)", "ok"):
    (OUT / "done.txt").write_text("not-run (the ceil5 smoke test did not pass)\n")
    print((OUT / "done.txt").read_text(), end="")
    sys.exit(0)
n_ok = 0
for c in CALLS:
    for k in range(4):
        o = OUT / f"c{c}_k{k}" / "plus"
        if (o / "results.csv").exists():
            n_ok += 1
            continue
        rc = run(o, c, k, 5, 2)
        n_ok += rc == 0 and (o / "results.csv").exists()
print(f"ceil5 runs complete: {n_ok}/{4 * len(CALLS)}", flush=True)
if n_ok == 4 * len(CALLS):
    (OUT / "done.txt").write_text(f"ok {n_ok} runs\n")
    sys.exit(0)
sys.exit(1)
