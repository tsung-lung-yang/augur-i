"""Per-step ceiling (LOG-066): the direction-B model on 44 dev episodes (every 10th row of each suite, offset 4),
3 probe calls x 4 candidates = 12 runs of eval_plan.py with AUGUR_LOOKAHEAD=ceil:4. Finished runs are kept, a partial
run is moved aside. Writes runs/r1/ceil/done.txt when all 12 runs exist (exit 1 otherwise, so the runner retries);
not run at all if the ceil smoke test failed."""
import os
import subprocess
import sys
import time
from pathlib import Path

from r1_common import CALLS, CK_B, EVAL_ENV, R1, SMOKE, line_has

OUT = R1 / "ceil"
OUT.mkdir(parents=True, exist_ok=True)
if not line_has(SMOKE, "(smoke-ceil)", "ok"):
    (OUT / "done.txt").write_text("not-run (the ceil smoke test did not pass)\n")
    print((OUT / "done.txt").read_text(), end="")
    sys.exit(0)
n_ok = 0
for c in CALLS:
    for k in range(4):
        o = OUT / f"c{c}_k{k}" / "plus"
        if (o / "results.csv").exists():
            n_ok += 1
            continue
        if o.exists():
            o.rename(str(o) + time.strftime(".partial_%m%d_%H%M%S"))
        env = dict(os.environ, **EVAL_ENV, AUGUR_LOOKAHEAD="ceil:4", AUGUR_CEIL_CALL=str(c), AUGUR_CEIL_K=str(k))
        print(f"[{time.strftime('%m-%d %H:%M')}] ceiling: call {c}, candidate {k}", flush=True)
        rc = subprocess.run([sys.executable, "scripts/eval_plan.py", "--policy", CK_B, "--phase", "pilot", "--every", "10",
                             "--offset", "4", "--batch", "11", "--out", str(o)], env=env).returncode
        n_ok += rc == 0 and (o / "results.csv").exists()
print(f"ceiling runs complete: {n_ok}/{4 * len(CALLS)}", flush=True)
if n_ok == 4 * len(CALLS):
    (OUT / "done.txt").write_text(f"ok {n_ok} runs\n")
    sys.exit(0)
sys.exit(1)
