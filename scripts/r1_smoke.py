"""Round-1 smoke tests (LOG-066), about 20 minutes: the three new lookahead uses on 2 episodes of the direction-B
model. Writes runs/r1/smoke.txt, one line per use: "(smoke-ceil) ok", "(smoke-d3) ok", "(smoke-bd3) ok" or FAILED.
A failed use is skipped by its round-1 job; the queue moves on. Always exits 0."""
import glob
import os
import subprocess
import sys
import time

import numpy as np

from r1_common import CK_B, EVAL_ENV, R1, SMOKE

TESTS = {
    "ceil": {"AUGUR_LOOKAHEAD": "ceil:4", "AUGUR_CEIL_CALL": "2", "AUGUR_CEIL_K": "1"},
    "d3": {"AUGUR_LOOKAHEAD": "prog:2", "AUGUR_LA_H": "30"},
    "bd3": {"AUGUR_LOOKAHEAD": "bdir3:2", "AUGUR_BDIR3_THETA": "0.35"},
}
R1.mkdir(parents=True, exist_ok=True)
lines = []
for name, sw in TESTS.items():
    o = R1 / "smoke" / name
    if o.exists():
        o.rename(str(o) + time.strftime(".old_%m%d_%H%M%S"))
    env = dict(os.environ, **EVAL_ENV, **sw)
    cmd = [sys.executable, "scripts/eval_plan.py", "--policy", CK_B, "--phase", "pilot", "--every", "10", "--offset", "2",
           "--batch", "11", "--suites", "libero_spatial", "--limit", "2", "--out", str(o / "plus")]
    print(f"[{time.strftime('%m-%d %H:%M')}] smoke {name}: {' '.join(f'{k}={v}' for k, v in sw.items())}", flush=True)
    rc = subprocess.run(cmd, env=env).returncode
    logs = glob.glob(f"{o}/plus/*/plog/c*.npz")
    ok = rc == 0 and os.path.exists(f"{o}/plus/results.csv") and len(logs) > 0
    if ok and name == "ceil":
        z = np.load(logs[0])
        ok = "prog" in z.files and z["prog"].shape[-2:] == (4, 3)
    if ok and name == "bd3":
        ok = "trig" in np.load(logs[0]).files
    lines.append(f"(smoke-{name}) {'ok' if ok else f'FAILED rc={rc} (see {o}/plus/libero_spatial/lerobot.log)'}")
    print(lines[-1], flush=True)
SMOKE.write_text("\n".join(lines) + "\n")
