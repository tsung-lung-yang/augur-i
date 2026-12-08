"""Round-1 smoke tests (LOG-066, LOG-067), about 30 minutes: each new use on 2 episodes. Writes runs/r1/smoke.txt, one
line per use: "(smoke-ceil) ok", "(smoke-d3) ok", "(smoke-bd3) ok", "(smoke-d4) ok", "(smoke-d1c) ok",
"(smoke-d2) ok" (LOG-069), "(smoke-r) ok" (LOG-070) or FAILED.
A failed use is skipped by its round-1 jobs; the queue moves on. Always exits 0."""
import glob
import os
import subprocess
import sys
import time

import numpy as np

from r1_common import CK_B, CK_T3, EVAL_ENV, R1, SMOKE

# name: (policy, env, extra eval_plan args, log dir name, key that must be in the first log)
TESTS = {
    "ceil": (CK_B, {"AUGUR_LOOKAHEAD": "ceil:4", "AUGUR_CEIL_CALL": "2", "AUGUR_CEIL_K": "0"}, [], "plog", "rich"),
    "d3": (CK_B, {"AUGUR_LOOKAHEAD": "prog:2", "AUGUR_LA_H": "30"}, [], "plog", "prog"),
    "bd3": (CK_B, {"AUGUR_LOOKAHEAD": "bdir3:2", "AUGUR_BDIR3_THETA": "0.35"}, [], "plog", "trig"),
    "d4": (CK_T3, {"AUGUR_LOOKAHEAD": "d4:1", "AUGUR_D4_THETA": "0.0"}, ["--n_action_steps", "1"], "plog", "trig"),
    "d1c": (CK_B, {"AUGUR_FS_SAVE_TGT": "1", "AUGUR_FS_SAVE_RICH": "1"}, ["--fs_log"], "fslog", "rich"),
    "d2": (CK_B, {"AUGUR_LOOKAHEAD": "prog:2", "AUGUR_RICH_HEAD": str(R1 / "smoke" / "d2_head.safetensors")}, [], "plog", "prog"),
    "r": (CK_B, {"AUGUR_LOOKAHEAD": "prog:8", "AUGUR_LA_H": "1"}, [], "plog", "prog"),  # LOG-070 (R1 N = 8, R3 H = 1)
}
R1.mkdir(parents=True, exist_ok=True)
(R1 / "smoke").mkdir(parents=True, exist_ok=True)
import torch  # noqa: E402  (LOG-069: a random head of the right shape for the d2 smoke test; d = 960)
from safetensors.torch import save_file  # noqa: E402

torch.manual_seed(0)
_h = torch.nn.Sequential(torch.nn.Linear(16 * 960, 256), torch.nn.GELU(), torch.nn.Linear(256, 1))
save_file({k: v.contiguous() for k, v in _h.state_dict().items()}, str(R1 / "smoke" / "d2_head.safetensors"))
lines = []
for name, (pol, sw, extra, logdir, key) in TESTS.items():
    o = R1 / "smoke" / name
    if o.exists():
        o.rename(str(o) + time.strftime(".old_%m%d_%H%M%S"))
    env = dict(os.environ, **EVAL_ENV, **sw)
    env.pop("AUGUR_LOOKAHEAD", None) if "AUGUR_LOOKAHEAD" not in sw else None
    cmd = [sys.executable, "scripts/eval_plan.py", "--policy", pol, "--phase", "pilot", "--every", "10", "--offset", "2",
           "--batch", "11", "--suites", "libero_spatial", "--limit", "2", "--out", str(o / "plus"), *extra]
    print(f"[{time.strftime('%m-%d %H:%M')}] smoke {name}: {' '.join(f'{k}={v}' for k, v in sw.items())} {' '.join(extra)}", flush=True)
    rc = subprocess.run(cmd, env=env).returncode
    logs = sorted(glob.glob(f"{o}/plus/*/{logdir}/c*.npz"))
    ok = rc == 0 and os.path.exists(f"{o}/plus/results.csv") and len(logs) > 0
    if ok:
        z = np.load(logs[0])
        ok = key in z.files
        if ok and name == "ceil":
            ok = z["prog"].shape[-2:] == (4, 3)
    lines.append(f"(smoke-{name}) {'ok' if ok else f'FAILED rc={rc} (see {o}/plus/libero_spatial/lerobot.log)'}")
    print(lines[-1], flush=True)
SMOKE.write_text("\n".join(lines) + "\n")
