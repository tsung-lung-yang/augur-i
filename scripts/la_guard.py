"""Run a command only if it starts before a deadline; always exit 0 and write a marker (LOG-041).

  python scripts/la_guard.py --until "2026-12-03 18:00" --marker runs/eval/la/NAME.done -- CMD ...
  --skip-if FILE PREFIX TEXT (LOG-046): not run if a line of FILE starting with PREFIX contains TEXT.
  --run-if FILE PREFIX TEXT (LOG-059): run only if a line of FILE starting with PREFIX contains TEXT (a missing
  FILE means not run).
Marker text: "ok", "failed rc=<n>" or "not-run (started after <deadline>)". The queue moves on in
every case, so a failed exploratory job never blocks the jobs registered for the freeze.
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--until", required=True)
p.add_argument("--marker", required=True)
p.add_argument("--skip-if", nargs=3, metavar=("FILE", "PREFIX", "TEXT"))
p.add_argument("--run-if", nargs=3, metavar=("FILE", "PREFIX", "TEXT"))
p.add_argument("cmd", nargs=argparse.REMAINDER)
a = p.parse_args()
cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
m = Path(a.marker)
m.parent.mkdir(parents=True, exist_ok=True)
if datetime.now() >= datetime.strptime(a.until, "%Y-%m-%d %H:%M"):
    m.write_text(f"not-run (started after {a.until})\n")
    print(m.read_text(), end="")
    sys.exit(0)
if a.skip_if:
    f, pre, text = a.skip_if
    lines = Path(f).read_text().splitlines() if Path(f).exists() else []
    if any(l.startswith(pre) and text in l for l in lines):
        m.write_text(f"not-run ({f}: {pre} ... {text})\n")
        print(m.read_text(), end="")
        sys.exit(0)
if a.run_if:
    f, pre, text = a.run_if
    lines = Path(f).read_text().splitlines() if Path(f).exists() else []
    if not any(l.startswith(pre) and text in l for l in lines):
        m.write_text(f"not-run ({f}: no line {pre} ... {text})\n")
        print(m.read_text(), end="")
        sys.exit(0)
t0 = time.time()
rc = subprocess.run(cmd).returncode
m.write_text("ok\n" if rc == 0 else f"failed rc={rc}\n")
print(f"{m}: {m.read_text().strip()} after {(time.time() - t0) / 3600:.2f} h", flush=True)
sys.exit(0)
