#!/bin/bash
# Restart the queue runner at the next job boundary, so that a new scripts/run_queue.py (which
# re-reads the queue file before every job) takes over. Only a few seconds of the job that starts
# at that moment are lost; that job is restarted with its attempt count reset.
# The autopilot watchdog is stopped just before the switch and started again after it.
# Run from the (augur) conda shell in the repo, in the background (it waits for the current job):
#   nohup bash scripts/restart_runner.sh runs/queue/pilot2/pilot2.jsonl > runs/queue/pilot2/restart.log 2>&1 &
set -u
Q=${1:?usage: restart_runner.sh <queue.jsonl>}
cd "$(dirname "$0")/.." || exit 1
QDIR=$(dirname "$Q")
LOG="$QDIR/runner.log"
[ -f "$QDIR/runner.lock" ] || { echo "no runner.lock in $QDIR: is the runner running?"; exit 1; }
n0=$(grep -c '\] start ' "$LOG")
cur=$(grep '\] start ' "$LOG" | tail -1 | sed 's/.*\] start //; s/ (attempt.*//')
echo "[$(date +%H:%M)] waiting for the current job ($cur) to finish; checking every 20 s..."
while [ "$(grep -c '\] start ' "$LOG")" -le "$n0" ]; do sleep 20; done
next=$(grep '\] start ' "$LOG" | tail -1 | sed 's/.*\] start //; s/ (attempt.*//')
# keep the watchdog from starting a runner of its own in the few seconds without one
bash scripts/autopilot.sh stop || true
pid=$(cat "$QDIR/runner.lock")
pg=$(cat "$QDIR/child.pgid" 2>/dev/null || true)
echo "[$(date +%H:%M)] $cur finished; stopping the old runner (pid $pid) and the job it just started ($next)"
kill -TERM "$pid" 2>/dev/null
sleep 2
if [ -n "$pg" ]; then
  kill -TERM -- "-$pg" 2>/dev/null; sleep 15; kill -KILL -- "-$pg" 2>/dev/null
fi
rm -f "$QDIR/runner.lock" "$QDIR/child.pgid"
python - "$QDIR/attempts.json" "$next" <<'EOF'
import json, sys
f, name = sys.argv[1], sys.argv[2]
a = json.load(open(f))
a.pop(name, None)
json.dump(a, open(f, "w"), indent=1)
print(f"attempt count of {name} reset")
EOF
setsid nohup python scripts/run_queue.py "$Q" --keep_going >> "$LOG" 2>&1 < /dev/null &
sleep 20
bash scripts/autopilot.sh start "$Q" > /dev/null 2>&1 && echo "[$(date +%H:%M)] watchdog restarted" \
  || echo "[$(date +%H:%M)] WARNING: watchdog not restarted; run: bash scripts/autopilot.sh start $Q"
echo "[$(date +%H:%M)] new runner pid $(cat "$QDIR/runner.lock" 2>/dev/null); tail of runner.log:"
tail -4 "$LOG"
