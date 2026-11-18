#!/usr/bin/env bash
# Autopilot for an unattended queue (LOG-007): keeps scripts/run_queue.py alive.
#
#   bash scripts/autopilot.sh start runs/queue/stage1.jsonl   # from the (augur) shell, once
#   bash scripts/autopilot.sh report                          # what happened while you were away
#   bash scripts/autopilot.sh stop                            # stop the watchdog (the queue keeps running)
#   bash scripts/autopilot.sh loop                            # the watchdog itself (Windows Task Scheduler
#                                                             # starts this at logon; safe to start twice)
#
# Every CHECK_MIN minutes the watchdog checks that the runner is alive. If it is not and the queue has
# not finished, it kills any job left over from the dead runner and restarts the runner with
# --keep_going (retries, stuck-job detection, skipping jobs whose prerequisites failed: see
# run_queue.py). At most MAX_RESTARTS restarts per 24 h, so a runner that cannot start does not loop.
# Everything it does is logged to <queue_dir>/autopilot.log.
set -u
CONF="$HOME/augur/autopilot.conf"
LOCK="$HOME/augur/autopilot.lock"
PIDF="$HOME/augur/autopilot.pid"
CHECK_MIN=${CHECK_MIN:-10}
MAX_RESTARTS=${MAX_RESTARTS:-6}
CHECK_SEC=${CHECK_SEC:-$((CHECK_MIN * 60))}

die() { echo "autopilot: $*" >&2; exit 1; }
now() { date '+%m-%d %H:%M'; }

load_conf() {
  [ -f "$CONF" ] || die "no $CONF; run 'bash scripts/autopilot.sh start <queue>' first"
  # shellcheck disable=SC1090
  source "$CONF"
  QDIR=$(dirname "$REPO/$QUEUE")
  ALOG="$QDIR/autopilot.log"
}

say() { echo "[$(now)] $*" | tee -a "$ALOG"; }

runner_alive() {
  local pid
  [ -f "$QDIR/runner.lock" ] || return 1
  pid=$(cat "$QDIR/runner.lock" 2>/dev/null)
  [ -n "$pid" ] && [ -d "/proc/$pid" ] && grep -aq run_queue "/proc/$pid/cmdline" 2>/dev/null
}

start_runner() {
  (
    cd "$REPO" || exit 1
    # shellcheck disable=SC1090
    source "$CONDA_SH" && conda activate "$RUNNER_ENV" || exit 1
    setsid nohup python scripts/run_queue.py "$QUEUE" --keep_going $RUNNER_ARGS \
      >> "$QDIR/runner.log" 2>&1 < /dev/null &
  )
}

check() {
  if [ -f "$QDIR/finished" ]; then
    say "queue finished: $(cat "$QDIR/finished")"
    return 2
  fi
  if runner_alive; then
    return 0
  fi
  # restart budget: restarts in the last 24 h
  local since n pg
  since=$(date -d '24 hours ago' +%s)
  n=$(awk -v s="$since" '$1=="RESTART" && $2>=s' "$QDIR/autopilot.restarts" 2>/dev/null | wc -l)
  if [ "$n" -ge "$MAX_RESTARTS" ]; then
    say "runner is down and $n restarts in the last 24 h: giving up until a person looks (report shows why)"
    return 3
  fi
  if [ -f "$QDIR/child.pgid" ]; then
    pg=$(cat "$QDIR/child.pgid")
    if [ -n "$pg" ] && kill -0 -- "-$pg" 2>/dev/null; then
      say "killing job process group $pg left by the dead runner"
      kill -TERM -- "-$pg" 2>/dev/null; sleep "${KILL_WAIT:-30}"; kill -KILL -- "-$pg" 2>/dev/null
    fi
    rm -f "$QDIR/child.pgid"
  fi
  rm -f "$QDIR/runner.lock"
  echo "RESTART $(date +%s)" >> "$QDIR/autopilot.restarts"
  say "runner not running: (re)starting it (start $((n + 1)) of at most $MAX_RESTARTS in 24 h)"
  start_runner
  sleep 20
  runner_alive && say "runner is up (pid $(cat "$QDIR/runner.lock"))" || say "runner did not come up; see $QDIR/runner.log"
  return 0
}

cmd=${1:-}
case "$cmd" in
  start)
    q=${2:-}; [ -n "$q" ] || die "usage: start <queue.jsonl>"
    REPO=$(cd "$(dirname "$0")/.." && pwd)
    [ -f "$REPO/$q" ] || die "no queue file $REPO/$q"
    [ -n "${CONDA_EXE:-}" ] || die "run this from the (augur) conda shell"
    CONDA_SH="$(cd "$(dirname "$CONDA_EXE")/.." && pwd)/etc/profile.d/conda.sh"
    [ -f "$CONDA_SH" ] || die "cannot find $CONDA_SH"
    mkdir -p "$HOME/augur"
    cat > "$CONF" <<EOF
REPO="$REPO"
QUEUE="$q"
CONDA_SH="$CONDA_SH"
RUNNER_ENV="augur"
RUNNER_ARGS="${RUNNER_ARGS:-}"
EOF
    load_conf
    say "autopilot configured for $QUEUE"
    setsid nohup bash "$REPO/scripts/autopilot.sh" loop > "$QDIR/autopilot.out" 2>&1 < /dev/null &
    sleep 25
    load_conf
    runner_alive && echo "runner pid $(cat "$QDIR/runner.lock"); watchdog pid $(cat "$PIDF" 2>/dev/null)" \
      || echo "runner not up yet; check: tail $QDIR/runner.log"
    ;;
  loop)
    load_conf
    exec 9> "$LOCK"
    flock -n 9 || { echo "[$(now)] watchdog already running"; exit 0; }
    echo $$ > "$PIDF"
    say "watchdog started (pid $$, every $CHECK_MIN min)"
    while true; do
      load_conf  # a new 'start' may have pointed the watchdog at another queue
      check; rc=$?
      [ "$rc" -eq 2 ] && { say "watchdog exits: nothing left to do"; rm -f "$PIDF"; exit 0; }
      sleep "$CHECK_SEC"
    done
    ;;
  stop)
    load_conf
    if [ -f "$PIDF" ] && kill "$(cat "$PIDF")" 2>/dev/null; then
      say "watchdog stopped by hand (the runner keeps going)"; rm -f "$PIDF"
    else
      echo "watchdog not running"
    fi
    ;;
  report)
    load_conf
    echo "=== $(now)  queue $QUEUE"
    if [ -f "$QDIR/finished" ]; then echo "--- queue FINISHED: $(cat "$QDIR/finished")"
    elif runner_alive; then echo "--- runner running (pid $(cat "$QDIR/runner.lock"))"
    else echo "--- runner NOT running"; fi
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "--- watchdog running (pid $(cat "$PIDF"))"
    else echo "--- watchdog NOT running"; fi
    total=$(grep -c . "$REPO/$QUEUE")
    ndone=$(awk -F, '{sub(/\r$/,"")} NR>1 && $5 ~ /^ok/ {print $1}' "$QDIR/status.csv" 2>/dev/null | sort -u | wc -l)
    echo "--- jobs ok: $ndone of $total"
    echo "--- problems (failed attempts, stalls, skips):"
    awk -F, '{sub(/\r$/,"")} NR>1 && $5 !~ /^ok$/' "$QDIR/status.csv" 2>/dev/null | sed 's/^/    /' | tail -n 20
    echo "--- watchdog log (last 15):"
    tail -n 15 "$ALOG" 2>/dev/null | sed 's/^/    /'
    echo "--- runner (last 6):"
    tail -n 6 "$QDIR/runner.log" 2>/dev/null | sed 's/^/    /'
    cur=$(grep -o 'start [A-Za-z0-9_]*' "$QDIR/runner.log" 2>/dev/null | tail -n 1 | cut -d' ' -f2)
    if [ -n "$cur" ] && [ -f "$QDIR/logs/$cur.log" ]; then
      echo "--- current job $cur, last output:"
      tail -c 400 "$QDIR/logs/$cur.log" | tr '\r' '\n' | grep -v '^\s*$' | tail -n 2 | cut -c1-160 | sed 's/^/    /'
    fi
    echo "--- processes:"
    ps -eo pid,etime,pcpu,args | grep -E '[t]rain_augur|[e]val_plan|[p]retrain_foresight|[d]ino_cache|[e]val_dev_vanilla|[r]un_queue' \
      | cut -c1-130 | sed 's/^/    /'
    command -v nvidia-smi > /dev/null && echo "--- GPU (util, memory, temp): $(nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader)"
    echo "--- RAM free $(free -g | awk '/Mem:/{print $7}') GB; disk free $(df -h "$REPO" | awk 'NR==2{print $4}')"
    ;;
  *)
    sed -n '2,9p' "$0"; exit 1 ;;
esac
