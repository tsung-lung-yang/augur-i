"""Run a queue of jobs one after another, unattended and resumable (LOG-005, LOG-007).

The queue is a JSON-lines file (scripts/make_*_queue.py writes one). Each job:
  name      unique name; log goes to <queue_dir>/logs/<name>.log
  conda     conda env to activate (augur, augur-plus, augur-pro), or null for none
  cmd       shell command, run from the repo root
  env       extra environment variables (dict)
  done      path that exists only when the job finished (e.g. final.pt, results.csv)
  clean     optional path of a partial output to move aside before (re)running
  after     optional list of job names this job needs (used with --keep_going)
  retry_cmd optional command for the last attempt (e.g. an evaluation at a smaller batch)
  stall_h   optional: hours without any new output before the job counts as stuck
A job whose `done` path exists is skipped, so re-running the queue resumes where it stopped.

Failure handling
  default       the queue stops at the first failing job (the pilot behaviour)
  --keep_going  a failing job is retried (--retries, default 2 more attempts); a job that still
                fails is recorded as failed, every job that needs it (`after`, transitively) is
                skipped, and the queue goes on with the rest. Attempts are counted in
                <queue_dir>/attempts.json, so a restarted runner does not retry forever.
  stuck jobs    if neither the job log nor any file under the job's `clean` path has changed for
                stall_h hours (default --stall_h 3), the job's process group is killed and the
                attempt counts as failed.
When the loop ends, <queue_dir>/finished is written (scripts/autopilot.sh stops restarting).
Usage
  python scripts/run_queue.py runs/queue/stage1.jsonl --dry_run
  nohup python scripts/run_queue.py runs/queue/stage1.jsonl --keep_going >> runs/queue/runner.log 2>&1 &
  add --only <prefix> to run a subset, --stop_after <name> to stop after a job,
  --reset <name> ... to give a job fresh attempts after a fix.
"""
import argparse
import csv
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("queue")
p.add_argument("--dry_run", action="store_true")
p.add_argument("--only", default=None)
p.add_argument("--stop_after", default=None)
p.add_argument("--keep_going", action="store_true")
p.add_argument("--retries", type=int, default=2, help="extra attempts per job with --keep_going")
p.add_argument("--stall_h", type=float, default=3.0)
p.add_argument("--poll_s", type=float, default=60.0)
p.add_argument("--reset", nargs="*", default=[], help="clear the attempt count of these jobs (after a fix)")
args = p.parse_args()

repo = Path(__file__).resolve().parent.parent
qfile = Path(args.queue)
qdir = qfile.parent
(qdir / "logs").mkdir(parents=True, exist_ok=True)


def load_jobs():
    js = [json.loads(line) for line in open(qfile) if line.strip()]
    ns = [j["name"] for j in js]
    assert len(ns) == len(set(ns)), "duplicate job names"
    for j in js:
        for a in j.get("after", []):
            assert a in ns[:ns.index(j["name"])], f"{j['name']}: 'after' job {a} is not earlier in the queue"
    return js


jobs = load_jobs()

lock = qdir / "runner.lock"
if not args.dry_run:
    if lock.exists():
        pid = lock.read_text().strip()
        if pid and Path(f"/proc/{pid}").exists():
            sys.exit(f"another runner is active (pid {pid}); remove {lock} if that is wrong")
    lock.write_text(str(os.getpid()))
    (qdir / "finished").unlink(missing_ok=True)

status_f = qdir / "status.csv"
new = not status_f.exists()
status = open(status_f, "a", newline="")
sw = csv.writer(status)
if new:
    sw.writerow(["name", "start", "end", "hours", "rc"])
    status.flush()
att_f = qdir / "attempts.json"
attempts = json.loads(att_f.read_text()) if att_f.exists() else {}
for r in args.reset:
    attempts.pop(r, None)
if args.reset and not args.dry_run:
    att_f.write_text(json.dumps(attempts, indent=1))
child_f = qdir / "child.pgid"


def stamp(t=None):
    return time.strftime("%m-%d %H:%M", time.localtime(t or time.time()))


def latest_mtime(log_path, clean):
    t = log_path.stat().st_mtime if log_path.exists() else 0.0
    if clean:
        c = repo / clean
        if c.is_file():
            t = max(t, c.stat().st_mtime)
        elif c.is_dir():
            n = 0
            for f in c.rglob("*"):
                try:
                    t = max(t, f.stat().st_mtime)
                except OSError:
                    pass
                n += 1
                if n > 20000:
                    break
    return t


def run_attempt(j, line, log_path):
    """Run one attempt; return (rc, stalled)."""
    stall_s = 3600 * float(j.get("stall_h", args.stall_h))
    with open(log_path, "a") as log:
        log.write(f"\n===== {stamp()} {line}\n")
        log.flush()
        proc = subprocess.Popen(["bash", "-c", line], stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        child_f.write_text(str(proc.pid))
        last = time.time()
        while True:
            try:
                rc = proc.wait(timeout=args.poll_s)
                break
            except subprocess.TimeoutExpired:
                pass
            last = max(last, latest_mtime(log_path, j.get("clean")))
            if time.time() - last > stall_s:
                log.write(f"\n===== {stamp()} STALLED: no new output for {stall_s / 3600:.1f} h; killing\n")
                log.flush()
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(proc.pid, sig)
                    except ProcessLookupError:
                        break
                    try:
                        proc.wait(timeout=60)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                child_f.unlink(missing_ok=True)
                return -999, True
    child_f.unlink(missing_ok=True)
    return rc, False


try:
    conda_sh = None
    if not args.dry_run and any(j.get("conda") for j in jobs):
        exe = os.environ.get("CONDA_EXE")
        base = str(Path(exe).resolve().parent.parent) if exe else \
            subprocess.run(["conda", "info", "--base"], capture_output=True, text=True).stdout.strip()
        conda_sh = base + "/etc/profile.d/conda.sh"
        assert Path(conda_sh).exists(), f"cannot find {conda_sh}"
    bad = set()  # failed or skipped in this run
    max_att = 1 + (args.retries if args.keep_going else 0)
    processed = set()

    def next_job():
        """The queue file is re-read before every job, so jobs appended or inserted while the
        runner works are picked up in file order (a dry run lists the file once)."""
        global jobs
        if not args.dry_run:
            jobs = load_jobs()
        for jj in jobs:
            if jj["name"] not in processed:
                return jj
        return None

    stopped = False
    while True:
        j = next_job()
        if j is None:
            break
        name = j["name"]
        processed.add(name)
        if j.get("conda") and conda_sh is None and not args.dry_run:
            exe = os.environ.get("CONDA_EXE")
            base = str(Path(exe).resolve().parent.parent) if exe else \
                subprocess.run(["conda", "info", "--base"], capture_output=True, text=True).stdout.strip()
            conda_sh = base + "/etc/profile.d/conda.sh"
        if args.only and not name.startswith(args.only):
            continue
        done = repo / j["done"]
        if done.exists():
            print(f"[{stamp()}] skip  {name} (done)", flush=True)
            continue
        missing = [a for a in j.get("after", []) if a in bad]
        if missing:
            bad.add(name)
            sw.writerow([name, stamp(), stamp(), "0.00", "skipped:needs " + "+".join(missing)])
            status.flush()
            print(f"[{stamp()}] SKIP  {name} (needs failed {', '.join(missing)})", flush=True)
            continue
        envs = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in j.get("env", {}).items())
        act = f"source {conda_sh} && conda activate {j['conda']} && " if j.get("conda") else ""

        def make_line(cmd):
            return f"{act}cd {shlex.quote(str(repo))} && {envs} {cmd}"

        if args.dry_run:
            dep = f"  after {j['after']}" if j.get("after") else ""
            print(f"[todo] {name}  ({j.get('conda')}){dep}\n       {envs} {j['cmd']}", flush=True)
            continue
        ok = False
        tried = False
        while attempts.get(name, 0) < max_att:
            tried = True
            attempts[name] = attempts.get(name, 0) + 1
            att_f.write_text(json.dumps(attempts, indent=1))
            n = attempts[name]
            last_try = n == max_att and max_att > 1
            cmd = j.get("retry_cmd") if (last_try and j.get("retry_cmd")) else j["cmd"]
            if j.get("clean"):
                c = repo / j["clean"]
                if c.exists():
                    dst = c.with_name(c.name + f".partial_{time.strftime('%m%d_%H%M')}")
                    c.rename(dst)
                    print(f"[{stamp()}] moved partial output {c} -> {dst.name}", flush=True)
            print(f"[{stamp()}] start {name}" + (f" (attempt {n}/{max_att})" if n > 1 else ""), flush=True)
            t0 = time.time()
            rc, stalled = run_attempt(j, make_line(cmd), qdir / "logs" / f"{name}.log")
            hours = (time.time() - t0) / 3600
            ok = rc == 0 and done.exists()
            res = "ok" if ok else ("stalled" if stalled else (rc if rc else "no-output"))
            sw.writerow([name, stamp(t0), stamp(), f"{hours:.2f}", res if n == 1 else f"{res} (attempt {n})"])
            status.flush()
            print(f"[{stamp()}] {'done ' if ok else 'FAIL '} {name} in {hours:.2f} h (rc {rc}"
                  f"{', stalled' if stalled else ''})", flush=True)
            if ok:
                break
        if not ok:
            if not args.keep_going:
                sys.exit(f"stopped: {name} failed; see {qdir / 'logs' / (name + '.log')}")
            bad.add(name)
            print(f"[{stamp()}] GIVE UP {name} after {attempts.get(name, 0)} attempts; "
                  f"jobs that need it will be skipped", flush=True)
            if tried:  # (after a restart, a job given up earlier is not recorded again)
                sw.writerow([name, stamp(), stamp(), "0.00", "failed:gave-up"])
                status.flush()
        if args.stop_after and name == args.stop_after:
            print("stop_after reached", flush=True)
            stopped = True
            break
    if not stopped and not args.dry_run:
        (qdir / "finished").write_text(f"{stamp()} failed/skipped: {sorted(bad)}\n")
    print(f"[{stamp()}] queue finished" + (f"; failed or skipped: {', '.join(sorted(bad))}" if bad else ""),
          flush=True)
finally:
    if not args.dry_run and lock.exists() and lock.read_text().strip() == str(os.getpid()):
        lock.unlink()
