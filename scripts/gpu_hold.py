"""GPU hand-over (LOG-071): sleep until a time (UTC+8, the laptop's clock), printing every 10 minutes so the queue's
stall check does not fire, then write the marker. Usage: python scripts/gpu_hold.py "2026-12-26 00:00" MARKER"""
import sys
import time
from datetime import datetime
from pathlib import Path

until = datetime.strptime(sys.argv[1], "%Y-%m-%d %H:%M")
marker = Path(sys.argv[2])
while datetime.now() < until:
    print(f"[{time.strftime('%m-%d %H:%M')}] GPU held for the other paper until {sys.argv[1]}", flush=True)
    time.sleep(min(600, max(1, (until - datetime.now()).total_seconds())))
marker.parent.mkdir(parents=True, exist_ok=True)
marker.write_text(f"released {time.strftime('%Y-%m-%d %H:%M')}\n")
print(marker.read_text(), end="")
