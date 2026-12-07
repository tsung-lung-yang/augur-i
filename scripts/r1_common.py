"""Shared paths and helpers of the round-1 jobs (LOG-066)."""
import csv
import os
from pathlib import Path

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
CK_B = "runs/train/pilot2/b_prog_t3tt_s0/checkpoints/030000/pretrained_model"
CK_B1 = "runs/train/pilot2/b_prog_t3tt_s1/checkpoints/030000/pretrained_model"
CK_T3 = "runs/train/pilot/t3_tt_s0/checkpoints/030000/pretrained_model"  # T3-TT s0 (the W1 / S4 model)
EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}
R1 = Path("runs/r1")
CHOICE = R1 / "choice.txt"
SMOKE = R1 / "smoke.txt"
HEADROOM = 11.1  # LOG-065: T2-TT s0 pass@2 - pass@1 on the full dev list (seen 2026-12-07, before this log)
CALLS = [4, 12, 24]  # probe calls of the ceiling: 2 s, 6 s and 12 s into the episode (one call every 5 steps)


def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in PLUS}


def line_has(path, prefix, text):
    p = Path(path)
    return p.exists() and any(l.startswith(prefix) and text in l for l in p.read_text().splitlines())


def line_value(path, prefix):
    p = Path(path)
    if not p.exists():
        return None
    for l in p.read_text().splitlines():
        if l.startswith(prefix):
            return l[len(prefix):].strip()
    return None
