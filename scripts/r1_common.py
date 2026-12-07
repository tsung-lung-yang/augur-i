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


def d2_indicated(use_d1=True):
    """LOG-068 rule (automated in LOG-069): the direction-B gate does not pass, G_step >= +3, S3 does not hold, and the
    S6 prediction is < +3 at 1, 2 and 3 s for the D1 head (use_d1 and runs/r1/d1/spec.txt exists) or else the
    direction-B head. Returns (bool, reason)."""
    import json
    import re

    bg = "runs/eval/bgate/report.txt"
    if not line_has(bg, "(B-gate)", "pass") or (line_has(bg, "(B-gate)", "passes") and not line_has(bg, "(B-gate)", "does not pass")):
        return False, "direction-B gate passes or unknown"
    try:
        c = json.load(open(R1 / "ceiling.json"))
    except (OSError, ValueError):
        return False, "no ceiling"
    if not c.get("complete"):
        return False, "ceiling not complete"
    if c["G_step"] < 3:
        return False, f"G_step {c['G_step']:+.1f} < +3"
    sb = "runs/spec/b_report.txt"
    if line_has(sb, "(S3a)", "holds") and not line_has(sb, "(S3b)", "not shown"):
        return False, "S3 holds"
    preds, src = [], "direction-B head"
    d1 = R1 / "d1" / "spec.txt"
    if use_d1 and d1.exists():
        preds = [float(m) for m in re.findall(r"D1 head at \d s: .*predicted gate gain ([+-][\d.]+|nan)", d1.read_text())]
        src = "D1 head"
    if not preds:
        preds, src = [c[f"S6_prog{h}"]["pred"] for h in (1, 2, 3)], "direction-B head"
    if any(p >= 3 for p in preds):
        return False, f"S6 of the {src} reaches +3 at some horizon"
    return True, f"G_step {c['G_step']:+.1f}; S3 not shown; S6 of the {src}: {', '.join(f'{p:+.1f}' for p in preds)}"
