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
    """True if a line starts with prefix and text occurs AFTER the prefix. LOG-070 fix: the text used to be searched in
    the whole line, so "(smoke-x) FAILED" matched "ok" (inside "smoke") and a failed smoke test did not block its jobs."""
    p = Path(path)
    return p.exists() and any(l.startswith(prefix) and text in l[len(prefix):] for l in p.read_text().splitlines())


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

    if not line_has(CHOICE, "(R1-DESIGNS)", "run: yes"):  # LOG-070: was "the direction-B gate does not pass"
        return False, "round-1 designs not enabled (R1-DESIGNS)"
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


# ---- LOG-070: direction B passes its gate -> seed-1 confirmation, then R1-R4 (LOG-022), then the designs if needed
BGATE_N1 = "runs/eval/bgate/n1/plus/results.csv"
BGATE_SEL = "runs/eval/bgate/sel/plus/results.csv"
RDIR = R1 / "r"
R_RUNS = {  # name: (lookahead env, batch) on the direction-B model (seed 0, the gate model)
    "med": ({"AUGUR_LOOKAHEAD": "med:4"}, 10),
    "h1": ({"AUGUR_LOOKAHEAD": "prog:4", "AUGUR_LA_H": "1"}, 10),
    "n2": ({"AUGUR_LOOKAHEAD": "prog:2"}, 10),
    "n8": ({"AUGUR_LOOKAHEAD": "prog:8"}, 5),
}


def b_gate_state():
    """(known, passes) of the direction-B gate report."""
    bg = "runs/eval/bgate/report.txt"
    known = line_has(bg, "(B-gate)", "pass")
    return known, known and line_has(bg, "(B-gate)", "passes") and not line_has(bg, "(B-gate)", "does not pass")


def rate(path):
    d = load(path)
    return (100.0 * sum(d.values()) / len(d), d) if d else (None, None)


def diff(sel_p, n1_p):
    """success(sel) - success(n1) in points over the shared dev-list episodes, or None."""
    a, b = load(n1_p), load(sel_p)
    if not a or not b:
        return None
    k = sorted(set(a) & set(b))
    return 100.0 * (sum(b[i] for i in k) - sum(a[i] for i in k)) / len(k) if k else None


def b1_confirmed():
    """True / False for the seed-1 gate (sel - n1 >= +3), None if not complete."""
    d = diff("runs/r1/b1/sel/plus/results.csv", "runs/r1/b1/n1/plus/results.csv")
    return None if d is None else d >= 3


def r_checks():
    """LOG-070 operational R1-R4 (claims of LOG-022 Section 2-5) on the direction-B gate model. Returns (dict, lines);
    dict has R1..R4 and NAME, each True / False / None (None = not complete)."""
    s1, a = rate(BGATE_N1)
    s4, b = rate(BGATE_SEL)
    s2, _ = rate(str(RDIR / "n2/plus/results.csv"))
    s8, _ = rate(str(RDIR / "n8/plus/results.csv"))
    out, L = {}, []
    if None in (s1, s2, s4, s8):
        out["R1"] = None
        L.append("(R1) not complete")
    else:
        ok = s8 - s1 >= 3 and s2 >= s1 - 2 and s4 >= s2 - 2 and s8 >= s4 - 2
        out["R1"] = ok
        L.append(f"(R1) N = 1, 2, 4, 8: {s1:.1f}, {s2:.1f}, {s4:.1f}, {s8:.1f}; N8 - N1 {s8 - s1:+.1f} >= +3 and no step "
                 f"down by more than 2: {'holds' if ok else 'not shown'}")
    if a and b:
        k = sorted(set(a) & set(b))
        hard = [i for i in k if i[0].startswith(("libero_10", "libero_goal"))]
        easy = [i for i in k if i[0].startswith(("libero_object", "libero_spatial"))]
        if hard and easy:
            g = lambda ks: 100.0 * sum(b[i] - a[i] for i in ks) / len(ks)  # noqa: E731
            gh, ge = g(hard), g(easy)
            out["R2"] = gh > ge
            L.append(f"(R2) gain on LIBERO-10 + goal {gh:+.1f} ({len(hard)} episodes) vs object + spatial {ge:+.1f} "
                     f"({len(easy)}): {'holds' if gh > ge else 'not shown'}")
        else:
            out["R2"] = None
            L.append("(R2) not computable (a suite group is missing from the dev list)")
    else:
        out["R2"] = None
        L.append("(R2) not complete")
    d3 = diff(BGATE_SEL, str(RDIR / "h1/plus/results.csv"))
    out["R3"] = None if d3 is None else d3 >= 3
    L.append("(R3) not complete" if d3 is None else
             f"(R3) 1 s lookahead - one-step (0.1 s) lookahead {d3:+.1f} >= +3: {'holds' if d3 >= 3 else 'not shown'}")
    d_rand = diff(BGATE_SEL, BGATE_N1)
    d_med = diff(BGATE_SEL, str(RDIR / "med/plus/results.csv"))
    if d_rand is None or d_med is None:
        out["R4"] = None
        L.append("(R4) not complete")
    else:
        ok = d_rand >= 3 and d_med >= 3
        out["R4"] = ok
        L.append(f"(R4) selection - random choice (= n1) {d_rand:+.1f}; selection - medoid (likelihood stand-in) "
                 f"{d_med:+.1f}; both >= +3: {'holds' if ok else 'not shown'}")
    r = out
    if r["R1"] is None or r["R4"] is None or (r["R2"] is None and r["R3"] is None):
        name = None
    else:
        name = bool(r["R1"] and r["R4"] and (r["R2"] or r["R3"]))
    out["NAME"] = name
    L.append("(R-NAME) " + ("not complete" if name is None else
                            "test-time reasoning (R1, R4 and R2 or R3 hold)" if name else "test-time verification"))
    return out, L
