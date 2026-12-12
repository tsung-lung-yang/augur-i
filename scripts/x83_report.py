"""LOG-083 registered analysis: held-out confirmation of d1_gate (rep-v1) -> stdout.  python scripts/x83_report.py
Can be run at any time (reads files only); seeds still running read "missing".
(CONF-D1) seeds 1, 2, 3 on held-out: Plus mean - T0 held-out mean >= +3 and each seed >= +1 -> confirmed (LOG-079).
Seed 0 was seen before selection and is shown, not counted. Diagnosis (registered, descriptive): per-seed offline
dependency off/own and gate value (d1_gate s0 learned to switch the imagination off: dependency 0.999)."""
import csv
import os

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]


def plus(f):
    if not os.path.exists(f):
        return None
    by = {}
    for r in csv.DictReader(open(f)):
        if r["success"] != "error" and r["category"] in PLUS:
            by.setdefault(r["category"], []).append(int(r["success"]))
    return 100 * sum(sum(v) / len(v) for v in by.values()) / len(by)


def dep(name):
    f = f"runs/o1/{name}/o1.csv"
    if not os.path.exists(f):
        return None
    m = {}
    for r in csv.DictReader(open(f)):
        m.setdefault(r["cond"], []).append(float(r["mse"]))
    return (sum(m["off"]) / len(m["off"])) / (sum(m["own"]) / len(m["own"]))


def gate(name):
    p = f"runs/train/pilot2/{name}/checkpoints/030000/pretrained_model/augur.safetensors"
    try:
        from safetensors.numpy import load_file

        d = load_file(p)
        g = [float(v.reshape(-1)[0]) for k, v in d.items() if k.split(".")[-1] == "gate"]
        return g[0] if g else None
    except Exception:  # noqa: BLE001
        return None


def f(x, p="+.1f"):
    return "missing" if x is None else format(x, p)


t0 = [plus(f"runs/eval/main/t0_s{s}/plus/results.csv") for s in (0, 1, 2)]
t0 = [x for x in t0 if x is not None]
T0 = sum(t0) / len(t0)
print(f"T0 held-out mean {T0:.1f} ({len(t0)} seeds)")
gains = {}
for s in (0, 1, 2, 3):
    n = f"d1_gate_t3tt_s{s}"
    v = plus(f"runs/eval/main/{n}/plus/results.csv")
    gains[s] = None if v is None else v - T0
    print(f"  seed {s}{' (seen before selection, not counted)' if s == 0 else ''}: held-out {f(v, '.1f')}, "
          f"vs T0 {f(gains[s])}; dependency off/own {f(dep(n), '.3f')}; gate {f(gate(n), '+.4f')}")
g = [gains[s] for s in (1, 2, 3)]
if all(x is not None for x in g):
    m = sum(g) / 3
    ok = m >= 3 and min(g) >= 1
    print(f"(CONF-D1) seeds 1-3 mean {m:+.1f}, min {min(g):+.1f}; registered mean >= +3 and each >= +1 -> "
          f"{'CONFIRMED' if ok else 'NOT confirmed'}")
else:
    print(f"(CONF-D1) not judged yet: {sum(x is None for x in g)} of seeds 1-3 missing")
