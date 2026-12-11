"""LOG-075: why a dev gain does or does not appear on the held-out split. Four registered checks, from existing results
(plus one held-out re-run of T0 seed 0 with the current code). Writes to stdout.
Gain = success - T0 mean of the same list (Plus mean = mean of the 7 axis rates)."""
import csv
import os

import numpy as np

P = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions", "Objects Layout",
     "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
DEV = {"t0": ("pilot", "t0_s{}", [0, 1, 2]), "t3_tr": ("pilot", "t3_tr_s{}", [0]), "t3_tt": ("pilot", "t3_tt_s{}", [0]),
       "m_invar": ("pilot2", "m_invar_t3tr_s{}", [0, 1, 2, 3]), "d1_gate": ("pilot2", "d1_gate_t3tt_s{}", [0, 1])}
HO = {"t0": [0, 1, 2], "t3_tr": [0, 1, 2], "t3_tt": [0, 1, 2], "m_invar": [0, 1], "d1_gate": [0, 1]}
HO_NAME = {"t0": "t0_s{}", "t3_tr": "t3_tr_s{}", "t3_tt": "t3_tt_s{}", "m_invar": "m_invar_t3tr_s{}", "d1_gate": "d1_gate_t3tt_s{}"}


def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in P}


def plus(d):
    return float(np.mean([100 * np.mean([v for k, v in d.items() if k[2] == c]) for c in P]))


def axis(d):
    return np.array([100 * np.mean([v for k, v in d.items() if k[2] == c]) for c in P])


def runs(m, which):
    if which == "dev":
        sub, pat, seeds = DEV[m]
        ps = [f"runs/eval/{sub}/{pat.format(s)}/plus/results.csv" for s in seeds]
    else:
        ps = [f"runs/eval/main/{HO_NAME[m].format(s)}/plus/results.csv" for s in HO[m]]
    ds = [load(p) for p in ps]
    if which == "ho" and m in ("m_invar", "d1_gate"):  # LOG-078: seed 1 deferred; use the seeds that exist
        ds = [d for d in ds if d is not None]
        return ds or None
    return None if any(d is None for d in ds) else ds


out = []
base = {w: runs("t0", w) for w in ("dev", "ho")}
sd = {w: float(np.std([plus(d) for d in base[w]], ddof=1)) for w in base}
t0m = {w: float(np.mean([plus(d) for d in base[w]])) for w in base}
t0ax = {w: np.mean([axis(d) for d in base[w]], 0) for w in base}
print(f"T0: dev {t0m['dev']:.1f} (seed SD {sd['dev']:.2f}), held-out {t0m['ho']:.1f} (seed SD {sd['ho']:.2f})")
for m in ("t3_tr", "t3_tt", "m_invar", "d1_gate"):
    dv, ho = runs(m, "dev"), runs(m, "ho")
    if dv is None or ho is None:
        print(f"== {m}: not complete")
        continue
    gd = float(np.mean([plus(d) for d in dv])) - t0m["dev"]
    gh = float(np.mean([plus(d) for d in ho])) - t0m["ho"]
    print(f"== {m}: dev gain {gd:+.1f} ({len(dv)} seeds); held-out gain {gh:+.1f} ({len(ho)} seeds)")
    # (DX-1) noise: is the drop within what seed-to-seed variation predicts?
    v = sd["dev"] ** 2 * (1 / len(dv) + 1 / 3) + sd["ho"] ** 2 * (1 / len(ho) + 1 / 3)
    z = (gd - gh) / np.sqrt(v)
    print(f"  (DX-1) drop {gd - gh:+.1f}, SD {np.sqrt(v):.1f}, z {z:+.2f}; within the 90% band (|z| <= 1.645) -> "
          f"{'noise explains it' if abs(z) <= 1.645 else 'more than noise'}")
    # (DX-2) lists: do the gains sit on the same axes?
    ad = np.mean([axis(d) for d in dv], 0) - t0ax["dev"]
    ah = np.mean([axis(d) for d in ho], 0) - t0ax["ho"]
    rk = lambda x: np.argsort(np.argsort(x))  # noqa: E731
    rho = float(np.corrcoef(rk(ad), rk(ah))[0, 1])
    print(f"  (DX-2) per-axis gain, dev / held-out: " + "; ".join(f"{c.split()[0][:6]} {a:+.0f}/{b:+.0f}" for c, a, b in zip(P, ad, ah)))
    print(f"         T0 axis rate, dev / held-out: " + "; ".join(f"{c.split()[0][:6]} {a:.0f}/{b:.0f}" for c, a, b in zip(P, t0ax['dev'], t0ax['ho'])))
    print(f"  (DX-2) Spearman of the per-axis gains {rho:+.2f}: " +
          ("same axes, smaller on held-out" if rho >= 0.5 else "different axes (the lists differ where it matters)" if rho < 0 else "weak relation"))
    # (DX-3) consistency within dev: two fixed halves (task_ids_index parity)
    halves = []
    for par in (0, 1):
        g = [plus({k: v for k, v in d.items() if int(k[3]) % 2 == par}) for d in dv]
        t = [plus({k: v for k, v in d.items() if int(k[3]) % 2 == par}) for d in base["dev"]]
        halves.append(float(np.mean(g) - np.mean(t)))
    conc = (max(halves) >= 3 and min(halves) <= 0)
    print(f"  (DX-3) dev gain in the two halves {halves[0]:+.1f}, {halves[1]:+.1f}: " +
          ("concentrated in one half (sign of fitting the dev episodes)" if conc else "consistent across halves"))
# (DX-4) evaluation code: T0 seed 2 on held-out re-run with the current code (LOG-077: only seed 2's checkpoint is kept)
a, b = load("runs/eval/main/t0_s2/plus/results.csv"), load("runs/eval/main_rerun/t0_s2/plus/results.csv")
if a is None or b is None:
    print("(DX-4) not complete")
else:
    k = sorted(set(a) & set(b))
    agree = 100 * np.mean([a[i] == b[i] for i in k])
    ok = abs(plus(b) - plus(a)) <= 3 and agree >= 90
    print(f"(DX-4) T0 s2 held-out: original {plus(a):.1f}, re-run {plus(b):.1f}; same outcome on {agree:.1f}% of {len(k)} episodes; "
          f"|diff| <= 3 and agreement >= 90% -> {'code stable' if ok else 'the evaluation code changed the result'}")
