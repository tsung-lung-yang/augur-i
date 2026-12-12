"""LOG-080 registered analysis of the two evaluation-only backups -> stdout (the queue writes runs/x80/report.txt).
  python scripts/x80_report.py
Gains are paired with the base model's own dev evaluation (same episodes, same seeds); Plus mean = mean of the
7 axis rates, in points. Verdict lines start with the registered tag."""
import collections
import csv
import glob
import os

import numpy as np

PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
BASE = {"dr": "runs/eval/pilot2/d1_gate_t3tt_s0/plus", "ttt": "runs/eval/pilot2/m_invar_t3tr_s0/plus"}
NAME = {"dr": "detection-then-resample on d1_gate s0", "ttt": "test-time self-adaptation on m_invar s0"}


def rows(d):
    f = f"{d}/results.csv"
    if not os.path.exists(f):
        return None
    return {tuple(r[k] for k in KEY): r for r in csv.DictReader(open(f)) if r["success"] != "error" and r["category"] in PLUS}


def plus(rs, keys):
    by = collections.defaultdict(list)
    for k in keys:
        by[k[2]].append(int(rs[k]["success"]))
    return 100 * np.mean([np.mean(by[c]) for c in PLUS if by[c]]), {c: 100 * np.mean(by[c]) for c in PLUS if by[c]}


def t0_dev():
    v = [rows(f"runs/eval/pilot/t0_s{s}/plus") for s in (0, 1, 2)]
    v = [r for r in v if r]
    return np.mean([plus(r, list(r))[0] for r in v]) if v else float("nan")


def xlog(d):
    """{(suite, chunk): npz} for one run."""
    out = {}
    for f in glob.glob(f"{d}/*/xlog/c*.npz"):
        out[(f.split("/")[-3], int(f.split("/")[-1][1:5]))] = np.load(f)
    return out


def alive(f, n_steps=5):
    """(C, B) bool: the call happened before the episode ended (all True if the log has no done flags)."""
    C, B = f["step"].shape[0], (f["err"] if "err" in f else f["err_a"]).shape[1]
    if "done" not in f:
        return np.ones((C, B), bool)
    dn = f["done"]  # (B, T)
    end = np.where(dn.any(1), dn.argmax(1), dn.shape[1])
    return f["step"][:, None] < end[None, :]


def report(m, t0):
    base, run = rows(BASE[m]), rows(f"runs/x80/{m}/plus")
    print(f"\n== {m}: {NAME[m]}")
    if not base or not run:
        print(f"(X-{m.upper()}) not judged: {'base' if not base else 'run'} results missing")
        return
    keys = sorted(set(base) & set(run))
    pb, ab = plus(base, keys)
    pr, ar = plus(run, keys)
    gain = pr - pb
    print(f"paired episodes {len(keys)}; Plus mean {pr:.1f} vs base {pb:.1f} -> gain {gain:+.1f}; vs T0 dev {t0:.1f}: {pr - t0:+.1f}")
    print("per axis (run - base): " + ", ".join(f"{c.split()[0]} {ar[c] - ab[c]:+.1f}" for c in PLUS if c in ar))
    X = xlog(f"runs/x80/{m}/plus")
    mech, mtext = False, "no mechanism log"
    if m == "dr" and X:
        trig_ep, tr_calls, n_calls = {}, 0, 0
        for k in keys:
            r = run[k]
            f = X.get((k[0], int(r["chunk"])))
            if f is None:
                continue
            s = int(r["slot"])
            a = alive(f)[:, s]
            t = f["trig"][:, s] & a
            tr_calls += int(t.sum())
            n_calls += int(a[2:].sum())
            trig_ep[k] = bool(t.any())
        rate = 100 * tr_calls / max(n_calls, 1)
        m1 = 2 <= rate <= 30
        print(f"(M-DR-1) trigger rate {rate:.1f}% of calls (registered 2-30%) -> {'holds' if m1 else 'not shown'}")
        T_, U_ = [k for k in trig_ep if trig_ep[k]], [k for k in trig_ep if not trig_ep[k]]
        fb_t = 100 * (1 - np.mean([int(base[k]["success"]) for k in T_])) if T_ else float("nan")
        fb_u = 100 * (1 - np.mean([int(base[k]["success"]) for k in U_])) if U_ else float("nan")
        m2 = T_ and U_ and fb_t >= fb_u + 10
        print(f"(M-DR-2) plain-run failure: triggered episodes {fb_t:.1f}% (n={len(T_)}) vs untriggered {fb_u:.1f}% "
              f"(n={len(U_)}); registered >= +10 -> {'holds' if m2 else 'not shown'}")
        agree = 100 * np.mean([base[k]["success"] == run[k]["success"] for k in U_]) if U_ else float("nan")
        print(f"(M-DR-0) untriggered episodes agree with the plain run: {agree:.1f}% (registered >= 90%: code path "
              f"{'stable' if agree >= 90 else 'NOT stable -> gains not interpretable'})")
        if T_:
            g = 100 * (np.mean([int(run[k]["success"]) for k in T_]) - np.mean([int(base[k]["success"]) for k in T_]))
            print(f"triggered episodes only: success {g:+.1f} points vs the plain run (descriptive)")
        mech = bool(m1 and m2 and agree >= 90)
        mtext = "M-DR-0/1/2 hold" if mech else "a mechanism check does not hold"
    if m == "ttt" and X:
        ea, ep = [], []
        for k in keys:
            r = run[k]
            f = X.get((k[0], int(r["chunk"])))
            if f is None:
                continue
            s = int(r["slot"])
            a = alive(f)[:, s].copy()
            a[:6] = False
            ok = a & ~np.isnan(f["err_a"][:, s])
            ea += list(f["err_a"][ok, s])
            ep += list(f["err_p"][ok, s])
        ra = float(np.mean(ea) / np.mean(ep)) if ep else float("nan")
        mech = ra <= 0.97
        print(f"(M-TTT) imagination error from call 6 on: adapted / plain = {ra:.3f} (registered <= 0.97) -> "
              f"{'holds' if mech else 'not shown'}")
        mtext = "M-TTT holds" if mech else "M-TTT does not hold"
    adv = mech and gain >= 3
    print(f"(X-{m.upper()}) gain {gain:+.1f} (registered >= +3) and mechanism ({mtext}) -> "
          f"{'ADVANCES (one more seed: the seed-1 checkpoint)' if adv else 'does not advance'}")


if __name__ == "__main__":
    t0 = t0_dev()
    print(f"LOG-080 report; T0 dev mean {t0:.1f}")
    for m in ("dr", "ttt"):
        report(m, t0)
