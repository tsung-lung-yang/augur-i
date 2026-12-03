"""Where the test-time harm sits once the imagination is appearance-invariant (LOG-050, L1-L3).

L1 (GPU, s2_paths.py on m_invarrc_t3tt_s0): action harm of the three appearance views, split into the
   path through the imagination (z_only - clean) and the total (full - clean); against T3-TT s0.
L2 (GPU, o1_test.py on m_invarrc_t3tt_s0): how much the true future lowers the action error relative
   to the model's own imagination; against T3-TT s0.
L3 (CPU, runs/e1): E1-k within pretraining groups (models demeaned within their group).

  python scripts/locate_tt.py --report      # CPU, reads runs/s2, runs/o1, runs/e1; writes nothing
Registered predictions (LOG-050 Section 3):
  (L1-a) imagination-path harm, mean over the 3 views, >= 30% lower than T3-TT s0's
  (L1-b) total harm, mean over the 3 views, < 30% lower than T3-TT s0's
  (L2)   relative gain of the true future, (own - true) / own, >= 0.8 x T3-TT s0's
  (L3)   within groups, rho(asens, appear) - rho(fsens, appear) < 0 (90% bootstrap printed)
"""
import argparse
import csv
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--report", action="store_true")
args = p.parse_args()
VIEWS = ["jitter", "randconv", "noise"]
NEW, REF = "m_invarrc_t3tt_s0", "t3_tt_s0"
CONDS = ["t0", "t2_tr", "t2_tt", "t3_tr", "t3_tt", "t3_r", "t5_tr", "t5_tt"]
PRETRAIN = {"t0": "-", "t2_tr": "t2_hr", "t2_tt": "t2_hr", "t3_tr": "t3_hr", "t3_tt": "t3_hr", "t3_r": "t3_r",
            "t5_tr": "t5_hr", "t5_tt": "t5_hr"}
PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
APPEAR = ["Camera Viewpoints", "Light Conditions", "Background Textures", "Sensor Noise"]


def s2(name):
    f = f"runs/s2/{name}/s2.csv"
    if not os.path.exists(f):
        return None
    rows = list(csv.DictReader(open(f)))
    out = {}
    for v in VIEWS:
        m = {c: np.mean([float(r["mse"]) for r in rows if r["view"] == v and r["cond"] == c])
             for c in ("clean", "full", "z_only", "img_only")}
        out[v] = {"total": m["full"] - m["clean"], "imag": m["z_only"] - m["clean"],
                  "direct": m["img_only"] - m["clean"], "clean": m["clean"]}
    return out


def o1(name):
    f = f"runs/o1/{name}/o1.csv"
    if not os.path.exists(f):
        return None
    rows = list(csv.DictReader(open(f)))
    m = {c: np.mean([float(r["mse"]) for r in rows if r["cond"] == c]) for c in ("own", "true", "shuffled", "off")
         if any(r["cond"] == c for r in rows)}
    fe = np.mean([float(r["fs_err"]) for r in rows if r["cond"] == "own"])
    return {**m, "rel": (m["own"] - m["true"]) / m["own"], "fs_err": fe}


def drop(new, ref):
    return 1 - new / ref if ref > 0 else float("nan")


def l1():
    a, b = s2(NEW), s2(REF)
    print("=== L1: action harm of the appearance views (action MSE vs demonstrations, full chunk)")
    if a is None or b is None:
        print(f"  not run yet ({NEW}: {'ok' if a else 'missing'}, {REF}: {'ok' if b else 'missing'})")
        return
    print(f"  {'view':9s}{'model':20s}{'clean':>9s}{'total':>9s}{'via imag':>10s}{'direct':>9s}")
    for v in VIEWS:
        for n, d in ((REF, b), (NEW, a)):
            x = d[v]
            print(f"  {v:9s}{n:20s}{x['clean']:9.4f}{x['total']:+9.4f}{x['imag']:+10.4f}{x['direct']:+9.4f}")
    mi = {n: np.mean([d[v]["imag"] for v in VIEWS]) for n, d in ((REF, b), (NEW, a))}
    mt = {n: np.mean([d[v]["total"] for v in VIEWS]) for n, d in ((REF, b), (NEW, a))}
    di, dt = drop(mi[NEW], mi[REF]), drop(mt[NEW], mt[REF])
    rc = drop(a["randconv"]["imag"], b["randconv"]["imag"]), drop(a["randconv"]["total"], b["randconv"]["total"])
    print(f"  mean over views: via imagination {mi[REF]:+.4f} -> {mi[NEW]:+.4f} ({100 * di:+.0f}% lower); "
          f"total {mt[REF]:+.4f} -> {mt[NEW]:+.4f} ({100 * dt:+.0f}% lower)")
    print(f"  RandConv only (descriptive): via imagination {100 * rc[0]:+.0f}% lower, total {100 * rc[1]:+.0f}% lower")
    va = "not computable" if np.isnan(di) else ("holds" if di >= 0.30 else "not shown")
    vb = "not computable" if np.isnan(dt) else ("holds" if dt < 0.30 else "not shown")
    print(f"(L1-a) imagination-path harm >= 30% lower: {va}")
    print(f"(L1-b) total harm < 30% lower: {vb}")


def l2():
    a, b = o1(NEW), o1(REF)
    print("\n=== L2: does the true future still help? (action MSE, full chunk)")
    if a is None or b is None:
        print(f"  not run yet ({NEW}: {'ok' if a else 'missing'}, {REF}: {'ok' if b else 'missing'})")
        return
    for n, d in ((REF, b), (NEW, a)):
        print(f"  {n:20s} own {d['own']:.4f}  true {d['true']:.4f}  relative gain {100 * d['rel']:+.1f}%  "
              f"(descriptive: imagination error {d['fs_err']:.4f}, not comparable across models)")
    if b["rel"] <= 0:
        print("(L2) not computable: the true future does not help T3-TT s0")
        return
    r = a["rel"] / b["rel"]
    print(f"(L2) ratio of relative gains {r:.2f} (>= 0.8 predicted): {'holds' if r >= 0.8 else 'not shown'}")


def heldout_appear(name):
    f = f"runs/eval/main/{name}/plus/results.csv"
    if not os.path.exists(f):
        return None
    by = {c: [] for c in PLUS}
    for r in csv.DictReader(open(f)):
        if r["success"] != "error" and r["category"] in by:
            by[r["category"]].append(int(r["success"]))
    return np.mean([100 * np.mean(by[c]) for c in APPEAR if by[c]])


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]


def l3():
    print("\n=== L3: E1-k within pretraining groups (held-out appearance; models demeaned within group)")
    rows = []
    for c in CONDS:
        for s in (0, 1, 2):
            f = f"runs/e1/{c}_s{s}.npz"
            ap = heldout_appear(f"{c}_s{s}")
            if not os.path.exists(f) or ap is None:
                continue
            d = np.load(f)
            rows.append({"g": PRETRAIN[c], "asens": np.mean([d[f"asens_{v}"].mean() for v in VIEWS]),
                         "fsens": np.mean([d[f"fsens_{v}"].mean() for v in VIEWS]), "appear": ap})
    if len(rows) < 8:
        print(f"  too few models ({len(rows)})")
        return
    groups = sorted({r["g"] for r in rows})

    def demeaned(rs):
        out = {k: [] for k in ("asens", "fsens", "appear")}
        for g in groups:
            sub = [r for r in rs if r["g"] == g]
            if len(sub) < 2:
                continue
            for k in out:
                mu = np.mean([r[k] for r in sub])
                out[k] += [r[k] - mu for r in sub]
        return out

    d = demeaned(rows)
    ra, rf = spearman(d["asens"], d["appear"]), spearman(d["fsens"], d["appear"])
    rng = np.random.default_rng(13)
    diff = []
    for _ in range(5000):
        b = []
        for g in groups:  # resample models within each group
            sub = [r for r in rows if r["g"] == g]
            b += [sub[i] for i in rng.integers(0, len(sub), len(sub))]
        db = demeaned(b)
        if np.std(db["appear"]) == 0 or np.std(db["asens"]) == 0 or np.std(db["fsens"]) == 0:
            continue
        diff.append(spearman(db["asens"], db["appear"]) - spearman(db["fsens"], db["appear"]))
    lo, hi = np.nanpercentile(diff, [5, 95])
    print(f"  n {len(d['appear'])} models in {len(groups)} groups: rho asens {ra:+.2f}, rho fsens {rf:+.2f}; "
          f"difference {ra - rf:+.2f} [90% bootstrap {lo:+.2f}, {hi:+.2f}]")
    print(f"(L3) difference < 0: {'holds' if ra - rf < 0 else 'not shown'}; "
          f"interval {'excludes' if hi < 0 else 'includes'} 0 (descriptive)")


if __name__ == "__main__":
    if not args.report:
        raise SystemExit("--report")
    l1()
    l2()
    l3()
