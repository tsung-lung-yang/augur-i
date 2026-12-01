"""S4: does the appearance-induced shift of the imagination hurt the actions through the expert's
sensitive directions? (LOG-028; links S2 and S3)

Same validation rows, fixed action noise, views and view seeds as S2 (1,024 rows; colour jitter,
RandConv, Gaussian pixel noise sd 0.03). For each row and view, dz = z(view) - z(clean), where z is
the model's own imagination. The top-10 principal components V10 are those of the clean z over all
rows (as in S3). dz is split into
  top   = projection of dz onto V10
  rest  = dz - top
and, always with the CLEAN images, the imagination is replaced by
  clean   z(clean)                (the model's own output)
  z_only  z(clean) + dz           (= S2's z_only)
  top     z(clean) + top
  rest    z(clean) + rest
Measure: action MSE (normalised; full chunk, first 5 steps). Per view, the harm of a condition is
its mean MSE minus that of clean; harms and energies are POOLED over the three views (LOG-027 2-2).

  python scripts/s4_projection.py --ckpt <TT pretrained_model> --out runs/s4/<name>
  python scripts/s4_projection.py --report
Registered predictions (LOG-028; T2-TT and T3-TT, seeds 0 and 1; each holds if it holds in at
least 3 of these 4 models):
  (S4-a) H_top >= H_rest        the 10-dimensional top part hurts at least as much as all the rest
  (S4-b) (H_top / E_top) >= 3 x (H_rest / E_rest)   harm per unit squared shift, top vs rest
where H = pooled harm and E = pooled mean squared norm of the part.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--ckpt")
p.add_argument("--out")
p.add_argument("--n", type=int, default=1024)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seed", type=int, default=20261128)
p.add_argument("--k", type=int, default=10)
p.add_argument("--report", action="store_true")
p.add_argument("--basis", choices=["pca", "jac"], default="pca",
               help="jac (LOG-032): top-k right singular vectors of the action Jacobian d a / d z (the sensitive subspace S_k of LOG-029)")
p.add_argument("--dir", default="runs/s4", help="report directory (runs/s4k for --basis jac)")
p.add_argument("--jac_rows", type=int, default=256)
p.add_argument("--jac_batch", type=int, default=8)
p.add_argument("--probes", type=int, default=4)
p.add_argument("--cache", default="~/augur/data/foresight_cache")
# LOG-040 (path B direction check): store S_k and calibrate the shift size; registered S4/S4k runs leave these off
p.add_argument("--save_basis", default=None, help="write the basis rows (k x D) to this .npy")
p.add_argument("--calib", action="store_true", help="choose the size of a random unit shift inside the basis that raises "
               "the offline action MSE by --calib_target (writes calib.json next to --save_basis)")
p.add_argument("--calib_target", type=float, default=0.05)
p.add_argument("--calib_rows", type=int, default=256)
p.add_argument("--basis_only", action="store_true", help="stop after the basis (and calibration); no views, no pass 2")
args = p.parse_args()
VIEWS = ["jitter", "randconv", "noise"]
CONDS = ["clean", "z_only", "top", "rest"]
MODELS = ("t2_tt_s0", "t3_tt_s0", "t2_tt_s1", "t3_tt_s1")


def pooled(rows, erows):
    """Pooled harms and energies over the views; returns a dict (also used by the test)."""
    H = {c: 0.0 for c in CONDS[1:]}
    E = {"top": 0.0, "rest": 0.0}
    per = {}
    for v in VIEWS:
        m = {c: np.mean([float(r["mse"]) for r in rows if r["view"] == v and r["cond"] == c]) for c in CONDS}
        e = {k: np.mean([float(r[k]) for r in erows if r["view"] == v]) for k in ("e_top", "e_rest")}
        per[v] = (m, e)
        for c in CONDS[1:]:
            H[c] += m[c] - m["clean"]
        E["top"] += e["e_top"]
        E["rest"] += e["e_rest"]
    eff_top = H["top"] / E["top"] if E["top"] > 0 else float("nan")
    eff_rest = H["rest"] / E["rest"] if E["rest"] > 0 else float("nan")
    if H["rest"] <= 0 < H["top"]:
        ratio = float("inf")
    elif eff_rest > 0:
        ratio = eff_top / eff_rest
    else:
        ratio = float("nan")
    return {"H": H, "E": E, "per": per, "energy_share_top": E["top"] / (E["top"] + E["rest"]) if E["top"] + E["rest"] > 0 else float("nan"),
            "harm_share_top": H["top"] / H["z_only"] if H["z_only"] > 0 else float("nan"),
            "harm_share_rest": H["rest"] / H["z_only"] if H["z_only"] > 0 else float("nan"),
            "ratio": ratio, "a": bool(H["top"] >= H["rest"]), "b": bool(ratio >= 3)}


TAG = "S4k" if args.dir.rstrip("/").endswith("s4k") else "S4"


def report():
    res = {}
    for f in sorted(Path(args.dir).glob("*/s4.csv")):
        name = f.parent.name
        rows = list(csv.DictReader(open(f)))
        erows = list(csv.DictReader(open(f.parent / "energy.csv")))
        r = pooled(rows, erows)
        print(f"\n=== {name}")
        print(f"  {'view':9s}" + "".join(f"{c:>10s}" for c in CONDS) + "    E_top    E_rest")
        for v in VIEWS:
            m, e = r["per"][v]
            print(f"  {v:9s}" + "".join(f"{m[c]:10.4f}" for c in CONDS) + f"  {e['e_top']:.5f}  {e['e_rest']:.5f}")
        H = r["H"]
        print(f"  pooled harm: z_only {H['z_only']:+.4f}  top {H['top']:+.4f}  rest {H['rest']:+.4f}")
        print(f"  share of the z_only harm: top {100 * r['harm_share_top']:.1f}%, rest {100 * r['harm_share_rest']:.1f}%; "
              f"share of the squared shift in the top {args.k}: {100 * r['energy_share_top']:.1f}%")
        print(f"  harm per unit squared shift, top / rest: {r['ratio']:.1f}")
        bj = json.load(open(f.parent / "basis.json")) if (f.parent / "basis.json").exists() else {}
        if bj.get("basis") == "jac":
            print(f"  basis {bj['basis']}: overlap with the top-{args.k} principal components {bj.get('overlap_pca', float('nan')):.2f} "
                  f"(1 = same subspace, {args.k}/D = chance)")
        res[name] = {k: (v if not isinstance(v, float) or np.isfinite(v) else str(v)) for k, v in r.items() if k != "per"}
    print()
    na = nb = n = 0
    for t in MODELS:
        if t in res:
            n += 1
            na += res[t]["a"]
            nb += res[t]["b"]
            print(f"({TAG}-a) {t}: top {res[t]['H']['top']:+.4f} vs rest {res[t]['H']['rest']:+.4f} -> {'holds' if res[t]['a'] else 'not shown'}")
            print(f"({TAG}-b) {t}: ratio {res[t]['ratio']} -> {'holds' if res[t]['b'] else 'not shown'}")
    if n:
        print(f"\n({TAG}-a) {na}/{n} models -> {'holds' if n == 4 and na >= 3 else ('not shown' if n == 4 else 'incomplete')}")
        print(f"({TAG}-b) {nb}/{n} models -> {'holds' if n == 4 and nb >= 3 else ('not shown' if n == 4 else 'incomplete')}")
    os.makedirs(args.dir, exist_ok=True)
    json.dump(res, open(f"{args.dir}/summary.json", "w"), indent=1, default=str)


if args.report:
    report()
    sys.exit(0)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import augur_foresight as AF  # noqa: E402
import offline_common as O  # noqa: E402
import train_augur as TA  # noqa: E402

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
C = os.path.expanduser(args.cache)
ds = O.dataset()
pol, fs, pre = O.load(args.ckpt, ds)
assert fs is not None and fs.mode == "tt", "S4 needs a TT checkpoint"
valid = np.load(f"{C}/libero_valid.npy")
rows, _ = O.demo_rows(ds, args.n, args.seed, valid=valid)
rows = rows[np.random.default_rng(args.seed + 1).permutation(len(rows))]  # same rows and order as S2
s_of = O.suite_of_task()
print(f"S4 {fs.target}-tt: {len(rows)} rows, views {VIEWS}, top {args.k} components", flush=True)


def view_images(x, v, vi, b0):  # identical to s2_paths.py
    torch.manual_seed(1000 + 100 * vi + b0)
    if v == "jitter":
        return TA._jitter(x, TA.INVAR_JITTER).clamp(0, 1)
    if v == "randconv":
        return TA._randconv(x).clamp(0, 1)
    g = torch.Generator().manual_seed(2000 + 100 * vi + b0)
    return (x + 0.03 * torch.randn(x.shape, generator=g)).clamp(0, 1)


def split(dz, V):
    """dz (n, ...) and orthonormal rows V (k, D): returns (top, rest) with the shape of dz."""
    f = dz.reshape(dz.shape[0], -1)
    top = (f @ V.T) @ V
    return top.view_as(dz), (f - top).view_as(dz)


starts = list(range(0, len(rows), args.batch))
Zc, DZ = [], {v: [] for v in VIEWS}
for b0 in starts:  # pass 1: own imagination for the clean images and for each view
    rb = rows[b0: b0 + args.batch]
    raw = O.raw_items(ds, rb)
    noise = O.fixed_noise(pol, rb)
    store = {}

    def capture(key):
        def h(z, images):
            store[key] = z.detach().float().clone()
            return z
        return h

    AF.ZHAT_HOOK = capture("clean")
    O.actions(pol, O.make_batch(pre, raw), noise)
    for vi, v in enumerate(VIEWS if not args.basis_only else []):
        rv = dict(raw)
        rv[O.CAM] = view_images(raw[O.CAM], v, vi, b0)
        rv[O.CAM2] = view_images(raw[O.CAM2], v, vi, b0 + 1)
        AF.ZHAT_HOOK = capture(v)
        O.actions(pol, O.make_batch(pre, rv), noise)
    AF.ZHAT_HOOK = None
    Zc.append(store["clean"].cpu())
    for v in (VIEWS if not args.basis_only else []):
        DZ[v].append((store[v] - store["clean"]).cpu())
    if (b0 // args.batch) % 8 == 0:
        print(f"  pass 1 {b0 + len(rb)}/{len(rows)}", flush=True)

Zf = torch.cat([z.reshape(z.shape[0], -1) for z in Zc])
_, S, Vh = torch.linalg.svd(Zf - Zf.mean(0, keepdim=True), full_matrices=False)
V = Vh[: args.k].contiguous()
print(f"PCA done: D = {Zf.shape[1]}, top-{args.k} variance share {float((S[:args.k] ** 2).sum() / (S ** 2).sum()):.3f}", flush=True)
basis = {"basis": args.basis, "D": int(Zf.shape[1])}
if args.basis == "jac":
    # S_k (LOG-029): for random probes r, g = d(a . r)/dz = J^T r; E[g g^T] = J^T J summed over rows, so the
    # top right singular vectors of the stacked g estimate those of the stacked Jacobians.
    for prm in pol.parameters():
        prm.requires_grad_(False)
    G, gen = [], torch.Generator(device=O.dev).manual_seed(args.seed + 7)
    jr = rows[: args.jac_rows]
    for j0 in range(0, len(jr), args.jac_batch):
        rb = jr[j0: j0 + args.jac_batch]
        raw = O.raw_items(ds, rb)
        noise = O.fixed_noise(pol, rb)
        y = O.make_batch(pre, raw)
        bi, off = divmod(j0, args.batch)
        zc = Zc[bi][off: off + len(rb)].to(O.dev)
        for _ in range(args.probes):
            z = zc.clone().float().requires_grad_(True)
            AF.ZHAT_HOOK = lambda zz, im, z=z: z.to(zz.dtype)
            with torch.enable_grad():
                images, img_masks, lt, lm, state = O.model_inputs(pol, y)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=O.dev == "cuda"):
                    a = pol.model.sample_actions(images, img_masks, lt, lm, state, noise=noise.clone())
                a = a[..., :7].float()
                r = torch.randn(a.shape, generator=gen, device=a.device)
                try:
                    (a * r).sum().backward()
                except RuntimeError as err:  # no graph to z_hat, or out of memory
                    AF.ZHAT_HOOK = None
                    (out / "done").write_text(f"jac-unavailable: {str(err)[:200]}\n")
                    print(f"S4k: backward failed ({str(err)[:200]}); skipped", flush=True)
                    sys.exit(0)
            AF.ZHAT_HOOK = None
            g = z.grad
            if g is None or not torch.isfinite(g).all() or float(g.abs().sum()) == 0:
                (out / "done").write_text("jac-unavailable: no usable gradient of the actions w.r.t. z_hat\n")
                print("S4k: no usable gradient (None, zero or non-finite); skipped", flush=True)
                sys.exit(0)
            G.append(g.reshape(len(rb), -1).detach().cpu())
        if (j0 // args.jac_batch) % 8 == 0:
            print(f"  jacobian probes {j0 + len(rb)}/{len(jr)}", flush=True)
    Gm = torch.cat(G)
    _, Sg, Vg = torch.linalg.svd(Gm, full_matrices=False)
    Vj = Vg[: args.k].contiguous()
    basis["overlap_pca"] = float((Vj @ V.T).pow(2).sum() / args.k)
    basis["jac_top_share"] = float((Sg[: args.k] ** 2).sum() / (Sg ** 2).sum())
    print(f"S_k done: {len(Gm)} probe gradients; overlap with PCA top-{args.k} {basis['overlap_pca']:.3f}; "
          f"top-{args.k} share of J^T J {basis['jac_top_share']:.3f}", flush=True)
    V = Vj
json.dump(basis, open(out / "basis.json", "w"), indent=1)
Vd = V.to(O.dev)
if args.save_basis:  # LOG-040
    np.save(args.save_basis, V.float().cpu().numpy())
    print(f"basis ({basis['basis']}, {tuple(V.shape)}) saved to {args.save_basis}", flush=True)
if args.calib:  # LOG-040: size of a random unit shift inside span(V) that raises the offline action MSE by the target
    gen = torch.Generator(device=O.dev).manual_seed(20261205)
    rms = float(Zf.norm(dim=1).mean())
    grid, res = [0.001 * 2 ** i for i in range(12)], []  # 0.001 ... 2.048 x the mean norm of z
    cb = [b for b in starts if b < args.calib_rows]
    base_m, shift_m = 0.0, {c: 0.0 for c in grid}
    for bi, b0 in enumerate(cb):
        rb = rows[b0: b0 + args.batch]
        raw = O.raw_items(ds, rb)
        noise = O.fixed_noise(pol, rb)
        y = O.make_batch(pre, raw)
        zc = Zc[bi].to(O.dev)
        AF.ZHAT_HOOK = lambda zz, im: zc.to(zz.dtype)
        base_m += float(np.sum(O.action_mse(O.actions(pol, y, noise), y)))
        g = torch.randn((zc.shape[0], Vd.shape[0]), generator=gen, device=O.dev)
        u = g @ Vd.float()
        u = (u / u.norm(dim=1, keepdim=True).clamp_min(1e-12)).reshape(zc.shape)
        for c in grid:
            zp = zc.float() + c * rms * u
            AF.ZHAT_HOOK = lambda zz, im, zp=zp: zp.to(zz.dtype)
            shift_m[c] += float(np.sum(O.action_mse(O.actions(pol, y, noise), y)))
        AF.ZHAT_HOOK = None
    res = [(c, shift_m[c] / base_m - 1) for c in grid]
    c_star = None  # log-log interpolation between the bracketing grid points (the increase is ~quadratic in size)
    for k, (c1, r1) in enumerate(res):
        if r1 >= args.calib_target:
            if k == 0 or res[k - 1][1] <= 0:
                c_star = c1 * (args.calib_target / r1) ** 0.5
            else:
                c0, r0 = res[k - 1]
                c_star = float(np.exp(np.log(c0) + (np.log(args.calib_target) - np.log(r0)) * (np.log(c1) - np.log(c0)) / (np.log(r1) - np.log(r0))))
            break
    cal = {"target": args.calib_target, "rms_norm_z": rms, "grid": [[c, r] for c, r in res],
           "c": c_star if c_star is not None else grid[-1], "reached": c_star is not None}
    cal["size"] = cal["c"] * rms
    cpath = Path(args.save_basis).with_name("calib.json") if args.save_basis else out / "calib.json"
    json.dump(cal, open(cpath, "w"), indent=1)
    print("calibration: " + ", ".join(f"{c:g} x rms -> {100 * r:+.1f}%" for c, r in res)
          + f"; size {cal['size']:.4f} ({cal['c']:.3f} x rms {rms:.4f}){'' if cal['reached'] else ' (target NOT reached: largest size)'}",
          flush=True)
if args.basis_only:
    (out / "done").write_text("ok (basis only)\n")
    print("done (basis only)", flush=True)
    sys.exit(0)

f = open(out / "s4.csv", "w", newline="")
w = csv.writer(f)
w.writerow(["row", "suite", "view", "cond", "mse", "mse5"])
fe = open(out / "energy.csv", "w", newline="")
we = csv.writer(fe)
we.writerow(["row", "view", "e_top", "e_rest"])
for bi, b0 in enumerate(starts):  # pass 2: clean images, imagination replaced
    rb = rows[b0: b0 + args.batch]
    raw = O.raw_items(ds, rb)
    noise = O.fixed_noise(pol, rb)
    y = O.make_batch(pre, raw)
    zc = Zc[bi].to(O.dev)

    def run(zp):
        AF.ZHAT_HOOK = lambda zz, im: zp.to(zz.dtype)
        a = O.actions(pol, y, noise)
        AF.ZHAT_HOOK = None
        return O.action_mse(a, y), O.action_mse(a, y, first=5)

    base = run(zc)
    for v in VIEWS:
        dz = DZ[v][bi].to(O.dev)
        top, rest = split(dz, Vd)
        et = (top.reshape(top.shape[0], -1) ** 2).sum(1).cpu().numpy()
        er = (rest.reshape(rest.shape[0], -1) ** 2).sum(1).cpu().numpy()
        res = {"clean": base, "z_only": run(zc + dz), "top": run(zc + top), "rest": run(zc + rest)}
        for i, r in enumerate(rb):
            su = s_of.get(raw["task"][i].strip().lower(), "unknown")
            for c in CONDS:
                w.writerow([int(r), su, v, c, f"{res[c][0][i]:.6f}", f"{res[c][1][i]:.6f}"])
            we.writerow([int(r), v, f"{et[i]:.8f}", f"{er[i]:.8f}"])
    f.flush()
    fe.flush()
    if bi % 8 == 0:
        print(f"  pass 2 batch {bi + 1}/{len(starts)}", flush=True)
f.close()
fe.close()
(out / "done").write_text("ok\n")
print("done", flush=True)
