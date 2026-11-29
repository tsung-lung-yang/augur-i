"""Freed-slot allocation after round 1 (LOG-008 Section 6-3 as amended by Section 9; LOG-009).

A queue job `slot<k>` runs:  python scripts/decide_round1.py --slot k
The first slot to run decides the allocation ONCE from the results available then, and saves it
to runs/pilot2/allocation.json (later slots reuse it; nothing is re-decided). Rule, in order:
  1. every round-1 candidate whose seed-0 dev Plus mean is >= +3 over the mean of the T0 seeds
     -> its seed-1 replication, best first (weight-space candidates only where a seed-1 version
        exists: interpolations; checkpoint averaging and the seed soup have none);
  2. if none: D-line signal = mean luck-corrected excess over T2/T3/T5 x seeds > +2 on held-out AND
     same-target consistency significant in >= half of the pairs -> D-line version 1 (d1_gate);
  3. otherwise the cause-map tests: C5 dose (T3-TR, lambda 0.03), then C6 horizon (T3-TT, 0.5 s).
(Read as an order of priority: whatever the earlier rules leave free goes to the later ones.)
Slot k then trains and evaluates item k of the allocation (dev pilot list, LIBERO-Plus), or writes
"nothing allocated". Its marker runs/pilot2/slots/slot<k>.done is the queue's done file.

  python scripts/decide_round1.py --show      # print what the rule would allocate now (no writes)
  python scripts/decide_round1.py --override 2 c3_langc_t3tr_s0 --log LOG-011
      replace the item of a slot that has not started by a candidate registered in the named log
      (refused for a seed-1 replication, which keeps priority, and for a started or finished slot)
Candidate items (code in train_augur.py, run only after their registration):
  c1_pcgrad_t3tr_s0   T3-TR, AUGUR_PCGRAD=1
  c3_langc_t3tr_s0    T3-TR, AUGUR_LANG_CONTRAST=1.0
  c4_unc_t3tt_s0      T3-TT, AUGUR_UNC=1.0
"""
import argparse
import csv
import itertools
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--slot", type=int)
p.add_argument("--show", action="store_true")
p.add_argument("--override", nargs=2, metavar=("SLOT", "ITEM"))
p.add_argument("--log", default=None, help="the log that registers the override item")
p.add_argument("--cslot", type=int, choices=(1, 2), help="LOG-013 early candidate slot: 1 = seed 0, 2 = seed 1 if seed 0 >= +3")
p.add_argument("--early", metavar="ITEM", help="LOG-017: run a named version now (train + dev eval), marker <tag>")
p.add_argument("--tag", help="marker name under runs/pilot2/cslots for --early")
p.add_argument("--if_pass", metavar="ITEM", help="with --early: run only if ITEM scored >= +3 over the T0 mean")
p.add_argument("--if_s2", nargs=2, metavar=("MODEL", "SHARE"),
               help="LOG-019: with --early, run only if runs/s2/summary.json gives MODEL a share >= SHARE")
p.add_argument("--t5slot", action="store_true", help="LOG-015: c4_unc_t5tt_s0 if O1 shows true flow lowers T5 action error >= 10%")
p.add_argument("--S", type=int, default=30000)
p.add_argument("--cache", default="~/augur/data/foresight_cache")
args = p.parse_args()
REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
ALLOC = Path("runs/pilot2/allocation.json")
CAND_F = Path("runs/pilot2/candidate.json")
SLOTS = Path("runs/pilot2/slots")
PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
ROUND1 = ["w_interp_t3tr_s0_a30", "w_interp_t3tr_s0_a50", "w_interp_t3tr_s0_a70", "w_interp_t3r_s0_a50",
          "w_ckptavg_t0_s0", "w_soup_t0", "m_invar_t3tr_s0", "m_drift_t3tr_s0", "m_detach_t3tt_s0",
          "m_invarrc_t3tr_s0"]
TRAIN = ("python scripts/train_augur.py --policy.type=smolvla --policy.load_vlm_weights=true "
         "--policy.push_to_hub=false --policy.use_amp=true --dataset.repo_id=lerobot/libero "
         "--dataset.video_backend=torchcodec --batch_size=32 --log_freq=100 --num_workers=8 "
         "--wandb.enable=false")
C = os.path.expanduser(args.cache)


def load(path):
    if not os.path.exists(path):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(path))
            if r["success"] != "error" and r["category"] in PLUS}


def plus(d, keys):
    return 100 * np.mean([np.mean([d[k] for k in keys if k[2] == a]) for a in PLUS])


def ckpt(run):
    return f"{run}/checkpoints/{args.S:06d}/pretrained_model"


def screening():
    t0 = [load(f"runs/eval/pilot/t0_s{s}/plus/results.csv") for s in (0, 1, 2)]
    t0 = [d for d in t0 if d]
    out = {}
    for c in ROUND1:
        d = load(f"runs/eval/pilot2/{c}/plus/results.csv")
        if d is None or not t0:
            continue
        keys = sorted(set(d).intersection(*[set(x) for x in t0]))
        out[c] = plus(d, keys) - np.mean([plus(x, keys) for x in t0])
    return out


def gain(name):
    """dev Plus mean of runs/eval/pilot2/<name> minus the mean of the T0 dev seeds (common episodes)."""
    t0 = [d for d in (load(f"runs/eval/pilot/t0_s{s}/plus/results.csv") for s in (0, 1, 2)) if d]
    d = load(f"runs/eval/pilot2/{name}/plus/results.csv")
    if d is None or not t0:
        return None
    keys = sorted(set(d).intersection(*[set(x) for x in t0]))
    return plus(d, keys) - np.mean([plus(x, keys) for x in t0])


def vs_start(name, start):
    d, st = load(f"runs/eval/pilot2/{name}/plus/results.csv"), load(f"runs/eval/pilot/{start}/plus/results.csv")
    if d is None or st is None:
        return None
    keys = sorted(set(d) & set(st))
    return plus(d, keys) - plus(st, keys)


def d_signal(shuffles=1000):
    rng = np.random.default_rng(20261128)
    runs = {}
    for t in ("t2", "t3", "t5"):
        for m in ("tr", "tt"):
            for s in (0, 1, 2):
                d = load(f"runs/eval/main/{t}_{m}_s{s}/plus/results.csv")
                if d:
                    runs[(t, m, s)] = d
    keys = sorted(set.intersection(*[set(v) for v in runs.values()]))
    ax = np.array([k[2] for k in keys])
    V = {k: np.array([v[x] for x in keys]) for k, v in runs.items()}

    def gain(a, b):
        return 100 * np.maximum(a, b).mean() - 100 * max(a.mean(), b.mean())

    ex, cons = [], []
    for t in ("t2", "t3", "t5"):
        noise = [gain(V[(t, m, a)], V[(t, m, b)]) for m in ("tr", "tt") for a, b in itertools.combinations((0, 1, 2), 2)]
        ex += [gain(V[(t, "tr", s)], V[(t, "tt", s)]) - np.mean(noise) for s in (0, 1, 2)]
        w = {s: ((V[(t, "tt", s)] == 1) & (V[(t, "tr", s)] == 0)).astype(float) for s in (0, 1, 2)}
        for a, b in itertools.combinations((0, 1, 2), 2):
            if w[a].std() == 0 or w[b].std() == 0:  # no TT-only wins in one seed: not consistent
                cons.append(False)
                continue
            obs = np.corrcoef(w[a], w[b])[0, 1]
            cnt = 0
            for _ in range(shuffles):
                bb = w[b].copy()
                for g in [np.where(ax == x)[0] for x in PLUS]:
                    bb[g] = w[b][rng.permutation(g)]
                cnt += np.corrcoef(w[a], bb)[0, 1] >= obs
            cons.append((cnt + 1) / (shuffles + 1) < 0.05)
    return float(np.mean(ex)), float(np.mean(cons))


def seed1_item(c):
    if c.startswith("w_interp_t3tr_s0_a") or c == "w_interp_t3r_s0_a50":
        return c.replace("_s0_", "_s1_")
    if c.startswith("m_"):
        return c.replace("_s0", "_s1")
    return None  # checkpoint averaging / seed soup: no seed-1 version


def decide():
    """Priority list (LOG-008 6-3 read as an order of priority across the three slots, LOG-009 2-5):
    seed-1 replications of advancing candidates, then d1_gate if the D-line signal holds, then C5, C6."""
    sc = screening()
    adv = sorted([c for c, g in sc.items() if g >= 3], key=lambda c: -sc[c])
    items = [i for i in (seed1_item(c) for c in adv) if i]
    # LOG-012: the LOG-011 candidate (rules 1-2 by choose_candidate.py, rule 3 here) comes next
    cand = json.load(open(CAND_F)) if CAND_F.exists() else {"item": None}
    cand_item, cand_rule = cand.get("item"), cand.get("rule")
    if cand_item is None:
        dt, dr = vs_start("m_detach_t3tt_s0", "t3_tt_s0"), vs_start("m_drift_t3tr_s0", "t3_tr_s0")
        if (dt is not None and dt >= 2) or (dr is not None and dr >= 2):
            cand_item, cand_rule = "c1_pcgrad_t3tr_s0", 3
    if cand_item and not os.path.exists(f"runs/eval/pilot2/{cand_item}/plus/results.csv"):
        items.append(cand_item)  # not run in the early candidate slots (LOG-013)
    ex, cons = d_signal()
    if ex > 2 and cons >= 0.5:
        items.append("d1_gate_t3tt_s0")
    items += ["c5_dose_t3tr_s0", "c6_horizon_t3tt_s0"]
    reason = (f"advancing at seed 0 (>= +3 vs T0 mean): {[(c, round(float(sc[c]), 1)) for c in adv] or 'none'}; "
              f"D-line signal: mean excess {ex:+.2f}, consistent pairs {cons:.0%} -> "
              f"{'d1_gate allocated' if 'd1_gate_t3tt_s0' in items else 'no d1_gate'}")
    reason += f"; LOG-011 candidate: {cand_item or 'none'} (rule {cand_rule})"
    ran = [i for i in items if os.path.exists(f"runs/eval/pilot2/{i}/plus/results.csv")]
    items = [i for i in items if i not in ran]  # LOG-017: versions already run early are not allocated again
    if ran:
        reason += f"; already run early: {ran}"
    return {"decided": time.strftime("%Y-%m-%d %H:%M"), "screening": {c: round(float(g), 2) for c, g in sc.items()},
            "missing": [c for c in ROUND1 if c not in sc], "d_excess": round(ex, 2), "d_consistent": round(cons, 2),
            "items": items, "reason": reason}


def conda(env, cmd):
    exe = os.environ.get("CONDA_EXE")
    base = str(Path(exe).resolve().parent.parent) if exe else \
        subprocess.run(["conda", "info", "--base"], capture_output=True, text=True).stdout.strip()
    return f"source {base}/etc/profile.d/conda.sh && conda activate {env} && cd {shlex.quote(str(REPO))} && {cmd}"


def run(line):
    print(f"[{time.strftime('%m-%d %H:%M')}] $ {line[-300:]}", flush=True)
    rc = subprocess.run(["bash", "-c", line]).returncode
    if rc:
        sys.exit(f"step failed (rc {rc})")


def dev_eval(name, policy):
    out = f"runs/eval/pilot2/{name}/plus"
    if os.path.exists(f"{out}/results.csv"):
        return
    if os.path.exists(out):
        os.rename(out, out + time.strftime(".partial_%m%d_%H%M"))
    env = "HF_HUB_OFFLINE=1 MUJOCO_GL=egl GALLIUM_DRIVER=d3d12"
    run(conda("augur-plus", f"{env} python scripts/eval_plan.py --policy {policy} --phase pilot --batch 8 --out {out}"))


def train(name, seed, target, mode, extra):
    out = f"runs/train/pilot2/{name}"
    if os.path.exists(f"{ckpt(out)}/model.safetensors"):
        return out
    if os.path.exists(out):
        os.rename(out, out + time.strftime(".partial_%m%d_%H%M"))
    env = {"AUGUR_TARGET": target, "AUGUR_MODE": mode, "AUGUR_CACHE": C}
    if target != "none":
        env["AUGUR_INIT"] = f"runs/pretrain/{target}_hr_s0/final.pt"
    env.update(extra)
    e = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    run(conda("augur", f"{e} env -u HF_HUB_OFFLINE {TRAIN} --steps={args.S} --save_freq={args.S} --seed={seed} --output_dir={out}"))
    return out


def run_run(cond, seed):  # same mapping as make_pilot2_queue.py
    if cond == "t0" and seed == 0:
        return "runs/train/t0_curve_s0"
    sub = "pilot" if seed in (0, 1) and cond in ("t0", "t3_tr", "t3_tt", "t3_r", "t5_tr", "t5_tt") else "stage1"
    return f"runs/train/{sub}/{cond}_s{seed}"


def execute(item):
    if item.startswith("w_interp_"):  # seed-1 interpolation
        src = "t3_tr" if item.startswith("w_interp_t3tr") else "t3_r"
        a = int(item.rsplit("_a", 1)[1]) / 100
        out = f"runs/pilot2/weights/{item}"
        if not os.path.exists(f"{out}/model.safetensors"):
            run(conda("augur", f"python scripts/weight_avg.py --force --out {out} --inputs {ckpt(run_run(src, 1))} "
                               f"{ckpt(run_run('t0', 1))} --weights {1 - a},{a}"))
        dev_eval(item, out)
        return
    if item.startswith("m_"):
        kind = item.split("_")[1]
        cond = "t3_tt" if "t3tt" in item else "t3_tr"
        mode = cond.split("_")[1]
        extra = {"invar": {"AUGUR_INVAR": "1.0"}, "invarrc": {"AUGUR_INVAR": "1.0", "AUGUR_INVAR_VIEW": "randconv"},
                 "drift": {"AUGUR_DRIFT": "0.1", "AUGUR_DRIFT_REF": f"{ckpt(run_run('t3_tr', 1))}/augur_lora.safetensors"},
                 "detach": {"AUGUR_FS_DETACH": "1"}}[kind]
        out = train(item, 1, "t3", mode, extra)
        dev_eval(item, ckpt(out))
        return
    base, seed = item.rsplit("_s", 1)
    if base not in VERSIONS or seed not in ("0", "1"):
        sys.exit(f"unknown item {item}")
    mode, extra = VERSIONS[base]
    target = "t5" if "_t5" in base else "t3"
    if base == "c6_horizon_t3tt" and not os.path.exists(os.path.join(C, "libero_future_h5.npy")):
        run(conda("augur", f"python scripts/make_horizon_cache.py --cache {C} --h 5"))
    out = train(item, int(seed), target, mode, extra)
    dev_eval(item, ckpt(out))


# named versions (seed 0 or 1): mode and switches
VERSIONS = {"d1_gate_t3tt": ("tt", {"AUGUR_GATE": "1", "AUGUR_COND_DROPOUT": "0.5"}),
            "c1_pcgrad_t3tr": ("tr", {"AUGUR_PCGRAD": "1"}),
            "c3_langc_t3tr": ("tr", {"AUGUR_LANG_CONTRAST": "1.0"}),
            "c4_unc_t3tt": ("tt", {"AUGUR_UNC": "1.0"}),
            "c4_unc_t5tt": ("tt", {"AUGUR_UNC": "1.0"}),  # LOG-015: T5 target, t5_hr pretraining
            "c5_dose_t3tr": ("tr", {"AUGUR_LAMBDA": "0.03"}),
            "c6_horizon_t3tt": ("tt", {"AUGUR_HORIZON": "5"})}


CANDIDATES = ("c1_pcgrad_t3tr_s0", "c3_langc_t3tr_s0", "c4_unc_t3tt_s0")
if args.show:
    print(json.dumps(decide(), indent=1))
    sys.exit(0)
if args.override:
    k, new = int(args.override[0]), args.override[1]
    assert new in CANDIDATES, f"override item must be one of {CANDIDATES}"
    assert args.log, "--log: name the log that registers this item"
    assert ALLOC.exists(), "no allocation yet (slot 1 has not run)"
    alloc = json.load(open(ALLOC))
    items = alloc["items"]
    if (SLOTS / f"slot{k}.done").exists():
        sys.exit(f"slot {k} has finished; nothing changed")
    old = items[k - 1] if k <= len(items) else None
    if old and os.path.exists(f"runs/train/pilot2/{old}"):
        sys.exit(f"slot {k} has started ({old}); nothing changed")
    if old and "_s1" in old:
        sys.exit(f"slot {k} holds a seed-1 replication ({old}), which keeps priority; nothing changed")
    while len(items) < k:
        items.append(None)
    items[k - 1] = new
    alloc.setdefault("overrides", []).append({"slot": k, "old": old, "new": new, "log": args.log,
                                              "time": time.strftime("%Y-%m-%d %H:%M")})
    json.dump(alloc, open(ALLOC, "w"), indent=1)
    print(f"slot {k}: {old} -> {new} ({args.log})")
    sys.exit(0)
if args.early:
    assert args.tag, "--tag"
    cdir = Path("runs/pilot2/cslots")
    cdir.mkdir(parents=True, exist_ok=True)
    mk = cdir / f"{args.tag}.done"
    if args.if_s2:
        s2 = json.load(open("runs/s2/summary.json")) if os.path.exists("runs/s2/summary.json") else {}
        sh = s2.get(args.if_s2[0], {}).get("share")
        if sh is None or not (sh >= float(args.if_s2[1])):
            mk.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} not-run: S2 share of {args.if_s2[0]} = {sh} below {args.if_s2[1]} or missing\n")
            print(f"{args.tag}: S2 share {sh} for {args.if_s2[0]} below {args.if_s2[1]} or missing; {args.early} not run (LOG-019)", flush=True)
            sys.exit(0)
    if args.if_pass:
        g0 = gain(args.if_pass)
        if g0 is None or g0 < 3:
            mk.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} not-run: {args.if_pass} seed 0 {g0} below +3\n")
            print(f"{args.tag}: {args.if_pass} = {g0}: below +3 over the T0 mean; {args.early} not run", flush=True)
            sys.exit(0)
    print(f"{args.tag}: {args.early} (LOG-017)", flush=True)
    execute(args.early)
    mk.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} {args.early}\n")
    print(f"{args.tag}: {args.early} finished", flush=True)
    sys.exit(0)
if args.t5slot:
    cdir = Path("runs/pilot2/cslots")
    cdir.mkdir(parents=True, exist_ok=True)
    mk = cdir / "t5slot.done"
    o1 = json.load(open("runs/o1/summary.json")) if os.path.exists("runs/o1/summary.json") else {}
    rel = o1.get("t5", {}).get("rel")
    if rel is None or rel < 10:
        mk.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} condition not met (O1 T5 true vs own: {rel})\n")
        print(f"t5slot: O1 T5 true-vs-own reduction {rel}: below 10% or missing; not run (LOG-015)", flush=True)
        sys.exit(0)
    it = "c4_unc_t5tt_s0"
    print(f"t5slot: {it} (O1 T5 reduction {rel:+.1f}%; LOG-015)", flush=True)
    execute(it)
    mk.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} {it}\n")
    print(f"t5slot: {it} finished", flush=True)
    sys.exit(0)
if args.cslot:
    cdir = Path("runs/pilot2/cslots")
    cdir.mkdir(parents=True, exist_ok=True)
    mk = cdir / f"cslot{args.cslot}.done"
    cand = json.load(open(CAND_F)) if CAND_F.exists() else {"item": None}
    it = cand.get("item")
    if not it:
        mk.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} no candidate from LOG-011 rules 1-2\n")
        print(f"cslot {args.cslot}: no candidate (rules 1-2 selected nothing); rule 3 is applied at slot 1", flush=True)
        sys.exit(0)
    if args.cslot == 2:
        g0 = gain(it)
        if g0 is None or g0 < 3:
            mk.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} {it} seed 0 {g0}: below +3, seed 1 not run\n")
            print(f"cslot 2: {it} seed 0 = {g0}: below +3 over the T0 mean, seed 1 not run", flush=True)
            sys.exit(0)
        it = it[:-1] + "1"
    print(f"cslot {args.cslot}: {it} (LOG-011 rule {cand.get('rule')}; LOG-013)", flush=True)
    execute(it)
    mk.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} {it}\n")
    print(f"cslot {args.cslot}: {it} finished", flush=True)
    sys.exit(0)
assert args.slot and args.slot >= 1, "--slot k"
SLOTS.mkdir(parents=True, exist_ok=True)
if ALLOC.exists():
    alloc = json.load(open(ALLOC))
else:
    alloc = decide()
    json.dump(alloc, open(ALLOC, "w"), indent=1)
print(f"allocation ({alloc['decided']}): {alloc['items']}\n  {alloc['reason']}", flush=True)
if alloc["missing"]:
    print(f"  note: round-1 results missing at decision time: {alloc['missing']}", flush=True)
marker = SLOTS / f"slot{args.slot}.done"
while len(alloc["items"]) < args.slot:
    alloc["items"].append(None)
# LOG-012: before slot k >= 2 runs, a named version that ran in an earlier slot and scored >= +3 over
# the T0 mean at seed 0 gets its seed-1 replication here, unless this slot holds a seed-1 replication
if args.slot >= 2 and not (alloc["items"][args.slot - 1] or "").count("_s1"):
    done_items = [alloc["items"][j] for j in range(args.slot - 1) if (SLOTS / f"slot{j + 1}.done").exists()]
    early = []  # LOG-015: versions run in the early candidate slots (cslot / t5slot markers)
    for mkf in sorted(Path("runs/pilot2/cslots").glob("*.done")) if Path("runs/pilot2/cslots").exists() else []:
        parts = mkf.read_text().split()
        if len(parts) >= 3:
            early.append(parts[2])
    named = [x for x in done_items + early if x and x.endswith("_s0") and x.rsplit("_s", 1)[0] in VERSIONS]
    # LOG-013: round-1 candidates evaluated after slot 1 decided (weight space) are checked too
    late = sorted([c for c in ROUND1 if c not in alloc.get("screening", {}) and gain(c) is not None and seed1_item(c)],
                  key=lambda c: -gain(c))
    for x in named + late:
        x1 = x[:-1] + "1" if x in named else seed1_item(x)
        g0 = gain(x)
        if g0 is not None and g0 >= 3 and x1 not in alloc["items"] and not os.path.exists(f"runs/eval/pilot2/{x1}/plus/results.csv"):
            old = alloc["items"][args.slot - 1]
            alloc["items"].insert(args.slot - 1, x1)  # the rest moves one slot later, order kept
            alloc.setdefault("dynamic", []).append({"slot": args.slot, "old": old, "new": x1, "seed0_gain": round(float(g0), 2),
                                                    "time": time.strftime("%Y-%m-%d %H:%M")})
            json.dump(alloc, open(ALLOC, "w"), indent=1)
            print(f"slot {args.slot}: {old} -> {x1} ({x} scored {g0:+.1f} at seed 0; LOG-012)", flush=True)
            break
item = alloc["items"][args.slot - 1]
if item is None:
    marker.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} nothing allocated\n")
    print(f"slot {args.slot}: nothing allocated", flush=True)
    sys.exit(0)
print(f"slot {args.slot}: {item}", flush=True)
execute(item)
marker.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} {item}\n")
print(f"slot {args.slot}: {item} finished", flush=True)
