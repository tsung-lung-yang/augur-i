"""LOG-081 jobs.  python scripts/x81.py nofs | rep2
  nofs  generalization-line diagnostic: the d1_gate recipe (T3 target, TT, AUGUR_GATE=1, AUGUR_COND_DROPOUT=0.5,
        init runs/pretrain/t3_hr_s0) with the foresight loss switched off (AUGUR_LAMBDA=0), seed 0. Full dev
        evaluation (paired with d1_gate_t3tt_s0), then the offline dependency test (o1_test.py).
  rep2  repair-line version rep-v2: the d1_gate recipe on the T5 target (init runs/pretrain/t5_hr_s0), seed 0.
        Offline dependency test (mechanism M-REP2), then the dev evaluation in two halves with the registered
        early stop (first half: Plus gain vs T0 dev <= -1.0 -> stop).
Both: a 10-step smoke run first; training 30,000 steps (as d1_gate) with checkpoints every 10,000 steps; at the
10,000-step checkpoint a CPU check (loss finite; gate value recorded). Writes runs/x81/<job>.done (always exit 0)
and runs/x81/<job>.txt (the lines the report reads)."""
import csv
import glob
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
X = Path("runs/x81")
X.mkdir(parents=True, exist_ok=True)
C = os.path.expanduser("~/augur/data/foresight_cache")
TRAIN = ("python scripts/train_augur.py --policy.type=smolvla --policy.load_vlm_weights=true "
         "--policy.push_to_hub=false --policy.use_amp=true --dataset.repo_id=lerobot/libero "
         "--dataset.video_backend=torchcodec --batch_size=32 --log_freq=100 --num_workers=8 "
         "--wandb.enable=false")
EVAL_ENV = "HF_HUB_OFFLINE=1 MUJOCO_GL=egl GALLIUM_DRIVER=d3d12"
PLUS = ["Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
        "Objects Layout", "Robot Initial States", "Sensor Noise"]
KEY = ("suite", "orig_task", "category", "task_ids_index", "rep")
S, SAVE = 30000, 10000
JOBS = {
    "nofs": ("gcon_nofs_t3tt_s0", "t3", {"AUGUR_GATE": "1", "AUGUR_COND_DROPOUT": "0.5", "AUGUR_LAMBDA": "0"}, False),
    "rep2": ("d1_gate_t5tt_s0", "t5", {"AUGUR_GATE": "1", "AUGUR_COND_DROPOUT": "0.5"}, True),
}
what = sys.argv[1]
name, target, sw, half_stop = JOBS[what]
lines = []


def say(s):
    lines.append(s)
    print(s, flush=True)
    (X / f"{what}.txt").write_text("\n".join(lines) + "\n")


def finish(text):
    (X / f"{what}.done").write_text(text + "\n")
    print(f"{X}/{what}.done: {text}", flush=True)
    sys.exit(0)


def conda(env, cmd):
    exe = os.environ.get("CONDA_EXE")
    base = str(Path(exe).resolve().parent.parent) if exe else \
        subprocess.run(["conda", "info", "--base"], capture_output=True, text=True).stdout.strip()
    return f"source {base}/etc/profile.d/conda.sh && conda activate {env} && cd {shlex.quote(str(REPO))} && {cmd}"


def env_str(extra=None):
    env = {"AUGUR_TARGET": target, "AUGUR_MODE": "tt", "AUGUR_CACHE": C, "AUGUR_INIT": f"runs/pretrain/{target}_hr_s0/final.pt",
           **sw, **(extra or {})}
    return " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())


def ckpt(out, step):
    return f"{out}/checkpoints/{step:06d}/pretrained_model"


def gate_value(path):
    try:
        from safetensors.numpy import load_file

        d = load_file(f"{path}/augur.safetensors")
        g = [float(v.reshape(-1)[0]) for k, v in d.items() if k.split(".")[-1] == "gate"]
        return g[0] if g else float("nan")
    except Exception as e:  # noqa: BLE001
        print(f"gate read failed: {e}", flush=True)
        return float("nan")


def train(out):
    if os.path.exists(f"{ckpt(out, S)}/model.safetensors"):
        say(f"(train) {name}: checkpoint exists")
        return True
    if os.path.exists(out):
        os.rename(out, out + time.strftime(".partial_%m%d_%H%M"))
    cmd = conda("augur", f"{env_str()} env -u HF_HUB_OFFLINE {TRAIN} --steps={S} --save_freq={SAVE} --seed=0 --output_dir={out}")
    print(f"[{time.strftime('%m-%d %H:%M')}] $ {cmd[-300:]}", flush=True)
    p = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         start_new_session=True)
    bad = {"n": 0}

    def pump():
        for line in p.stdout:
            sys.stdout.write(line)
            if re.search(r"\bloss:\s*(nan|inf)", line, re.I):
                bad["n"] += 1

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    checked = False
    while p.poll() is None:
        time.sleep(60)
        if not checked and os.path.exists(f"{ckpt(out, SAVE)}/model.safetensors"):
            checked = True
            g = gate_value(ckpt(out, SAVE))
            ok = bad["n"] == 0
            say(f"(MID) {name} at {SAVE} steps: loss {'finite' if ok else 'NOT finite'}; gate g = {g:+.4f} "
                f"-> {'continue' if ok else 'STOP'}")
            if not ok:
                import signal

                os.killpg(p.pid, signal.SIGTERM)
                p.wait()
                finish("stopped at the mid check (loss not finite)")
    th.join(timeout=30)
    if p.returncode != 0 or not os.path.exists(f"{ckpt(out, S)}/model.safetensors"):
        say(f"(train) {name}: FAILED rc={p.returncode}")
        return False
    say(f"(train) {name}: done; final gate g = {gate_value(ckpt(out, S)):+.4f}")
    return True


def smoke():
    o = f"runs/x81/smoke_{what}"
    if os.path.exists(o):
        os.rename(o, o + time.strftime(".old_%m%d_%H%M%S"))
    cmd = TRAIN.replace("--batch_size=32", "--batch_size=8").replace("--log_freq=100", "--log_freq=2")
    rc = subprocess.run(["bash", "-c", conda("augur", f"{env_str()} env -u HF_HUB_OFFLINE {cmd} --steps=10 --save_freq=10 "
                                                       f"--seed=0 --output_dir={o}")]).returncode
    say(f"(smoke) {name}: {'ok' if rc == 0 else f'FAILED rc={rc}'}")
    return rc == 0


def rows(f):
    if not os.path.exists(f):
        return None
    return {tuple(r[k] for k in KEY): int(r["success"]) for r in csv.DictReader(open(f))
            if r["success"] != "error" and r["category"] in PLUS}


def plus(rs, keys):
    by = {c: [rs[k] for k in keys if k[2] == c] for c in PLUS}
    return 100 * sum(sum(v) / len(v) for v in by.values() if v) / max(1, sum(1 for v in by.values() if v))


def t0_gain(f):
    run = rows(f)
    t0 = [rows(f"runs/eval/pilot/t0_s{s}/plus/results.csv") for s in (0, 1, 2)]
    t0 = [r for r in t0 if r]
    keys = sorted(set(run).intersection(*[set(r) for r in t0]))
    return plus(run, keys) - sum(plus(r, keys) for r in t0) / len(t0), len(keys)


def evaluate(policy, out, suites):
    if os.path.exists(f"{out}/results.csv"):
        return 0
    if os.path.exists(out):
        os.rename(out, out + time.strftime(".partial_%m%d_%H%M"))
    for bsz in (8, 4):
        rc = subprocess.run(["bash", "-c", conda("augur-plus", f"{EVAL_ENV} python scripts/eval_plan.py --policy {policy} "
                                                                f"--phase pilot --batch {bsz} --suites {suites} --out {out}")]).returncode
        if rc == 0 and os.path.exists(f"{out}/results.csv"):
            return 0
        if os.path.exists(out):
            os.rename(out, out + time.strftime(".partial_%m%d_%H%M%S"))
    return rc or 1


def merge(parts, dst):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="") as fo:
        w = None
        for f in parts:
            for r in csv.DictReader(open(f)):
                if w is None:
                    w = csv.DictWriter(fo, fieldnames=list(r))
                    w.writeheader()
                w.writerow(r)


def o1(policy):
    out = f"runs/o1/{name}"
    if not os.path.exists(f"{out}/o1.csv"):
        subprocess.run(["bash", "-c", conda("augur", f"python scripts/o1_test.py --ckpt {policy} --out {out}")])
    f = f"{out}/o1.csv"
    if not os.path.exists(f):
        return float("nan")
    m = {}
    for r in csv.DictReader(open(f)):
        m.setdefault(r["cond"], []).append(float(r["mse"]))
    dep = (sum(m["off"]) / len(m["off"])) / (sum(m["own"]) / len(m["own"]))
    say(f"(O1) {name}: own {sum(m['own']) / len(m['own']):.4f}, true {sum(m['true']) / len(m['true']):.4f}, "
        f"shuffled {sum(m['shuffled']) / len(m['shuffled']):.4f}, off {sum(m['off']) / len(m['off']):.4f}; "
        f"dependency off/own {dep:.3f}")
    return dep


init = f"runs/pretrain/{target}_hr_s0/final.pt"
if not os.path.exists(init):
    finish(f"not-run (no {init})")
if not smoke():
    finish("not-run (smoke failed)")
out = f"runs/train/pilot2/{name}"
if not train(out):
    finish("failed (training)")
pol = ckpt(out, S)
final = f"runs/eval/pilot2/{name}/plus"
if what == "nofs":
    rc = evaluate(pol, final, "libero_spatial,libero_object,libero_goal,libero_10")
    if rc:
        finish(f"failed (eval rc={rc})")
    g, n = t0_gain(f"{final}/results.csv")
    say(f"(dev) {name}: Plus gain vs T0 dev {g:+.1f} (n {n})")
    o1(pol)
    finish("ok")
dep = o1(pol)
h1, h2 = f"runs/eval/pilot2/{name}/half1", f"runs/eval/pilot2/{name}/half2"
rc = evaluate(pol, h1, "libero_spatial,libero_object")
if rc:
    finish(f"failed (eval half 1 rc={rc})")
g1, n1 = t0_gain(f"{h1}/results.csv")
stop = g1 <= -1.0
say(f"(HALF) {name}: first half (spatial, object) Plus gain vs T0 dev {g1:+.1f} (n {n1}); registered stop if <= -1.0 "
    f"-> {'STOP' if stop else 'continue'}")
if stop:
    finish("stopped at half (clearly below T0)")
rc = evaluate(pol, h2, "libero_goal,libero_10")
if rc:
    finish(f"failed (eval half 2 rc={rc})")
merge([f"{h1}/results.csv", f"{h2}/results.csv"], f"{final}/results.csv")
g, n = t0_gain(f"{final}/results.csv")
say(f"(dev) {name}: Plus gain vs T0 dev {g:+.1f} (n {n})")
finish("ok")
