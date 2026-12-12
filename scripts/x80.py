"""LOG-080 jobs: the two evaluation-only backups (no training).
  python scripts/x80.py smoke | dr | ttt
    smoke  both methods on 8 episodes of libero_spatial (batch 8); writes runs/x80/smoke.txt
    dr     detection-then-resample (AUGUR_DR=8) on d1_gate_t3tt_s0, full dev list -> runs/x80/dr/plus
    ttt    test-time self-adaptation (AUGUR_TTT=1) on m_invar_t3tr_s0, full dev list -> runs/x80/ttt/plus
Same settings as the base models' own dev evaluations (batch3.dev_eval: --phase pilot --batch 8, seed 1000), so the
episodes are paired with runs/eval/pilot2/<base>/plus. Writes runs/x80/<what>.done and always exits 0."""
import os
import subprocess
import sys
import time
from pathlib import Path

X = Path("runs/x80")
EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}
CK = {"dr": "runs/train/pilot2/d1_gate_t3tt_s0/checkpoints/030000/pretrained_model",
      "ttt": "runs/train/pilot2/m_invar_t3tr_s0/checkpoints/030000/pretrained_model"}
SW = {"dr": {"AUGUR_DR": "8"}, "ttt": {"AUGUR_TTT": "1"}}
CLEAR = ("AUGUR_LOOKAHEAD", "AUGUR_FS_LOG", "AUGUR_TT_OFF", "AUGUR_DR", "AUGUR_TTT")

what = sys.argv[1]
X.mkdir(parents=True, exist_ok=True)
marker = X / f"{what}.done"


def finish(text):
    marker.write_text(text + "\n")
    print(f"{marker}: {text}", flush=True)
    sys.exit(0)


def evaluate(m, out, extra=(), batch=8):
    rc = 1
    for bsz in (batch, max(1, batch // 2)):
        o = Path(out)
        if (o / "results.csv").exists():
            return 0
        if o.exists():
            o.rename(str(o) + time.strftime(".partial_%m%d_%H%M%S"))
        env = {k: v for k, v in os.environ.items() if k not in CLEAR}
        env.update(EVAL_ENV, **SW[m])
        print(f"[{time.strftime('%m-%d %H:%M')}] x80 {m}: {SW[m]} batch {bsz} -> {out}", flush=True)
        rc = subprocess.run([sys.executable, "scripts/eval_plan.py", "--policy", CK[m], "--phase", "pilot",
                             "--batch", str(bsz), "--out", out, *extra], env=env).returncode
        if rc == 0 and (o / "results.csv").exists():
            return 0
    return rc or 1


def smoke_check(m, out):
    import glob

    import numpy as np

    fs = sorted(glob.glob(f"{out}/libero_spatial/xlog/c*.npz"))
    if not fs:
        return "FAILED (no mechanism log)"
    f = np.load(fs[0])
    if m == "ttt":
        l0, l1 = f["loss0"], f["loss1"]
        ok = ~np.isnan(l0)
        if not ok.any() or not np.isfinite(f["gnorm"]).all():
            return "FAILED (no adaptation step or non-finite correction)"
        frac = float((l1[ok] < l0[ok]).mean())
        if frac < 0.8:
            return f"FAILED (a step lowers its own loss in only {100 * frac:.0f}% of steps)"
        return f"ok (steps lower their loss in {100 * frac:.0f}%; correction rms {float(np.nanmax(f['gnorm'])):.3f})"
    trig = f["trig"]
    if np.isnan(f["err"][2:]).any():
        return "FAILED (missing imagination errors)"
    return f"ok ({int(trig.sum())} triggers in {trig.size} env-calls)"


if what == "smoke":
    lines = []
    for m in ("ttt", "dr"):
        out = f"runs/x80/smoke/{m}"
        if Path(out).exists():
            Path(out).rename(out + time.strftime(".old_%m%d_%H%M%S"))
        rc = evaluate(m, out, extra=("--suites", "libero_spatial", "--limit", "8"))
        lines.append(f"(smoke-{m}) " + (smoke_check(m, out) if rc == 0 else f"FAILED (eval rc={rc})"))
        print(lines[-1], flush=True)
    (X / "smoke.txt").write_text("\n".join(lines) + "\n")
    finish("ok")
if what in ("dr", "ttt"):
    sm = X / "smoke.txt"
    line = next((l for l in sm.read_text().splitlines() if l.startswith(f"(smoke-{what})")), "") if sm.exists() else ""
    if not line[len(f"(smoke-{what})"):].strip().startswith("ok"):
        finish(f"not-run (smoke test: {line or 'missing'})")
    if not os.path.exists(f"{CK[what]}/model.safetensors"):
        finish("not-run (no checkpoint)")
    rc = evaluate(what, f"runs/x80/{what}/plus")
    finish("ok" if rc == 0 else f"failed rc={rc}")
sys.exit(f"unknown job {what}")
