"""Round-1 job runner (LOG-066, LOG-067):
  python scripts/r1_run.py b1_train | b1_n1 | b1_sel | bd3_sel | d3_sel | d4_never | d4_sel | d4_ctrl
                           | d1_collect | d1_train | d1_spec | d1_sel | d2_train | d2_spec | d2_sel (LOG-069)
                           | r_med | r_h1 | r_n2 | r_n8 (LOG-070: R1-R4 on the direction-B gate model)
                           | d1l_spec | d1l_sel | p1_train | p1_n1 | p_mask0 | p_mask1 (LOG-071)
Runs only if runs/r1/choice.txt (r1_decide.py) and, for a new use, runs/r1/smoke.txt allow it; writes
runs/r1/<what>.done ("ok", "failed ..." or "not-run (...)") and always exits 0, so the queue moves on. A failed
evaluation is retried once at half the batch (partial output moved aside)."""
import os
import subprocess
import sys
import time
from pathlib import Path

from r1_common import (CHOICE, CK_B, CK_B1, CK_T3, EVAL_ENV, R1, R_RUNS, RDIR, SMOKE, d2_indicated, line_has,
                       line_value, load)

what = sys.argv[1]
R1.mkdir(parents=True, exist_ok=True)
marker = R1 / f"{what}.done"


def finish(text):
    marker.write_text(text + "\n")
    print(f"{marker}: {text}", flush=True)
    sys.exit(0)


def evaluate(policy, out, env_extra, batch=10, extra=()):
    rc = 1
    for bsz in (batch, max(1, batch // 2)):
        o = Path(out)
        if (o / "results.csv").exists():
            return 0
        if o.exists():
            o.rename(str(o) + time.strftime(".partial_%m%d_%H%M%S"))
        env = dict(os.environ, **EVAL_ENV, **env_extra)
        if "AUGUR_LOOKAHEAD" not in env_extra:
            env.pop("AUGUR_LOOKAHEAD", None)
        print(f"[{time.strftime('%m-%d %H:%M')}] {what}: {env_extra} {list(extra)} batch {bsz} -> {out}", flush=True)
        rc = subprocess.run([sys.executable, "scripts/eval_plan.py", "--policy", str(policy), "--phase", "pilot",
                             "--batch", str(bsz), "--out", out, *extra], env=env).returncode
        if rc == 0 and (o / "results.csv").exists():
            return 0
    return rc or 1


def need(prefix, smoke=None):
    v = line_value(CHOICE, prefix) or ""
    if not v.startswith("run: yes"):
        finish(f"not-run ({prefix}: {v or 'no choice file'})")
    if smoke and not line_has(SMOKE, f"(smoke-{smoke})", "ok"):
        finish(f"not-run (the {smoke} smoke test did not pass)")
    return v


def done(rc):
    finish("ok" if rc == 0 else f"failed rc={rc}")


MASK_ENV = {"AUGUR_TT_OFF": "1"}  # LOG-071: the switch of the earlier 'TT masked' evaluation


if what.startswith("b1_"):
    need("(R1-BCONF)")
    if what == "b1_train":
        rc = subprocess.run([sys.executable, "scripts/batch3.py", "--item", "b_prog_t3tt_s1", "--train_only"]).returncode
        done(0 if rc == 0 and os.path.exists(f"{CK_B1}/model.safetensors") else (rc or 1))
    if not os.path.exists(f"{CK_B1}/model.safetensors"):
        finish("not-run (no seed-1 checkpoint)")
    done(evaluate(CK_B1, f"runs/r1/b1/{what[3:]}/plus", {"AUGUR_LOOKAHEAD": "fs:1" if what == "b1_n1" else "prog:4"}))
if what.startswith("r_"):  # LOG-070
    need("(R1-RCHECK)", "r" if what in ("r_h1", "r_n8") else None)
    sw, bsz = R_RUNS[what[2:]]
    done(evaluate(CK_B, str(RDIR / what[2:] / "plus"), sw, batch=bsz))
if what == "bd3_sel":
    v = need("(R1-BD3)", "bd3")
    done(evaluate(CK_B, "runs/r1/bd3/sel/plus", {"AUGUR_LOOKAHEAD": "bdir3:4", "AUGUR_BDIR3_THETA": v.split("theta=")[1].split()[0]}))
if what == "d3_sel":
    v = need("(R1-D3)", "d3")
    done(evaluate(CK_B, "runs/r1/d3/sel/plus", {"AUGUR_LOOKAHEAD": "prog:4", "AUGUR_LA_H": v.split("H=")[1].split()[0]}))
if what.startswith("d4_"):
    v = need("(R1-D4)", "d4")
    theta = {"d4_never": "inf", "d4_sel": v.split("theta=")[1].split()[0], "d4_ctrl": "-inf"}[what]
    if what == "d4_ctrl":
        a, b = load("runs/r1/d4/never/plus/results.csv"), load("runs/r1/d4/sel/plus/results.csv")
        if not a or not b:
            finish("not-run (the D4 gate is not complete)")
        k = sorted(set(a) & set(b))
        if 100 * (sum(b[i] for i in k) - sum(a[i] for i in k)) / len(k) < 3:
            finish("not-run (the D4 gate does not pass; the control is needed only if it does)")
    done(evaluate(CK_T3, f"runs/r1/d4/{what[3:]}/plus", {"AUGUR_LOOKAHEAD": "d4:1", "AUGUR_D4_THETA": theta},
                  batch=8, extra=("--n_action_steps", "1")))
if what == "d1_collect":
    v = line_value(CHOICE, "(R1-D1)") or ""
    if not v.startswith("run: yes"):  # LOG-069: D2 needs the same collection even when D1 itself is not run
        ok, why = d2_indicated(use_d1=False)
        if not ok:
            finish(f"not-run ((R1-D1): {v or 'no choice file'}; D2: {why})")
    if not line_has(SMOKE, "(smoke-d1c)", "ok"):
        finish("not-run (the d1c smoke test did not pass)")
    rc = subprocess.run([sys.executable, "scripts/r1_d1.py", "plan"]).returncode
    if rc:
        finish(f"failed rc={rc} (plan)")
    done(evaluate(CK_B, "runs/r1/d1/collect/plus", {"AUGUR_FS_SAVE_TGT": "1", "AUGUR_FS_SAVE_RICH": "1"}, batch=8,
                  extra=("--plan", "runs/r1/d1/plan.csv", "--fs_log")))
if what in ("d1_train", "d1_spec"):
    need("(R1-D1)")
    if not os.path.exists("runs/r1/d1/collect/plus/results.csv"):
        finish("not-run (no collection)")
    if what == "d1_spec" and not os.path.exists("runs/r1/d1/ckpt/augur.safetensors"):
        finish("not-run (no D1 head)")
    out = open("runs/r1/d1/spec.txt", "w") if what == "d1_spec" else None
    rc = subprocess.run([sys.executable, "scripts/r1_d1.py", what[3:]], stdout=out).returncode
    done(rc)
if what in ("d2_train", "d2_spec"):  # LOG-069
    ok, why = d2_indicated()
    if not ok:
        finish(f"not-run (D2 not indicated: {why})")
    if not line_has(SMOKE, "(smoke-d2)", "ok"):
        finish("not-run (the d2 smoke test did not pass)")
    if not os.path.exists("runs/r1/d1/collect/plus/results.csv"):
        finish("not-run (no collection)")
    if what == "d2_spec" and not os.path.exists("runs/r1/d2/head.safetensors"):
        finish("not-run (no D2 head)")
    os.makedirs("runs/r1/d2", exist_ok=True)
    out = open("runs/r1/d2/spec.txt", "w") if what == "d2_spec" else None
    done(subprocess.run([sys.executable, "scripts/r1_d2.py", what[3:]], stdout=out).returncode)
if what == "d2_sel":
    v = line_value("runs/r1/d2/spec.txt", "(D2-GATE)") or ""
    if not v.startswith("run: yes"):
        finish(f"not-run (D2-GATE: {v or 'no spec file'})")
    done(evaluate(CK_B, "runs/r1/d2/sel/plus", {"AUGUR_LOOKAHEAD": "prog:4", "AUGUR_LA_H": v.split("H=")[1].split()[0],
                                                 "AUGUR_RICH_HEAD": "runs/r1/d2/head.safetensors"}))
if what == "d1l_spec":  # LOG-071
    if not os.path.exists("runs/r1/d1/ckpt/augur.safetensors"):
        finish("not-run (no D1 head)")
    if not line_has("runs/r1/ceil5/done.txt", "ok", ""):
        finish("not-run (the 5 s ceiling is not complete)")
    os.makedirs("runs/r1/d1l", exist_ok=True)
    done(subprocess.run([sys.executable, "scripts/r1_d1.py", "spec_long"], stdout=open("runs/r1/d1l/spec.txt", "w")).returncode)
if what == "d1l_sel":  # LOG-071
    v = line_value("runs/r1/d1l/spec.txt", "(D1L-GATE)") or ""
    if not v.startswith("run: yes"):
        finish(f"not-run (D1L-GATE: {v or 'no spec file'})")
    done(evaluate("runs/r1/d1/ckpt", "runs/r1/d1l/sel/plus", {"AUGUR_LOOKAHEAD": "prog:4", "AUGUR_LA_H": v.split("H=")[1].split()[0]}))
if what == "p1_train":  # LOG-071: the progress model's second seed, run unconditionally
    rc = subprocess.run([sys.executable, "scripts/batch3.py", "--item", "b_prog_t3tt_s1", "--train_only"]).returncode
    done(0 if rc == 0 and os.path.exists(f"{CK_B1}/model.safetensors") else (rc or 1))
if what == "p1_n1":  # LOG-071
    if not os.path.exists(f"{CK_B1}/model.safetensors"):
        finish("not-run (no seed-1 checkpoint)")
    done(evaluate(CK_B1, "runs/r1/p1/n1/plus", {"AUGUR_LOOKAHEAD": "fs:1"}))
if what in ("p_mask0", "p_mask1"):  # LOG-071: the progress model with its imagination masked at test time
    pol = CK_B if what == "p_mask0" else CK_B1
    if not os.path.exists(f"{pol}/model.safetensors"):
        finish("not-run (no checkpoint)")
    done(evaluate(pol, f"runs/r1/p/mask{what[-1]}/plus", dict(MASK_ENV, AUGUR_LOOKAHEAD="fs:1")))
if what == "d1_sel":
    v = line_value("runs/r1/d1/spec.txt", "(D1-GATE)") or ""
    if not v.startswith("run: yes"):
        finish(f"not-run (D1-GATE: {v or 'no spec file'})")
    done(evaluate("runs/r1/d1/ckpt", "runs/r1/d1/sel/plus", {"AUGUR_LOOKAHEAD": "prog:4", "AUGUR_LA_H": v.split("H=")[1].split()[0]}))
sys.exit(f"unknown job {what}")
