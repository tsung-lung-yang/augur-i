"""Jobs of batch 3 (LOG-059). Each group is written as JSON lines and inserted by the p095 apply.

  python scripts/make_b3_jobs.py smoke   # right after the job running at commit time (~15 min)
  python scripts/make_b3_jobs.py main    # after the T2 gate: C line, D line, direction B and its gate
  python scripts/make_b3_jobs.py mid     # after d1_gate seed 1: random-direction control, stop-gradient, mechanism
  python scripts/make_b3_jobs.py zpert   # after the path B report: path B training, only if the path B gate holds
  python scripts/make_b3_jobs.py rc1     # after W1: m_invarrc seed 1
  python scripts/make_b3_jobs.py seeds   # at the end: m_invar seeds 2 and 3, c6_horizon, then the batch-3 report
Training jobs never block the queue for long: with --keep_going a failure is retried twice and then skipped.
"""
import json
import sys

EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}
CK_B = "runs/train/pilot2/b_prog_t3tt_s0/checkpoints/030000/pretrained_model"
BG = "runs/eval/bgate"


def item(name, after=None, train_only=False):
    done = (f"runs/train/pilot2/{name}/checkpoints/030000/pretrained_model/model.safetensors" if train_only
            else f"runs/eval/pilot2/{name}/plus/results.csv")
    j = {"name": f"b3_{name}", "conda": "augur", "done": done,
         "cmd": f"python scripts/batch3.py --item {name}" + (" --train_only" if train_only else "")}
    if after:
        j["after"] = after
    return j


def bgate(which, spec):
    out = f"{BG}/{which}/plus"
    cmd = f"python scripts/eval_plan.py --policy {CK_B} --phase pilot --batch 10 --out {out}"
    return {"name": f"b3_bgate_{which}", "conda": "augur-plus", "done": f"{out}/results.csv", "clean": out,
            "after": ["b3_b_prog_t3tt_s0"], "env": {**EVAL_ENV, "AUGUR_LOOKAHEAD": spec},
            "cmd": cmd, "retry_cmd": cmd.replace("--batch 10", "--batch 5")}


G = {
    "smoke": [{"name": "b3_smoke", "conda": "augur", "done": "runs/b3/smoke/report.txt",
               "cmd": "python scripts/batch3.py --smoke"}],
    "main": [item("c_actinv_t3tr_s0"),
             item("d_twopath_sk_t3tt_s0"),
             item("b_prog_t3tt_s0", train_only=True),
             bgate("n1", "fs:1"),
             bgate("sel", "prog:4"),
             {"name": "b3_bgate_report", "conda": "augur", "done": f"{BG}/report.txt",
              "after": ["b3_bgate_n1", "b3_bgate_sel"],
              "cmd": f"mkdir -p {BG} && python scripts/bgate_report.py > {BG}/report.txt"}],
    "mid": [item("d_twopath_rand_t3tt_s0"),
            item("m_invar_sg_t3tr_s0"),
            {"name": "b3_mech_e1", "conda": "augur", "done": "runs/e1_mech/done",
             "env": {"AUGUR_E1_ONLY": "t3_tr_s0,t3_tr_s1,m_invar_t3tr_s0,m_invar_t3tr_s1", "AUGUR_E1_VIEWFEAT": "1"},
             "cmd": "python scripts/e1_drift.py --run --out runs/e1_mech"},
            {"name": "b3_mech_report", "conda": "augur", "done": "runs/e1_mech/report.txt", "after": ["b3_mech_e1"],
             "cmd": "python scripts/mech_report.py > runs/e1_mech/report.txt"}],
    "zpert": [{"name": "b3_pathb_zpert_t3tt_s0", "conda": "augur", "done": "runs/b3/pathb_zpert.done",
               "after": ["pathb_report"],
               "cmd": 'python scripts/la_guard.py --until "2026-12-20 00:00" --marker runs/b3/pathb_zpert.done '
                      '--run-if runs/pathb/report.txt "(path B gate" "holds:" -- '
                      "python scripts/batch3.py --item pathb_zpert_t3tt_s0"}],
    "rc1": [item("m_invarrc_t3tr_s1")],
    "seeds": [item("m_invar_t3tr_s2"), item("m_invar_t3tr_s3"),
              {"name": "b3_c6_horizon_t3tt_s0", "conda": "augur", "done": "runs/pilot2/cslots/c6.done",
               "cmd": "python scripts/decide_round1.py --early c6_horizon_t3tt_s0 --tag c6 --S 30000"},
              {"name": "b3_report", "conda": "augur", "done": "runs/b3/report.txt",
               "cmd": "mkdir -p runs/b3 && python scripts/batch3.py --report > runs/b3/report.txt"}],
}
for j in G[sys.argv[1]]:
    print(json.dumps(j))
