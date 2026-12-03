"""Jobs of LOG-053 (after the freeze).

  python scripts/make_p089_jobs.py official > runs/queue/pilot2/official_jobs.jsonl   # right after the d1_gate group
  python scripts/make_p089_jobs.py later    > runs/queue/pilot2/w1_gate_jobs.jsonl    # appended (LOG-040 order)

eval_official_smolvla_libero  the official SmolVLA LIBERO checkpoint on the dev list, about 3.5 h (online:
                              the first run downloads it)
eval_w1_t3tt_s0 / w1_report   W1 and W2: logged closed-loop dev run of T3-TT s0 with SWE, about 4-5 h
gate_n1 / gate_sel / gate_report  the oracle gate on the full dev list with the ruler of choice.json,
                              about 4 h (n1) and 11-23 h (sel, by N)
"""
import json
import sys

EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}
CK_T3 = "runs/train/pilot/t3_tt_s0/checkpoints/030000/pretrained_model"
BASIS = "runs/pathb/t3_tt_s0/basis.npy"
OFF = "runs/eval/official/smolvla_libero/plus"
W1 = "runs/eval/w1/t3_tt_s0/plus"
G = "runs/eval/gate"

official = [
    {"name": "eval_official_smolvla_libero", "conda": "augur-plus", "done": f"{OFF}/results.csv", "clean": OFF,
     "env": {"MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"},
     "cmd": f"env -u HF_HUB_OFFLINE python scripts/eval_plan.py --policy HuggingFaceVLA/smolvla_libero --phase pilot "
            f"--batch 8 --out {OFF}",
     "retry_cmd": f"env -u HF_HUB_OFFLINE python scripts/eval_plan.py --policy HuggingFaceVLA/smolvla_libero --phase pilot "
                  f"--batch 4 --out {OFF}"},
]
later = [
    {"name": "eval_w1_t3tt_s0", "conda": "augur-plus", "done": f"{W1}/results.csv", "clean": W1,
     "env": {**EVAL_ENV, "AUGUR_SWE_BASIS": BASIS},
     "cmd": f"python scripts/eval_plan.py --policy {CK_T3} --phase pilot --batch 8 --fs_log --out {W1}"},
    {"name": "w1_report", "conda": "augur", "done": "runs/eval/w1/report.txt", "after": ["eval_w1_t3tt_s0"],
     "cmd": "python scripts/w1_report.py > runs/eval/w1/report.txt"},
    {"name": "gate_n1", "conda": "augur-plus", "done": f"{G}/n1/plus/results.csv",
     "cmd": "python scripts/oracle_gate.py --exec n1"},
    {"name": "gate_sel", "conda": "augur-plus", "done": f"{G}/sel/plus/results.csv", "after": ["gate_n1"],
     "cmd": "python scripts/oracle_gate.py --exec sel"},
    {"name": "gate_report", "conda": "augur", "done": f"{G}/report.txt", "after": ["gate_n1", "gate_sel"],
     "cmd": f"mkdir -p {G} && python scripts/oracle_gate.py --report > {G}/report.txt"},
]
for j in {"official": official, "later": later}[sys.argv[1]]:
    print(json.dumps(j))
