"""Jobs for path B's closed-loop direction check (LOG-027 Section 5; S_k from LOG-037 Section 4; LOG-040).

  python scripts/make_pathb_jobs.py > runs/queue/pilot2/pathb_jobs.jsonl
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl runs/queue/pilot2/pathb_jobs.jsonl --after NAME

pathb_basis_t3tt_s0   S_k of T3-TT s0 (as S4k: 256 rows x 4 probes) and the shift size that raises the
                      offline action MSE by 5% (s4_projection.py --calib), about 1 h
eval_pathb_sk_*       dev list, imagination shifted at every call inside S_k, about 4 h
eval_pathb_rand_*     dev list, same norm, random direction of the whole space, about 4 h
pathb_report          the registered gate: Plus(rand) - Plus(sk) >= 3
"""
import json

S = 30000
CK = f"runs/train/pilot/t3_tt_s0/checkpoints/{S:06d}/pretrained_model"
OUT = "runs/pathb/t3_tt_s0"
EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}
SIZE = f"$(python -c \"import json; print(json.load(open('{OUT}/calib.json'))['size'])\")"
jobs = [{"name": "pathb_basis_t3tt_s0", "conda": "augur",
         "cmd": f"python scripts/s4_projection.py --ckpt {CK} --out {OUT} --basis jac --save_basis {OUT}/basis.npy "
                f"--calib --basis_only",
         "done": f"{OUT}/calib.json", "clean": OUT}]
for mode in ("sk", "rand"):
    out = f"runs/eval/pilot2/pathb_{mode}_t3tt_s0/plus"
    cmd = f"AUGUR_ZDIR_SIZE={SIZE} python scripts/eval_plan.py --policy {CK} --phase pilot --batch 8 --out {out}"
    jobs.append({"name": f"eval_pathb_{mode}_t3tt_s0", "conda": "augur-plus", "cmd": cmd,
                 "env": {**EVAL_ENV, "AUGUR_ZDIR": f"{OUT}/basis.npy", "AUGUR_ZDIR_MODE": mode},
                 "done": f"{out}/results.csv", "clean": out, "after": ["pathb_basis_t3tt_s0"],
                 "retry_cmd": cmd.replace("--batch 8", "--batch 4")})
jobs.append({"name": "pathb_report", "conda": "augur", "cmd": "python scripts/pathb_report.py > runs/pathb/report.txt",
             "done": "runs/pathb/report.txt", "after": ["eval_pathb_sk_t3tt_s0", "eval_pathb_rand_t3tt_s0"]})
for j in jobs:
    print(json.dumps(j))
