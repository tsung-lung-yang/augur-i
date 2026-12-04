"""Jobs of the ruler check-up (LOG-054).

  python scripts/make_rlog_jobs.py smoke > runs/queue/pilot2/rlog_smoke.jsonl   # after la_cf_report (~5 min)
  python scripts/make_rlog_jobs.py main  > runs/queue/pilot2/rlog_main.jsonl    # after d1gate_off_report

rlog_smoke  rlog:2 on T3-TT s0, 2 episodes of libero_spatial: checks the new mode end to end
rlog_t3tt_s0 / rlog_t2tt_s0  rlog:4 on 44 fresh dev episodes each (every 10th row, offset 2), about 1.2 h each
rlog_report  CPU, runs/eval/rlog/report.txt
Each GPU job starts only before 2026-12-05 07:00 (la_guard.py) and never blocks the queue.
"""
import sys

import json

EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}
CK_T3 = "runs/train/pilot/t3_tt_s0/checkpoints/030000/pretrained_model"
CK_T2 = "runs/train/stage1/t2_tt_s0/checkpoints/030000/pretrained_model"
BASIS = "runs/pathb/t3_tt_s0/basis.npy"
PG = "runs/pg/t3_tt_s0/basis.npy"  # LOG-055
R = "runs/eval/rlog"
UNTIL = "2026-12-05 07:00"


def job(name, ck, spec, extra, out, basis=None):
    mk = f"{R}/{name}.done"
    env = {**EVAL_ENV, "AUGUR_LOOKAHEAD": spec}
    if basis:
        env["AUGUR_LA_BASIS"] = basis
        env["AUGUR_LA_PG_BASIS"] = PG  # used only if the file exists (pg_basis_t3tt_s0, LOG-055)
    return {"name": name, "conda": "augur-plus", "done": mk, "env": env,
            "cmd": f'python scripts/la_guard.py --until "{UNTIL}" --marker {mk} -- '
                   f"python scripts/eval_plan.py --policy {ck} --phase pilot {extra} --out {out}"}


if sys.argv[1] == "pgtest":  # LOG-056: small selection test with the progress ruler, if the check-up finds it promising
    mk = f"{R}/pgtest.done"
    jobs = [{"name": "rlog_pgtest", "conda": "augur-plus", "done": mk, "after": ["rlog_report"],
             "env": {**EVAL_ENV, "AUGUR_LOOKAHEAD": "sk:4", "AUGUR_LA_BASIS": PG},
             "cmd": f'python scripts/la_guard.py --until "2026-12-05 12:00" --marker {mk} '
                    f'--skip-if {R}/report.txt "  pg:" "not promising" -- '
                    f"python scripts/eval_plan.py --policy {CK_T3} --phase pilot --every 10 --offset 2 --batch 11 "
                    f"--out {R}/pgtest/plus"},
            {"name": "rlog_pgtest_report", "conda": "augur", "done": f"{R}/pgtest_report.txt", "after": ["rlog_pgtest"],
             "cmd": f"python scripts/pgtest_report.py > {R}/pgtest_report.txt"}]
elif sys.argv[1] == "pg":  # LOG-055: the progress basis, then a second smoke test that includes "pg"
    jobs = [{"name": "pg_basis_t3tt_s0", "conda": "augur", "done": "runs/pg/t3_tt_s0/done",
             "cmd": f"python scripts/pg_basis.py --ckpt {CK_T3} --out runs/pg/t3_tt_s0"},
            job("rlog_smoke_pg", CK_T3, "rlog:2", "--every 10 --offset 2 --batch 11 --suites libero_spatial --limit 2",
                f"{R}/smoke_pg/plus", BASIS)]
elif sys.argv[1] == "smoke":
    jobs = [job("rlog_smoke", CK_T3, "rlog:2", "--every 10 --offset 2 --batch 11 --suites libero_spatial --limit 2",
                f"{R}/smoke/plus", BASIS)]
else:
    jobs = [job("rlog_t3tt_s0", CK_T3, "rlog:4", "--every 10 --offset 2 --batch 11", f"{R}/t3_tt_s0/plus", BASIS),
            job("rlog_t2tt_s0", CK_T2, "rlog:4", "--every 10 --offset 2 --batch 11", f"{R}/t2_tt_s0/plus"),
            {"name": "rlog_report", "conda": "augur", "done": f"{R}/report.txt", "after": ["rlog_t3tt_s0", "rlog_t2tt_s0"],
             "cmd": f"mkdir -p {R} && python scripts/rlog_report.py > {R}/report.txt"}]
for j in jobs:
    print(json.dumps(j))
