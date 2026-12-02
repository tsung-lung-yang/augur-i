"""Jobs of the lookahead follow-ups (exploratory; LOG-043 Section 3).

  python scripts/make_la2_jobs.py --part smoke > runs/queue/pilot2/la2_smoke.jsonl
  python scripts/make_la2_jobs.py --part main  > runs/queue/pilot2/la2_main.jsonl
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl runs/queue/pilot2/la2_smoke.jsonl --after cand_div_report
  python scripts/queue_insert.py runs/queue/pilot2/pilot2.jsonl runs/queue/pilot2/la2_main.jsonl --after pathb_basis_t3tt_s0

smoke (2026-12-03 morning, about 15 min; a fault shows early and can be fixed):
  la_in_smoke     vanilla LIBERO, fs:2, libero_spatial, 1 initial state x 3 dev tasks
  la_sk_smoke     LIBERO-Plus, sk:2 with a random 10-dim basis, first 2 rows of libero_spatial
main (right after the S_k basis of path B, which follows m_invar seed 1; before the freeze of LOG-043, 2026-12-05 03:00):
  la_sk4_t3tt_s0  LIBERO-Plus, sk:4 with S_k (runs/pathb/t3_tt_s0/basis.npy), the pilot's 44 episodes
  la_in_n1        vanilla LIBERO dev (12 tasks x 4 initial states = 48 episodes), fs:1
  la_in_fs4       the same 48 episodes, fs:4
  la2_report      runs/eval/la2/report.txt
inv (LOG-045; inserted right after la_in_fs4, so before la2_report):
  la_inv_n1       LIBERO-Plus, the pilot's 44 episodes, m_invarrc_t3tt_s0 (an appearance-invariant TT policy), fs:1
  la_inv_fs4      the same, fs:4 (its own imagination as the ruler)
map (LOG-046; inserted right after la_inv_fs4, so before la2_report):
  la_p4_s1..s3    LIBERO-Plus, the pilot's 44 episodes, T3-TT s0, fs:1 with three other noise seeds;
                  with the pilot's la_n1 they give pass@1 and pass@4 (the ceiling of any selection)
  la_fs8          the same episodes, fs:8; skipped if candidate diversity reads "little room to choose"
t2smoke (LOG-047; right after la_sk_smoke):
  la_t2_smoke     LIBERO-Plus, T2-TT s0 (DINOv2 imagination), fs:2, first 2 rows of libero_spatial
t2 (LOG-047; right after la_fs8):
  la_t2_n1        LIBERO-Plus, the pilot's 44 episodes, T2-TT s0, fs:1
  la_t2_fs4       the same, fs:4 (a DINOv2 imagination as the ruler)
Every job runs through la_guard.py: a failure writes its marker and never blocks the queue.
"""
import argparse
import json

p = argparse.ArgumentParser()
p.add_argument("--part", choices=["smoke", "main", "inv", "map", "t2smoke", "t2"], required=True)
args = p.parse_args()
CK = "runs/train/pilot/t3_tt_s0/checkpoints/030000/pretrained_model"
EVAL_ENV = {"HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "GALLIUM_DRIVER": "d3d12"}
BASIS = "runs/pathb/t3_tt_s0/basis.npy"
CK_T2 = "runs/train/stage1/t2_tt_s0/checkpoints/030000/pretrained_model"
CK_INV = "runs/train/pilot2/m_invarrc_t3tt_s0/checkpoints/030000/pretrained_model"
R = "runs/eval/la2"


def guarded(name, conda, inner, env, until="2026-12-10 00:00", after=(), skip=""):
    mk = f"{R}/{name}.done"
    j = {"name": name, "conda": conda, "cmd": f'python scripts/la_guard.py --until "{until}" --marker {mk}{skip} -- {inner}',
         "env": {**EVAL_ENV, **env}, "done": mk}
    if after:
        j["after"] = list(after)
    return j


def vanilla(name, spec, extra):
    return guarded(name, "augur", f"python scripts/eval_dev_vanilla.py --ckpt {CK} --out {R}/{name}{extra}",
                   {"AUGUR_LOOKAHEAD": spec})


def plus(name, spec, extra, env, after=(), ck=CK, skip=""):
    return guarded(name, "augur-plus", f"python scripts/eval_plan.py --policy {ck} --phase pilot {extra} "
                   f"--out {R}/{name}/plus", {"AUGUR_LOOKAHEAD": spec, **env}, after=after, skip=skip)


if args.part == "smoke":
    jobs = [vanilla("la_in_smoke", "fs:2", " --suites libero_spatial --n_init 1 --batch 3"),
            plus("la_sk_smoke", "sk:2", "--every 10 --batch 11 --suites libero_spatial --limit 2", {"AUGUR_LA_BASIS": "random:10"})]
elif args.part == "t2smoke":
    jobs = [plus("la_t2_smoke", "fs:2", "--every 10 --batch 11 --suites libero_spatial --limit 2", {}, ck=CK_T2)]
elif args.part == "t2":
    jobs = [plus(n, spec, "--every 10 --batch 11", {}, ck=CK_T2) for n, spec in (("la_t2_n1", "fs:1"), ("la_t2_fs4", "fs:4"))]
elif args.part == "map":
    jobs = [plus(f"la_p4_s{i}", "fs:1", "--every 10 --batch 11", {"AUGUR_LA_SEED": str(20261206 + i)}) for i in (1, 2, 3)]
    jobs.append(plus("la_fs8", "fs:8", "--every 10 --batch 11", {},
                     skip=' --skip-if runs/cand_div/report.txt PRIMARY "little room to choose"'))
elif args.part == "inv":
    jobs = [plus(n, spec, "--every 10 --batch 11", {}, ck=CK_INV) for n, spec in (("la_inv_n1", "fs:1"), ("la_inv_fs4", "fs:4"))]
else:
    jobs = [plus("la_sk4_t3tt_s0", "sk:4", "--every 10 --batch 11", {"AUGUR_LA_BASIS": BASIS},
                 after=["pathb_basis_t3tt_s0"]),
            vanilla("la_in_n1", "fs:1", " --n_init 4 --batch 6"),
            vanilla("la_in_fs4", "fs:4", " --n_init 4 --batch 6"),
            {"name": "la2_report", "conda": "augur", "cmd": f"python scripts/la2_report.py > {R}/report.txt",
             "done": f"{R}/report.txt", "after": ["la_sk4_t3tt_s0", "la_in_n1", "la_in_fs4"]}]
for j in jobs:
    print(json.dumps(j))
