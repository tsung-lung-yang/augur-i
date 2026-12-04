# LOG-054: ruler check-up before the freeze (exploratory): how well does each ruler rank candidates by later success?

> English version. The Chinese version is `log/054_ruler_checkup.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-04 (UTC+8)
- Previous: LOG-053 (`prereg-v48`, commit 8c4483f)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-053; O1-k (2 of 2 hold); the lookahead readouts (`runs/eval/la2/report.txt`: 3 of 5 point up under LOG-048; ceiling pass@4 47.7 vs pass@1 29.5); the ruler choice (fs4_t2, gain +2.3; the confirmation runs, so the freeze is 07:30).
  - Not seen, because none exists: the fresh-episode confirmation, d1_gate, any ruler check-up result.
  - The commit command refuses to run if `runs/eval/rlog` or `runs/eval/la2/confirm/report.txt` exists.
- Not changed: every earlier prediction, criterion and rule. In particular, the registered oracle gate keeps the ruler chosen under LOG-051 (fs4_t2). This check-up is exploratory and does not choose or replace it.

## 1. Why

**What is established.** The candidates differ: diversity is 0.68, and the best of four would lift success from 29.5% to 47.7%.

**What fails.** No ruler picks well. The fs ruler fails in distribution too (−2.1), and N = 8 is worse than N = 4.

**Diagnosis behind the next rulers.** S5-a found that the imagination codes the task and scene, not progress. A ruler that compares outcomes with that imagination may therefore lack the information needed to tell a good candidate from a bad one.

**What this check-up adds.** Before building new rulers, it measures how much each existing ruler knows about success. It is a direct test, cheaper than full selection runs, and it is fit before the freeze.

## 2. Method (`lookahead.py` mode `rlog`, `scripts/rlog_report.py`)

- **Each call.** As in mode fs, the 4 candidates are executed for 1 s in the simulator and restored.
  - Their outcomes are scored by every ruler at once:
    - **fs:** the registered foresight error.
    - **sk:** the S_k error, T3-TT only, with the stored basis.
    - **rk:** a random orthonormal 10-dimensional subspace, the control.
  - The executed candidate is drawn uniformly at random from a separate generator, so each episode is a plain policy run, distributed as n1.
  - Scores, the 1 s success flags and the pick are logged per call.
- **Per episode.** For each ruler, the mean normalised rank of the executed candidate among the 4 (0 = the ruler's best), over the first 4 calls. Counting stops at the first call where any candidate's 1 s look reaches success.
- **AUC.** P(rank of a failed episode > rank of a successful one), ties 1/2. AUC above 0.5 means the ruler carries information about success. A paired bootstrap 90% interval is descriptive.
- **Episodes.** 44 fresh dev episodes per model: every 10th row with offset 2. These rows are not used by the pilot (offset 0) or the confirmation (offset 5).
- **Models.** T3-TT s0 (rulers fs, sk, rk) and T2-TT s0 (rulers fs, rk; T2-TT has no stored S_k).
- **Cost.** About 1.2 h per model, plus a 5-minute smoke test (rlog:2, 2 episodes).

## 3. Registered predictions (exploratory) and a fixed reading

- **(RC-a)** AUC(fs, T2-TT) > AUC(fs, T3-TT). The pilot preferred the T2 ruler.
- **(RC-b)** AUC(sk, T3-TT) > AUC(fs, T3-TT). S_k is where the action expert listens.
- **(RC-c)** The control rk lies within [0.40, 0.60] for both models.
- **Reading.** A ruler is "promising" if its AUC is ≥ 0.60 and at least 0.05 above rk on the same model.
  - The result informs which rulers the batch-3 ruler search builds: a progress-direction ruler, T5, and combinations.
  - It does not change the registered gate.
  - With 44 episodes, the AUC has a standard error of about 0.09, so a single ruler's result is a screening signal, not a finding.

## 4. Queue and timing

- **Smoke test.** `rlog_smoke` runs right after `la_cf_report` (about 5 minutes). This delays d1_gate by about 5 minutes and gives time to fix a bug before the main jobs.
- **Main jobs.** `rlog_t3tt_s0`, `rlog_t2tt_s0` and `rlog_report` run right after `d1gate_off_report`, before `eval_official_smolvla_libero`.
- **Expected end.** Around 06:50 on 2026-12-05, before the 07:30 freeze, if d1_gate keeps its estimate.
- **Guard.** Each GPU job starts only before 2026-12-05 07:00 (`la_guard.py`). A result that ends after 07:30 is reported as post-freeze (LOG-049).
- **Code change.** `lookahead.py` gains mode `rlog`, and `eval_plan.py` sets its log directory. Modes fs, sk, med and N = 1 are unchanged, so jobs already in the queue behave exactly as before.
