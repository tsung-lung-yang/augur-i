# LOG-014: In-distribution check for the TT models; O1 rerun after an environment error

> English version. The Chinese version is `log/014_indist_check.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-013 (`prereg-v8`, commit e72c696)
- Status statement. At the commit of this log:
  - The CPU test of the three candidates has passed (`runs/tests/test_candidates.ok`).
  - The instruction test is done. Its prediction did not hold: every model drops to about 0 without the instruction, T0 included. That result is reported with LOG-009 Section 4.
  - The conditional analysis is running.
  - O1, E1, the candidate slots and round 1 have produced no result.
  - The check registered here uses new runs of the TT models on vanilla LIBERO, which have not been made. The TR and T0 numbers it compares with are the "real instruction" runs of the instruction test, which have been seen: TR s0 82–84, T0 79 on goal + spatial.

---

## 1. O1 rerun (operational; no definition changes)

The three O1 jobs stopped at once on 2026-11-28 at 23:11. Loading the dataset metadata (`LeRobotDatasetMetadata`) asks the Hub for the dataset version, and the jobs had `HF_HUB_OFFLINE=1`. The training jobs avoid this with `env -u HF_HUB_OFFLINE`.

Fixes:
- O1 runs again as `o1r_{t2,t3,t5}_tt_s0` and `o1r_report`, with the same command under `env -u HF_HUB_OFFLINE`. These jobs are inserted after `cond_t2_tt_s0`, so they finish before `choose_candidate`.
- `e1_run`, which loads the dataset the same way, got the same change before it ran.

Nothing in the analyses changes.

## 2. In-distribution check (exploratory; supports the reading of C4)

### 2-1. Question

Is the TT model's imagination accurate, and is the model not harmed, where there is no perturbation? If so, the harm seen on LIBERO-Plus comes from imagination under shift (C4, LOG-008 Section 9), not from TT itself.

The conditional analysis measures imagination error on LIBERO-Plus only, so it has no unperturbed reference.

### 2-2. Runs

T2-TT, T3-TT and T5-TT seed 0 are run on vanilla LIBERO goal and spatial: 10 tasks × 5 initial states, real instruction. These are the same episodes and settings as the instruction test.

The imagination error is logged (`eval_lang_removal.py --modes real --fs_log`), with the same logger and measure as LOG-010 Section 2. Results go to `runs/eval/indist/<t>_tt_s0`, and the report is `scripts/indist_report.py`.

### 2-3. Predictions

All are exploratory: one seed, 100 episodes per model.
- **(a)** TT − TR success on vanilla goal + spatial is ≥ −5 points for at least 2 of the 3 targets. TR is the instruction test's real-instruction run.
- **(b)** err_early on vanilla is below err_early on LIBERO-Plus dev for the same suites (goal + spatial). This must hold for at least 2 of the 3 targets, with the bootstrap 95% interval of the difference below 0.
- **(b')** The same, against the initial-state axis of those suites.

### 2-4. Use

The check does **not** enter the LOG-011 selection rule. It runs after the candidate slots (`cslot1`, `cslot2`) and before E1. It is reported with the conditional analysis.

## 3. Checks run before this commit

The report was run on synthetic files: vanilla and LIBERO-Plus logs, plus instruction-test rows. The real-instruction-only mode and the logging switch of `eval_lang_removal.py` compile, and the default (both modes, no logging) is unchanged.
