# LOG-010: Second addendum to LOG-008: conditional analysis, perfect-foresight test O1, drift and appearance sensitivity E1

> English version. The Chinese version is `log/010_analysis_addendum.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-28 (UTC+8)
- Previous: LOG-009 (committed before this log, or in the same commit)
- Status statement: at the commit of this log, round 1 is running and no round-1 candidate has been evaluated. None of the analyses below has been run. Their code was tested on CPU (`scripts/test_p041b.py`) and their reports on synthetic files. They use only existing stage-1 checkpoints. Their held-out inputs (E1 correlates with held-out scores that have already been seen) are exploratory and are labelled so.
- Scope: the three analyses promised in LOG-008 Sections 3 and 6-3 / 6-4, plus one masked-imagination evaluation (Section 5). The prediction wording is that of LOG-008, and only the operational details are fixed here.

---

## 1. Queue

`scripts/make_p041b_jobs.py` writes two files:
- `runs/queue/pilot2/p041b.jsonl` is inserted after `video_t3_tt_s0`;
- `runs/queue/pilot2/p041b_late.jsonl` is inserted after `slot2`.

| Job | What | GPU estimate |
|---|---|---|
| `cond_{t2,t3,t5}_tt_s0`, `cond_report` | Section 2 | ~11–13 h |
| `o1_{t2,t3,t5}_tt_s0`, `o1_report` | Section 3 | ~1.5 h |
| `e1_run`, `e1_report` | Section 4 | ~1.5–3 h |
| `eval_ttoff_t3_tt_s0` (after `slot2`) | Section 5 | ~3.5 h |

With the current estimates, everything except `slot3` ends before the freeze (2026-12-04 18:00).

## 2. Conditional analysis (E3, E4; per-axis and per-suite imagination error for E8, E9)

### 2-1. What runs

T2-TT, T3-TT and T5-TT seed 0 are re-evaluated on the dev pilot list (LIBERO-Plus, the same episodes and seeds as their pilot runs, batch 8) with `eval_plan.py --fs_log`.

The analysis hook (`augur_foresight.ZHAT_HOOK`, `scripts/fs_log.py`) records the imagined future at every action-chunk call (every 5 env steps). The hook returns it unchanged and the targets use no random numbers, so the episodes should follow the same course as without logging. The report gives the agreement with the pilot TT run as a check.

### 2-2. Imagination error

The registered measure is `foresight_error`: cosine distance per sample, mean over the 4 tokens. The error of the call at step s is computed against the target of the frame seen at step s + 10. The data is 10 fps with one frame per env step, so step s + 10 is 1 s later. A call counts only if that frame was seen before the end of the episode.

Targets are computed from what the policy sees (`scripts/fs_targets.py`), with the training definitions:
- **t3:** through the VLM text layers with the EMA LoRA. Evaluation checkpoints have the online LoRA merged in, so each projection is temporarily set to W0 + s·B_ema·A_ema, from `augur_lora.safetensors`. The CPU test checks this against the training-time target.
- **t2:** DINOv2.
- **t5:** RAFT-small flow from frame s to frame s + 10, in float32.

The policy's main image is 512 px in [−1, 1]. For DINOv2 and RAFT it is mapped back to [0, 1] and resized to 256 px (antialiased) first. This resize is the only difference from the cached pipeline.

### 2-3. Episode-level predictors

- `err_all`: the mean over all counted calls.
- `err_early`: the mean over the first 4 counted calls, i.e. the first 2 s.

**err_early is the primary predictor.** A failing episode can drift off the demonstrated states and then imagine badly, which would make err_all partly a consequence of failure rather than a cause. Early error is less affected by that.

### 2-4. Readouts

All readouts are exploratory (one seed, dev):
- **E3 (a):** initial-state axis minus the other axes (err_early), with a bootstrap 95% interval and the axis rank. It "holds" if the interval is above 0.
- **E3 (b):** within the initial-state axis, split at the median err_early. It "holds" if the rate of (TT fails and TR succeeds on the same episode) is higher in the high-error half. TR comes from the pilot dev runs (T3, T5). **T2 has no dev TR run**, so for T2 only the comparison with the T0 dev seeds is shown.
- **E3 (c):** error by env step since the start of the episode, in bins [0, 20), [20, 40), [40, 80), [80, 160), [160, end).
- **E4:** in the lowest-err_early half (all axes), TT − TR success with a bootstrap 95% interval. It "holds" if the estimate is ≥ −1 point. The highest-error half and the comparison with the T0 mean are shown alongside.
- **Per-axis and per-suite error tables** (E8, E9), and err_early in successful vs failed episodes.

### 2-5. Assumptions

- One dataset frame per env step: LeRobot's LIBERO data and env step at the same rate.
- Rollouts of one suite run one after another; this is LeRobot's default of one task at a time. Files are named by eval_mixed chunk, matching the `chunk` and `slot` columns of results.csv.

If the end of an episode cannot be read from the rollout, every call with a seen future counts. The report shows how many episodes had no log.

## 3. Perfect-foresight test O1 (`scripts/o1_test.py`; LOG-008 Section 6-4)

### 3-1. Setup

- **Rows:** 2,048 rows with an existing 1 s future, from the 1-in-50 LOG-005 validation episodes (episode index % 50 == 0, seed 20261128).
- **Correction to LOG-008:** these episodes were held out from **foresight pretraining only**. The policy fine-tuning (lerobot/libero, all episodes) saw them. O1 therefore measures the value of accurate imagination on demonstration states the policy was trained on, which is an optimistic setting for every conditioning alike.
- **Models:** T2-TT, T3-TT and T5-TT seed 0.
- **Conditionings,** all with the same fixed noise per row:
  - own: the model's own imagination;
  - true: the cached future target, computed exactly as in training (t3 with the EMA LoRA as in Section 2);
  - shuffled: the own imagination of a row from another episode in the batch;
  - off: conditioning masked (`AUGUR_TT_OFF`; exploratory, added here).

### 3-2. Measures and predictions

Measures: action MSE in normalised action space, over the full 50-step chunk (non-padded steps; primary) and over the first 5 steps (the executed part). Per suite, via the official LIBERO instruction-to-suite map. The imagination error (own vs true) is also reported.

The predictions are those of LOG-008 Section 6-4:
- (a) true is ≥ 10% lower than own, for T2 and T3;
- (b) the gain is largest on LIBERO-goal;
- (c) own is better than shuffled.

T5 is reported but is not part of (a).

## 4. Drift and appearance sensitivity E1 (`scripts/e1_drift.py`; LOG-008 Section 3)

### 4-1. Inputs

- **Models:** the 24 stage-1 models (8 conditions × seeds 0–2, 30k steps).
- **Frames:** one fixed set of 512 rows from the validation episodes.
- **Views:** three appearance views, generated once with fixed seeds and shared by all models; both cameras get the same view:
  - the colour jitter of `AUGUR_INVAR`;
  - RandConv;
  - Gaussian noise with sd 0.03.

### 4-2. Measures

- **Drift** = 1 − mean linear CKA between the model's prefix features and those of each T0 seed (T0 seeds other than itself). The prefix features are the final VLM layer, mean over valid prefix tokens, with foresight queries excluded. The CKA between T0 seeds is shown as the noise level.
- **fsens** = mean over views of 1 − cos(features, features of the view).
- **asens** = mean over views of the action-chunk MSE between original and view (same fixed noise).

### 4-3. Readouts

- **E1 prediction:** Spearman correlation over the 24 models of drift, fsens and asens with the held-out Plus 7-axis mean and with the appearance-family mean. A one-sided permutation p is given; negative is predicted.
- T3-R s0 among the 3 most drifted or most sensitive.
- The seed-0 × pretraining table: exploratory, the check named in LOG-008 Section 2b.

The held-out scores were seen before this log, so every E1 result is exploratory.

## 5. Masked-imagination evaluation (`eval_ttoff_t3_tt_s0`; exploratory, added here)

The same T3-TT seed-0 model is evaluated on the dev list with its conditioning tokens masked (`AUGUR_TT_OFF=1`). It is shown in `pilot2_report.py` as `ttoff_t3_tt_s0`.

Question: is the TT model itself better without its imagination? If so, its harm comes from what the imagination feeds the action expert at test time, not only from what training did to the weights. That would support the gated D-line.

Caveat: the model was always trained with conditioning, so masking is a distribution shift of its own. It is not a candidate method, and it is not screened against the advancement rule.

## 6. Tests required before this commit

`scripts/test_p041b.py` (CPU):
- **Logger alignment:** the error of a call is matched to the frame two calls later, the last calls are NaN, and the file is written.
- **EmaMerged:** the swap gives W0 + s·B_ema·A_ema and restores the weights.
- **Hook with z_hat unchanged:** actions are identical, so logging cannot change actions.
- **Replacing z_hat:** changes TT actions but not TR actions, and `AUGUR_TT_OFF` changes TT actions.
- **t3 target:** for a merged checkpoint with the swap it equals the training-time EMA target, and without the swap it equals the online target.

`test_finetune_foresight.py` and `test_remedies.py` must still pass, because the change to `augur_foresight.py` (`ZHAT_HOOK`, None by default) touches `sample_actions`. This log is committed only if all three print ALL OK.
