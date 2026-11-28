# LOG-009: Addendum to LOG-008: freed slots, D-line version 1, cause-map tests, T0-C, instruction test, and queue changes

> English version. The Chinese version is `log/009_round1_addendum.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-28 (UTC+8)
- Previous: LOG-008 (`prereg-v4`, commit f7be93d)
- Status statement: at the commit of this log, round 1 (LOG-008 Section 6) is running. The `log008_committed` check has passed. `eval_t0_s2_dev` has started. **No round-1 candidate has been evaluated or seen.** Nothing registered here has been trained or evaluated. Its code was tested on CPU only (`scripts/test_remedies.py`) and on synthetic result files.
- Scope: this is the addendum that LOG-008 Sections 6-3 and 6-4 call for. It registers the code, definitions and order of everything that runs after round 1 and before the Stage-1 freeze (2026-12-04 18:00). The conditional analysis, the perfect-foresight test (O1) and the drift / appearance-sensitivity analysis (E1) follow in a second addendum (LOG-010), committed before they start.

---

## 1. Queue changes

1. **The runner re-reads the queue file before every job** (`scripts/run_queue.py`). A job inserted into the file now runs in file order without stopping the job that is running.
   - `scripts/queue_insert.py` inserts jobs after a named job. It keeps a backup, refuses duplicate names, and refuses dependencies that would come later in the file.
   - `scripts/restart_runner.sh` replaces the old runner (which read the file once) with the new one. It waits for a job boundary and stops the old runner plus the job that has just started (a few seconds of work). That job's attempt count is reset, so it is restarted as if new. The autopilot watchdog is stopped just before the switch and started again after it, so that it cannot start a second runner. Used once.
2. **New jobs** (`scripts/make_p041a_jobs.py` writes `runs/queue/pilot2/p041a.jsonl`), inserted after `eval_m_invarrc_t3tr_s0`, in this order:

| Job | What | GPU estimate |
|---|---|---|
| `slot1` | freed slot 1 (Section 2) | ~13 h |
| `lang_*` (4), `lang_report` | instruction-removal test (Section 4) | ~5 h |
| `video_t3_tr_s0`, `video_t3_tt_s0` | demonstration videos (Section 5) | ~0.3 h |
| `train_t0c_s0`, `eval_t0c_s0` | T0-C, seed 0, dev (Section 3-4) | ~13 h |
| `slot2`, `slot3` | freed slots 2 and 3 | ~13 h each |

   LOG-010 inserts the conditional analysis, O1 and E1 after the videos. With the current estimates, `slot3` ends after the freeze. Anything that ends after the freeze is reported in the Stage-1 paper as not available and is used afterwards (LOG-008 Section 5: report everything).

## 2. Freed-slot allocation (`scripts/decide_round1.py`)

### 2-1. When and on what it is decided

The first slot job to run (`slot1`, right after the last round-1 evaluation) computes the allocation **once** from the results available at that moment. It saves the allocation to `runs/pilot2/allocation.json`. `slot2` and `slot3` reuse it unchanged. Any round-1 result still missing at that moment (for example after a failed job) is listed in the file. It is not waited for.

### 2-2. Inputs

- **Rule 1.** Seed-0 dev Plus 7-axis mean of each round-1 candidate, minus the mean over the T0 dev seeds (0, 1, 2), on the common episodes. This is the same number as `scripts/pilot2_report.py` shows.
- **Rule 2.** On held-out:
  - the mean luck-corrected excess over T2 / T3 / T5 × seeds 0–2 (definition as in `d_line_diag.py` Section 2);
  - the share of same-target seed pairs whose TT-win consistency has p < 0.05. This is a within-axis shuffle null with 1,000 shuffles, as in `d_line_diag.py` Section 3. A pair in which one seed has no TT-only win counts as not consistent.

### 2-3. Order of priority

The LOG-008 Section 6-3 rule is read as an order of priority across the three slots. Whatever the earlier rules leave free goes to the later ones:

1. The seed-1 replication of every candidate with seed 0 ≥ +3, best first:
   - weight-space interpolations: the same interpolation built from the seed-1 checkpoints (T3-TR s1 or T3-R s1, with T0 s1);
   - training remedies: the same switches with `--seed=1`;
   - the drift remedy at seed 1 uses T3-TR s1's LoRA as its reference;
   - checkpoint averaging and the seed soup have no seed-1 version and are skipped.
2. `d1_gate_t3tt_s0`, if the mean excess is > +2 and at least half of the pairs are consistent.
3. `c5_dose_t3tr_s0`, then `c6_horizon_t3tt_s0`.

The C-line version justified by E1, the last item of LOG-008 Section 6-3, cannot be defined before the E1 analysis. It is registered in LOG-010 or later and appended to the queue as a separate job. A slot with no allocated item writes "nothing allocated" and ends.

### 2-4. Execution

Each item is trained with the LOG-004/005 recipe:
- S = 30,000 steps;
- initialisation from `runs/pretrain/t3_hr_s0`;
- output under `runs/train/pilot2/<item>`.

It is then evaluated on the dev pilot list (LIBERO-Plus), with output under `runs/eval/pilot2/<item>/plus`. A slot resumes after a failure: a finished training or evaluation is not redone, and a partial one is moved aside.

### 2-5. Advancement

The seed-0 → seed-1 → advance rule is unchanged (LOG-008 Section 5). `pilot2_report.py` now:
- shows the seed-1 rows;
- marks a candidate ADVANCED only when the two-seed mean is ≥ +3 and each seed is ≥ +1, both against the T0 mean.

## 3. Definitions of the new versions

### 3-1. `d1_gate_t3tt_s0`: D-line version 1 (defined in LOG-008 Section 6-4; implementation registered now)

- `AUGUR_GATE=1`: the TT conditioning tokens are multiplied by a learnable scalar g, initialised at 0. g is saved in `augur.safetensors`, and `augur_train.json` records `gated`.
- `AUGUR_COND_DROPOUT=0.5`: during training, the conditioning tokens of each sample are, with probability 0.5, **masked out of attention** (pad mask), not merely set to zero. For a masked sample the action expert sees exactly the TR layout. The CPU test checks that with p = 1 the action loss equals that of the same policy in TR layout. There is no dropout at evaluation.
- **Caveat, correcting the wording of LOG-008 Section 6-4.** With g = 0 the tokens are zero, but they still occupy attention slots. A zero token gives zero keys and values (no bias), yet it still takes softmax mass, and it shifts position ids. So at step 0 the actions are close to those of the TR start but **not exactly equal**. The exact TR layout holds only for masked (dropped) samples.
- **Evaluation-only switch for analysis:** `AUGUR_TT_OFF=1` masks the conditioning tokens of every sample, giving the same model without imagination. It is used in the conditional analysis (LOG-010). Registered results always use the default (imagination on).
- Other settings as T3-TT: `t3_hr` pretraining, seed 0. Predictions as in LOG-008 Section 6-4.

### 3-2. `c5_dose_t3tr_s0`: C5 dose test (LOG-008 Section 9)

T3-TR with `AUGUR_LAMBDA=0.03` instead of 0.1; nothing else changes. Prediction (LOG-008 Section 9): if the dose is too high, overall improves over T3-TR s0 and the geometric family is less harmed.

### 3-3. `c6_horizon_t3tt_s0`: C6 horizon test (LOG-008 Section 9)

T3-TT with `AUGUR_HORIZON=5` (0.5 s instead of 1 s); nothing else changes.
- The 5-frame future index is derived exactly from the registered 10-frame index by `scripts/make_horizon_cache.py`, without reading the dataset:
  - if the episode continues at least 10 frames, future5 = i + 5;
  - otherwise future5 = min(i + 5, future10), and valid5 = (i + 5 ≤ future10).
- The derivation was checked against an index built directly from episode boundaries: identical.
- T3 targets are read from the per-frame cache at the new index, so only the index changes. T5 is not supported, because flow is cached only for the 1 s pair.
- The slot job creates the index files before training if they are missing.
- Prediction (LOG-008 Section 9): if 1 s is too far to imagine accurately, the initial-state axis is less harmed than for T3-TT s0.

### 3-4. `t0c_s0`: T0-C on the dev list (control for tier 2; LOG-003 Section 5)

- `AUGUR_T0C=1.0`, no foresight target. A second, jittered view of the first half of the batch (the same view as `AUGUR_INVAR`) is passed through the VLM prefix. The loss adds 0.1 × w × mean(1 − cos) between its prefix hidden states and the stop-gradient prefix hidden states of the training view, over valid prefix tokens.
- **Deviation from LOG-003.** The LOG-003 definition also asks for agreement of the action predictions of the two views. This version has only the representation part. It is a screening control on the dev split: it shows how much a plain consistency loss changes T0 there.
- The T0-C used at held-out confirmation follows LOG-003 in full, with action agreement. It is implemented and registered before that confirmation.
- This deviation is reported wherever `t0c_s0` is shown.

## 4. Instruction-removal test (E7 (c), E9; `scripts/eval_lang_removal.py`, `scripts/lang_report.py`)

- **Models** (seed 0, 30k steps): T0, T2-TR, T3-TR, T5-TR.
- **Data:** vanilla LIBERO goal and spatial, all 10 tasks, 5 initial states each. These tasks were seen in training. This is not the held-out evaluation.
- **Runs:** every episode is run with the real instruction, and with "complete the task" through `AUGUR_DIAG_LANG`. Other settings are registered: 256 px, n_action_steps 5, bf16, seed 1000.
- **Measure:** success drop = real − blank, per suite and over both.
- **Prediction:** the drop is at least 10 points smaller than T0's for at least two of the three foresight models (the foresight models rely less on the instruction). This is checked per suite and over both suites.
- **Status:** exploratory (one seed, 50 episodes per suite and mode). It sets direction only. The episode ordering of `eval_mixed.py` (results per chunk, not per task) is handled.

## 5. Demonstration videos

T3-TR s0 and T3-TT s0 are run on the dev pilot list, on the initial-state and camera axes only, at most 10 episodes per suite, with videos saved to `runs/eval/videos/`. These are for illustration only (paper figures and supplementary material). They are not a result, and their success rates are not reported as one.

## 6. D-line diagnostic control (`d_line_diag.py` Section 3b, promised in LOG-008 Section 6-4)

For each target, two phi values are compared over ordered seed pairs (a, b):
- the mean phi between TT wins of seed a and TT wins of seed b;
- the mean phi between TT wins of seed a and T0 wins over the same TR of seed b (T0 succeeds where X-TR seed b fails).

If TT wins overlap across seeds only because some episodes are borderline, the two are similar. "TT-specific" is printed when the first exceeds the second by more than 0.03. This is exploratory and is reported with Section 4 of LOG-008.

## 7. Tests and checks required before this commit

- `scripts/test_remedies.py` (CPU) now also checks:
  - the gate: tokens are exactly zero at initialisation, g receives a gradient, and g is saved and reloaded;
  - dropout: the keep mask exists in training only, the keep fraction is about 1 − p, and with p = 1 the action loss equals the TR layout;
  - `AUGUR_TT_OFF` masks every sample;
  - T0-C: loss = action loss + 0.1 × w × the logged value, LoRA gradients change, and the setting is recorded;
  - horizon: 5 reads the `_h5` files, and the default reads the registered files.
- The registered paths (no switch set) are unchanged: `scripts/test_finetune_foresight.py` must still pass.
- `decide_round1.py` was run on synthetic result files: rule 1 (one candidate at +7.3) gives its seed-1 replication first; with no candidate and no D-line signal it gives C5, C6. The commands it builds were checked against `make_pilot2_queue.py`.
- The merged queue passes `run_queue.py --dry_run`.

This log is committed only if both CPU tests print ALL OK on the training machine.
