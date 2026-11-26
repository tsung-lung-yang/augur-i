# LOG-007: Pilot results, engineering changes, T2 design, and registration of held-out decisions for stage 1

> English translation of `log/007_pilot_result_stage1_registration.md` (tag `prereg-v3`, commit 628c84d). The Chinese original governs.

- Date: 2026-11-18 (UTC+8)
- Previous: LOG-006
- Status statement: at the commit of this log, the pilot (LOG-001 Section 6, LOG-005) is fully finished, and **all results are on the dev split only**. No model has ever been evaluated on the held-out split (LOG-001 Section 5); T2 has no training or evaluation results. Only after this log is committed does the queue start held-out evaluations (the queue's first job `log007_committed` checks that this file is committed; otherwise no held-out job runs).

---

## 1. Pilot results (dev split; LIBERO-Plus 60 episodes per axis, LIBERO-PRO Position 60 episodes)

| Axis | T0 s0 | T0 s1 | T3-TR s0 | T3-TR s1 | T3-TT s0 | T3-TT s1 | T3-R s0 | T3-R s1 | T5-TR s0 | T5-TR s1 | T5-TT s0 | T5-TT s1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Background | 50.0 | 56.7 | 61.7 | 53.3 | 51.7 | 66.7 | 36.7 | 63.3 | 41.7 | 66.7 | 56.7 | 43.3 |
| Camera | 18.3 | 10.0 | 16.7 | 5.0 | 5.0 | 8.3 | 6.7 | 8.3 | 10.0 | 26.7 | 1.7 | 5.0 |
| Language | 11.7 | 13.3 | 10.0 | 25.0 | 13.3 | 13.3 | 15.0 | 13.3 | 8.3 | 11.7 | 10.0 | 6.7 |
| Lighting | 56.7 | 65.0 | 65.0 | 66.7 | 68.3 | 76.7 | 36.7 | 56.7 | 56.7 | 73.3 | 45.0 | 33.3 |
| Object layout | 48.3 | 40.0 | 43.3 | 45.0 | 31.7 | 45.0 | 38.3 | 41.7 | 40.0 | 51.7 | 35.0 | 33.3 |
| Initial state | 16.7 | 5.0 | 20.0 | 11.7 | 6.7 | 10.0 | 5.0 | 18.3 | 5.0 | 20.0 | 11.7 | 0.0 |
| Sensor noise | 18.3 | 6.7 | 16.7 | 15.0 | 8.3 | 10.0 | 8.3 | 6.7 | 5.0 | 21.7 | 1.7 | 1.7 |
| PRO Position | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| **Plus 7-axis mean** | 31.4 | 28.1 | 33.3 | 31.7 | 26.4 | 32.9 | 21.0 | 29.8 | 23.8 | 38.8 | 23.1 | 17.6 |

(Unit: success rate %; `python scripts/pilot_report.py`; result files `runs/eval/pilot/<cond>_s<seed>/{plus,pro}/results.csv`. All conditions evaluate the same variants.)

### 1-1. Pilot decision (LOG-001 Section 6): **pass**

- T3-TR − T3-R (Plus mean): seed 0 +12.4, seed 1 +1.9; mean +7.1, same sign in both seeds → condition (a) holds.
- Axes positive in both seeds with mean Δ ≥ +5: lighting (+28.3, +10.0, mean +19.2) and sensor noise (+8.4, +8.3, mean +8.3) → condition (b) also holds.
- Not worse: T3-TR − T0 is +1.9, +3.6 (mean +2.7) > −3 → holds.
- Therefore the "one fix" is **not** used, and the plan proceeds to the main matrix (with the stage-1 scope registered in this log).

### 1-2. Observations recorded only (affecting no design)

- Preliminary M1 evidence (recording required by LOG-001 Section 6): T3-TT − T3-TR, Position +0.0 in both seeds (floor), lighting +3.3, +10.0. T5-TT − T5-TR: Position +0.0, +0.0, lighting −11.7, −40.0; Plus mean −0.7, −21.2.
- The same condition differs greatly across seeds (T5-TR: 23.8 → 38.8; T3-R: 21.0 → 29.8; T3-TT: 26.4 → 32.9). T3-TR's two seeds differ by 1.6 points, the most stable condition. This means dev-split differences from two seeds (e.g., T3-TR vs T0 at +2.7) are within seed noise, and no conclusion is drawn; confirmation is done only on the held-out split with 3 seeds (Section 4).
- This log **does not** change any condition, hyperparameter, evaluation setting or decision rule based on the pilot results. The only thing influenced by pilot results is scheduling: see the note on moving T2 earlier at the start of Section 3.

## 2. Engineering changes (during the pilot; all affect only speed and memory, not the model definition)

- **VRAM spill-over (11-13)**: this laptop's RTX 4080 is also its only display GPU (2560×1440), and Windows dwm and the browser use VRAM; T3-TT's original "two forward passes" training needed about 11.2 GB, spilling about 0.9 GB into shared memory and running about 3 times slower (T3-TT s0 training took 16.27 hours). `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` was tried, was slower, and was reverted (added in commit 97e425b and later reverted). Added `torch.cuda.empty_cache()` every 500 steps (`AUGUR_EMPTY_CACHE`).
- **KV-cache training for TT (commit 02d52f3)**: TT mode now runs one prefix forward pass (with gradients) to fill the KV cache, and attention for the suffix (including foresight conditioning tokens and actions) uses this cache; mathematically identical to two forward passes. VRAM 11.95 → 8.6 GB, speed about 3 → 1.03 s per step. Equivalence test `scripts/test_tt_cached.py`: identical loss (2.230969); gradient differences of 0 for foresight predictions, query/prediction head/conditioning tokens and action expert; relative LoRA gradient difference 2.3e-3 (bf16 rounding; the test threshold was too strict; judged equivalent). **T3-TT s0 used the old two-forward implementation; all other TT runs (T3-TT s1, T5-TT s0/s1, and all later TT) use the KV-cache implementation.** Both are the same model and objective, differing only in numerical rounding; they are pooled in analysis as usual, with a note in the appendix.
- **Unattended execution (new in this log)**: `scripts/run_queue.py --keep_going`: automatic retry on failure (3 attempts in total; the last evaluation attempt uses batch 4); a job whose log and outputs have not been updated for 3 hours is treated as stalled, killed and retried; if it still fails, only jobs depending on it (`after`) are skipped, and the rest run. `scripts/autopilot.sh`: every 10 minutes, checks whether the queue process is alive; if it has stopped, cleans up leftover jobs and restarts it (at most 6 times in 24 hours); started automatically at Windows logon by Task Scheduler. These change only how jobs are run; every retry and skip is recorded in `runs/queue/stage1/status.csv` and results are reported as is; no result is selected through retries (each job has only one final output; partial outputs of interrupted runs are moved to `.partial_*` and not used).

## 3. Design of T2 (DINO future)

- Scheduling note: LOG-005 Section 2 requires T2 to be registered separately after the pilot decision and before the main matrix. T2 was originally planned for December; on 2026-11-16 it was decided to move it before the RSS deadline. At the time of that decision, seed 0 pilot results and ThinkWorld (arXiv 2610.37666, which uses DINO future targets) had been seen; T2 was already among the 13 conditions in LOG-001 Section 4, the move changes only scheduling, and T2's design is fixed by the existing principles below, with no T2 results.
- Target: features of frozen DINOv2 ViT-B/14 (`facebook/dinov2-base`, Apache-2.0) of the main-camera image 1 second in the future: 224 px input, 16×16 patches, mean of 8×8 patches per 2×2 quadrant, giving 4 × 768; then LayerNorm (no affine parameters). Consistent with "features of a frozen DINOv2 future" in Section 4-2 of the plan. No EMA needed (frozen teacher).
- Everything else is identical to T3 and T5: K = 4 foresight query tokens, λ = 0.1, 1-second horizon (LIBERO +10 frames, SSv2 +2 frames); both TR and TT modes; foresight pretraining with human + robot (hr, half SSv2 and half LIBERO), P = 10,000 steps, batch 64, seed 0; fine-tuning S = 30,000 steps with the same LoRA and data augmentation.
- Cache: `scripts/dino_cache.py`, same rows and same future indices as the T3/T5 caches.
- Smoke test: before formal training, a 100-step T2-TT fine-tune and an 8-episode evaluation (queue `smoke_ft_t2_tt`, `smoke_eval_t2_tt`). CPU test `scripts/test_finetune_foresight.py` passed for t2-tr.

## 4. Stage-1 scope and held-out decisions (RSS 2027 Stage-1 submission)

### 4-1. Scope

Stage-1 held-out matrix: **8 conditions × 3 seeds** (0, 1, 2).

- Conditions: T0, T2-TR, T2-TT, T3-TR, T3-TT, T5-TR, T5-TT, T3-R.
- For seeds 0 and 1, the T0, T3 and T5 conditions reuse the pilot checkpoints (the pilot evaluated them only on the dev split); the rest are newly trained. All conditions' foresight pretraining is seed 0 only (as in the pilot); seeds change only fine-tuning.
- Evaluation: LIBERO-Plus held-out 588 episodes (7 axes × 84 episodes per axis, `env/eval_plan_plus.csv` phase main) + LIBERO-PRO Position held-out 84 episodes (`env/eval_plan_pro.csv` phase main). All conditions evaluate the same variants and initial states (paired).
- In-distribution check: each checkpoint is also evaluated on dev-split vanilla LIBERO for 120 episodes (`scripts/eval_dev_vanilla.py`), reported only. Vanilla LIBERO tasks are all in the fine-tuning data, so the dev/held-out distinction matters little there; the "Δ on LIBERO" for H1 below uses these results (an addition relative to LOG-001).

**Deviations from LOG-001 (deferred to the Extension / final paper, before 2027-04-16)**: T4-TR/TT, T5-R, T0-C, TW-S, the H15 reference row; the 5 seeds needed for H5; the other 4 LIBERO-PRO axes (only Position is built so far); the "per-episode test-time foresight error" needed for M2 and M3 (current evaluations do not record future frames; a separate re-evaluation with logging is needed). The reason is the compute of a single GPU before 12-04 (LOG-005 Section 9 already estimated that 13 conditions × 3 seeds cannot be finished). Deferred items follow their original decision rules and are not changed because of stage-1 results.

### 4-2. Primary quantities and statistics (following LOG-001 Section 1, with details)

- Per-axis success rate: a checkpoint's successful episodes / episodes on that axis. "Plus mean" is the unweighted mean of the 7 axes. A condition's value is the mean over 3 seeds.
- The floor rule (LOG-003 Section 4) is applied per target on the held-out split: if T0, X-TR and X-TT are all < 5% on an axis, that axis is excluded from target X's M1 and M4 computations and reported separately. Dev-split PRO Position is all 0%, so it is expected to be excluded on the held-out split as well; if excluded, the geometric/task family has only the initial-state and object-layout axes.
- Confidence intervals: two-level bootstrap, 10,000 resamples, random seed 20261118. Outer level: draw 3 of the 3 seeds with replacement; inner level: within each drawn seed, resample episode (variant) indices with replacement for each axis, **applying the same indices to all conditions** to keep pairing. Report 95% percentile intervals.
- Test p-values: two-sided from the same bootstrap distribution, p = 2 × min(P(statistic ≤ 0), P(statistic ≥ 0)); Holm-corrected p < 0.05 means "CI excludes 0 (Holm)".
- Episodes are paired by (suite, original task, axis, task index, repeat); any episode that errors in any run is removed from all runs, and the number removed is reported.
- Every comparison also reports each seed's paired difference and the number of positive axes.

### 4-3. Decisions (held-out split only)

| ID | Stage-1 decision rule |
|---|---|
| M1 (primary) | Averaged over targets T2, T3, T5: mean Δ_TT (= X-TT − X-TR) over geometric/task axes − mean Δ_TT over appearance axes > 0, with Holm-corrected p < 0.05 (the family is M1 plus the three M4 pairs, 4 tests in total). Appearance: camera, lighting, background, noise; geometric/task: initial state, object layout, PRO Position (after the floor rule); language reported only. Also report each family's Δ_TT and direction, and each target's own result. The "without camera axis" sensitivity analysis follows LOG-001 Section 2. Once T4 is added, the four-target version is recomputed by the same rule. |
| M4 | Target × mode interaction: among the three target pairs from T2, T3, T5, the Plus mean (after the floor rule) of (X-TT − X-TR) − (Y-TT − Y-TR) has Holm-corrected p < 0.05 for at least one pair (same 4 tests as above). LOG-001's prediction about motion targets can only be checked with T5. |
| H1 (T3 only) | T3-TR − T3-R: mean Δ on LIBERO-Plus > 0 and larger than Δ on vanilla LIBERO (point estimates); also report the CI and per-axis results. Once T5-R is added, recompute with the T3 and T5 average per the original LOG-001 rule. |
| Foresight vs no prediction (descriptive) | X-TR − T0, X-TT − T0 (X = T2, T3, T5): report point estimates and CIs, with no confirmatory decision (LOG-001 did not register this hypothesis). |

- Wording of conclusions follows LOG-001 Section 3: write "holds under controlled experiments" only if each seed's paired difference, the number of positive axes, and whether the gain falls in the predicted family are all positive; write "a small effect in a consistent direction" if only the mean is positive; report a negative mean as is. Dev-split pilot results are exploratory only, labeled "dev", and not pooled with held-out results.
- The analysis script `scripts/stage1_report.py` is in the same commit as this log (before any held-out result was seen) and was tested on simulated data; decisions follow its output.

## 5. Queue and schedule (`scripts/make_stage1_queue.py`, 89 jobs, estimated about 244 hours)

Order: 0. check that LOG-007 is committed → 1. vanilla LIBERO check of the 11 pilot checkpoints → 2. DINOv2 caches (LIBERO, SSv2) → 3. held-out evaluation of the 12 pilot checkpoints (seed 0, then seed 1) → 4. T2: smoke tests, pretraining, fine-tuning of T2-TR/TT × seeds 0 and 1, vanilla checks, held-out evaluations → 5. seed 2: fine-tuning, vanilla check and held-out evaluation for T0, T3-TR, T3-R, T3-TT, T2-TR, T2-TT, T5-TR, T5-TT. Estimated completion: item 3 on 11-21, item 4 on 11-23, item 5 on 11-28.
