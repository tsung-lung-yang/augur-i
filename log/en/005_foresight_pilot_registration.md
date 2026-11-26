# LOG-005: Registration of foresight design, pretraining, LIBERO-PRO, evaluation time and licenses (before the pilot)

> English translation of `log/005_foresight_pilot_registration.md` (tag `prereg-v2`). The Chinese original governs.

- Date: drafted 2026-11-10, completed and committed 2026-11-11 12:30 (UTC+8)
- Previous: LOG-004
- Status statement: as of the commit of this log, no condition other than T0 has had **any formal training**. Only smoke tests have been run (entering no decision): foresight module unit tests (`test_foresight.py`, `test_finetune_foresight.py`, all pass), cache smoke tests (60 LIBERO episodes, 200 SSv2 clips), pretraining smoke tests (T3 human + robot, T5 robot only, 40 steps each, batch 8), and a LIBERO-PRO environment smoke test (CPU inference, confirming reset, rendering and stepping; not run to scoring).
- This log handles all pending items carried over from LOG-003 Section 7 and LOG-004; it must be committed before the formal training (including foresight pretraining) of any condition other than T0.

---

## 1. S (rule of LOG-002 Section 5 and LOG-004 Section 4)

T0 learning curve (seed 0; dev-split vanilla LIBERO, 3 tasks per suite × 10 initial states = 30 episodes, 120 episodes per checkpoint; `runs/eval/t0_curve_s0/curve.csv`):

| Steps | spatial | object | goal | libero_10 | Mean |
|---|---|---|---|---|---|
| 5,000 | 4/30 | 22/30 | 17/30 | 8/30 | 42.5% |
| 10,000 | 12/30 | 19/30 | 23/30 | 7/30 | 50.8% |
| 15,000 | 19/30 | 23/30 | 19/30 | 19/30 | 66.7% |
| 20,000 | 21/30 | 26/30 | 27/30 | 14/30 | 73.3% |
| 25,000 | 27/30 | 23/30 | 21/30 | 17/30 | 73.3% |
| 30,000 | 27/30 | 26/30 | 23/30 | 19/30 | 79.2% |
| 35,000 | 27/30 | 28/30 | 23/30 | 18/30 | **80.0%** (max) |
| 40,000 | 25/30 | 25/30 | 23/30 | 14/30 | 72.5% |
| 45,000 | 25/30 | 26/30 | 24/30 | 16/30 | 75.8% |
| 50,000 | 24/30 | 26/30 | 22/30 | 15/30 | 72.5% |
| 55,000 | 26/30 | 25/30 | 24/30 | 15/30 | 75.0% |
| 60,000 | 27/30 | 27/30 | 23/30 | 15/30 | 76.7% |

- Curve maximum 80.0% (35,000 steps); 95% threshold 76.0%.
- **S = 30,000 steps** (first point ≥ 76.0%: 79.2%; does not exceed the 40,000 cap).
- T0 seed 0 pilot model = `runs/train/t0_curve_s0/checkpoints/030000` (LOG-004 Section 4).
- Observation (affects no decision): after 30,000 steps the curve fluctuates between 72% and 80% without rising further; with 120 episodes per point the standard error is about 4 percentage points, so the fluctuation is within noise.

## 2. Foresight design (the parts used in the pilot)

Pilot conditions: T0, T3-TR, T3-TT, T3-R, T5-TR (LOG-001 Section 6), **plus T5-TT** (added in this log, decided 2026-11-11 10:47, when there were no results other than T0). Rationale: (1) the pilot becomes a complete "target × mode" 2×2 (T3, T5 × TR, TT), allowing a preliminary check of whether the value of test-time imagination differs by target; (2) the three models T0, T3-TT and T5-TT are prerequisites for the offline version of AUGUR-II's stop-loss experiment S-1 (per-state complementarity). **The pilot decision rule of LOG-001 Section 6 is unchanged**: it still looks only at T3-TR vs T3-R and T3-TR vs T0; T5-TT is recorded only and does not affect go/no-go. Cost about 1.3 GPU-days. T2 (DINO) and T4 (latent motion) appear only in the main matrix; their designs are registered separately after the pilot decision and before the main matrix.

| Item | Setting |
|---|---|
| Number of foresight tokens K | **4**, one per 2×2 quadrant of the main-camera image |
| Prediction horizon | **1 second**: LIBERO 10 fps → +10 frames; SSv2 subsampled to 2 fps → +2 frames. Samples whose true future lies beyond the end of the episode/video get no foresight loss (masked) |
| Position | K learnable query tokens appended at the end of the VLM prefix (after the state token); queries can attend to images, language and state; other prefix tokens cannot see the queries; the action expert is masked from the queries at every layer |
| -TR mode | Query outputs go through a prediction head (Linear 960→1024, GELU, Linear 1024→d) to give ẑ, used only for the foresight loss. Position indices of action tokens follow the "no query" layout, so with the same weights the -TR model's actions are identical to the no-foresight model's (`test_foresight.py` test 1: changing the queries changes actions by 0.00) |
| -TT mode | ẑ goes through a linear projection plus position embeddings to become K conditioning tokens, placed before the action tokens of the action expert; action generation sees the model's own imagined future. Training uses the model's own ẑ (not the true future), so training and inference match. Training runs the prefix one extra time per step |
| T3 target (JEPA latent) | Future main-camera image → frozen SigLIP + connector (cached) → 16 VLM language layers (with the EMA weights of the LoRA, τ = 0.996) → mean per quadrant → LayerNorm. d = 960 |
| T5 target (low-resolution optical flow) | RAFT-small (torchvision default weights) computes "now → 1 s later" flow, average-pooled to 8×8, divided by the image side length; 4×4×2 = 32 dims per quadrant. **Each data source is standardized with its own mean and standard deviation** (see Section 5) |
| Loss | Foresight loss = MSE between ẑ and the target (averaged over valid samples); during fine-tuning total loss = action loss + λ × foresight loss, **λ = 0.1** |
| Foresight error (for reporting) | Cosine distance between ẑ and the target, averaged over the K tokens |
| Trainable parameters | LoRA (as in LOG-004) + queries 3,840 + prediction head; TT adds the conditioning projection. T3 3,610,304 and T5 2,659,104 in total (excluding the action expert) |
| Saving | The main model merges LoRA as in LOG-004 and is still a plain SmolVLA; the foresight module is saved separately as `augur.safetensors`, the online and EMA LoRA as `augur_lora.safetensors`; at evaluation `eval_mixed.py` attaches the foresight module automatically from `augur_train.json` (`test_finetune_foresight.py`: action difference after reloading ≤ 0.011, bf16 rounding; TT without loading foresight weights differs by 0.11) |

## 3. Foresight pretraining

| Item | Setting |
|---|---|
| Code | `scripts/pretrain_foresight.py` |
| What is trained | Only LoRA, queries and prediction head; only the foresight loss, no action loss. -TR and -TT of the same target share one pretraining |
| Data hr (human + robot) | Each step half SSv2, half LIBERO main camera |
| Data r (robot only) | All LIBERO; same batch and steps as hr |
| LIBERO inputs | Exactly as in fine-tuning (two cameras, state, task text) |
| SSv2 inputs | Frame used as the main camera; wrist camera masked (padding mask = False); state set to 0 (dataset mean in normalized space, same as state dropout); SSv2 annotation (label with object names filled in) used as task text |
| Augmentation | Base recipe of LOG-003 Section 5, applied to inputs only; targets come from the cache of unaugmented frames |
| Batch, steps | Batch 64; P set by this rule (applied automatically by the queue's `set_P`; result written to `runs/pretrain/P.txt`, recorded afterwards in LOG-006): with t the measured seconds per step from `pretrain_timing` (200 steps, run alone), P = 20,000 if 20,000 × t ≤ 8 hours, otherwise P = 10,000 |
| Optimization | AdamW, lr 1e-4, betas (0.9, 0.95), weight decay 1e-10, warm-up 500 steps, cosine decay to 2.5e-6, gradient clipping 10, bf16 |
| Validation | 1 of every 50 LIBERO episodes and 1 of every 50 SSv2 videos held out from training; every 1,000 steps, loss and foresight error on 512 samples from each source (robot-only is also evaluated on SSv2) |
| Pilot pretraining | t3_hr, t3_r, t5_hr, once each (seed 0). The two pilot seeds change only the fine-tuning seed and share one pretraining. This is a simplification for time; seed-to-seed variance therefore excludes pretraining variance |
| Compute fairness (option a) | All conditions fine-tune for S steps; pretraining is part of the treatment, and its GPU hours are reported as is |

## 4. Fine-tuning (foresight conditions)

- The LOG-004 recipe is unchanged, plus: `AUGUR_TARGET`, `AUGUR_MODE`, `AUGUR_INIT` (the pretraining `final.pt`), λ = 0.1, and for T3 an EMA update after every optimizer step.
- Targets are read from the cache by each sample's dataset row number (`index`); LeRobot's preprocessing is wrapped only to carry the row number through.
- Fine-tuning steps S (same as T0), seeds 0 and 1.

## 5. Target cache

- `scripts/foresight_cache.py`: all 273,465 LIBERO frames and all frames of the SSv2 subset.
- Image embeddings: output of frozen SigLIP + connector (64 × 960, float16), shared by all conditions (vision encoder frozen, no LoRA).
- Optical flow: see Section 2.
- **Change from the plan: optical flow is standardized per source**. In smoke tests with statistics pooled over both sources, the T5 loss on SSv2 was about 9 times that on LIBERO (human video often has camera shake); pretraining would be dominated by human video, and the LIBERO target scale during fine-tuning would also be too small. Each source now uses its own mean and standard deviation; the module keeps LIBERO's statistics for fine-tuning. This change was decided before any formal training, based only on loss scale, not on any downstream result.

## 6. Human video

- **SSv2**: 50,000 of the 168,913 training clips drawn with seed 20261109 (`env/ssv2_subset_50k.json`), frames extracted at 2 fps, center crop, 256 px: all 50,000 clips succeeded, 396,497 frames, 0 errors.
- **EgoDex: not used** (for the whole study). Reasons: the data is about 1.5–2 TB, beyond available local disk; the license is CC BY-NC-ND, and how "no derivatives" applies to trained models is open to interpretation. This decision is based only on resources and license, not on any result.

## 7. LIBERO-PRO (Position axis)

| Item | Setting |
|---|---|
| Version | `Zxy-MLlab/LIBERO-PRO` commit `eafdb809426b13153aa1e4c42d6601844217dfec` (2026-03-23); perturbed scenes and initial-state files from the Hugging Face dataset `zhouxueyang/LIBERO-Pro` |
| Environment | `augur-pro`: cloned from `augur`, hf-libero removed, PYTHONPATH pointing to LIBERO-PRO, separate config `~/.libero_pro` (`scripts/setup_libero_pro.sh`); fix: `import gym` → `import gymnasium as gym` in `venv.py` (`env/libero_pro_gymnasium.patch`, affects type annotations only) |
| Suites | `libero_{spatial,object,goal,10}_swap`; task order identical to the originals (checked), so the LOG-001 split applies directly |
| Perturbation check | All 40 tasks have objects with swapped positions (2–4 objects, `env/libero_pro_index.csv`); none need excluding |
| Step limits | Same as the original suites (280/280/300/520), consistent with LIBERO-Plus |
| Sampling | From each task's 50 initial states, draw k by seed: pilot (12 dev tasks) k = 5, 60 episodes in total; main matrix (28 held-out tasks) k = 3, 84 episodes in total (`env/eval_plan_pro.csv`) |
| Floor gate | Position counts in the geometric family (the "if available, add" of LOG-003 Section 6) |

## 8. How the floor gate is computed (supplementing LOG-003 Section 6)

- "Mean success rate" = the **unweighted mean** of per-axis success rates. Appearance: camera, lighting, background, noise; geometric: robot initial state, object layout, LIBERO-PRO Position. Language is reported only.
- Episodes marked error are excluded from the denominator and listed separately.
- Implemented in `scripts/floor_gate.py`; if it fails, the pilot queue stops automatically.

## 9. Evaluation time re-estimate

- Measured (LOG-003): under perturbation about 30–36 s per episode (most fail and run to the step limit).
- Per pilot checkpoint: LIBERO-Plus dev 420 episodes + LIBERO-PRO 60 episodes ≈ 4.4 hours; 12 pilot checkpoints (6 conditions × 2 seeds) ≈ 53 hours.
- Vanilla LIBERO dev split (T0 curve, 120 episodes per checkpoint): about 20–26 minutes per checkpoint when run alone.
- Per main-matrix checkpoint: LIBERO-Plus held-out 588 episodes + LIBERO-PRO 84 episodes ≈ 6.2 hours. 13 conditions × 3 seeds is about 240 hours of evaluation, which **cannot be finished** on a single GPU before the 12-04 deadline.
- Handling: the main-matrix scope (conditions, number of seeds, episodes per cell) is registered separately after the pilot decision and before the main matrix starts, **decided only by the remaining time budget, without looking at any results other than the pilot's**; the extended abstract is based on the pilot plus whatever part of the main matrix can be completed.

## 10. License check

| Item | License | Use in this study |
|---|---|---|
| SmolVLM2-500M-Video-Instruct (VLM weights) | Apache 2.0 | Backbone |
| LeRobot (including SmolVLA code) | Apache 2.0 | Training and evaluation framework |
| LIBERO (code / data) | MIT / CC BY 4.0 | Training data and evaluation |
| LIBERO-Plus | MIT | Evaluation |
| LIBERO-PRO (code / data) | MIT / CC BY 4.0 | Evaluation |
| Something-Something v2 | Qualcomm Data License Agreement – Research Use (research only) | Pretraining; videos and extracted frames are not redistributed |
| RAFT-small weights (torchvision) | BSD-3-Clause | Optical-flow targets |
| EgoDex | CC BY-NC-ND | Not used |

## 11. Execution

- `scripts/make_pilot_queue.py --S <S> --t5_tt` generates the pilot queue; `scripts/run_queue.py` runs it in order, resumable after interruption, stopping on failure. **Only one job runs at a time** (see Section 13). Order: wait for the T0 curve evaluation to finish → T0 seed 0 evaluation on the pilot list and the floor gate (stop if it fails) → caches → smoke tests (100-step T3-TT fine-tune + 8-episode evaluation) → pretraining timing → automatic P by rule (`set_P`) → 3 pretrainings → the 5 foresight conditions of seed 0 (each evaluated right after training) → the 6 conditions of seed 1.
- Evaluation batch: 8 for both LIBERO-Plus and LIBERO-PRO (memory limit).
- The pilot decision rule follows LOG-001 Section 6 and is not changed here.

## 12. Pilot schedule (estimated, S = 30,000)

| Stage | Estimated GPU time | Estimated completion |
|---|---|---|
| T0 seed 0 pilot-list evaluation + floor gate | About 4.4 hours | 11-11 evening |
| Caches (1,393 remaining LIBERO episodes, 396,497 SSv2 frames), smoke tests, timing | About 6 hours | 11-11 late night |
| 3 pretrainings (P by rule) | 10–24 hours | 11-12 evening to 11-13 |
| 11 fine-tunings (7 TR about 8 hours each; 4 TT about 10 hours each) | About 96 hours | — |
| 11 pilot-list evaluations (about 4.4 hours each) | About 48 hours | — |
| Total (no buffer) | About 7 days | Seed 0 around 11-16; all around 11-19 to 11-21 |

## 13. Problems found during execution (early morning of 2026-11-11)

- After T0 training ended at 03:55, the curve evaluation and the caching started at the same time. Each simulation subprocess of the evaluation used about 2.2 GB of RAM (about 20 GB for 10 environments); together with the caching's video-reading subprocesses, free memory fell to about 1 GB and the system started swapping: caching stalled after episode 300, and the evaluation made no progress between 04:30 and 07:18. After the caching and queue were stopped at 07:14, the evaluation returned to normal speed. Evaluation results are unaffected (only delayed); the 300 cached episodes are kept and resumed on restart.
- The queue originally judged the curve evaluation finished by the existence of `curve.csv`, but that file is written row by row and would release too early; it now waits for the evaluation process to exit and checks for 48 rows (12 checkpoints × 4 suites).
- Conclusion: all evaluation, training and caching run strictly one at a time.
