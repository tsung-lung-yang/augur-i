# LOG-003: Evaluation infrastructure, official SmolVLA diagnostic baseline, base augmentation recipe, and T0 floor gate

> English translation of `log/003_eval_infra_floor_gate.md`. The Chinese original governs.

- Date: 2026-11-10 (UTC+8)
- Previous: LOG-002
- Status statement: as of this log, no AUGUR condition has been trained. All success rates in this log come from the official checkpoint `HuggingFaceVLA/smolvla_libero`, on the dev split only, to validate the evaluation pipeline and check for floor effects.
- Differences from LOG-001/002 (deviations from registration, stated here):
  1. Of the items listed as pending in LOG-002 Section 6, this log handles only the LIBERO-Plus part of items 5 and 6 (LIBERO-Plus sampling, task names), plus the new base recipe and floor gate; S, pretraining budget, K, the human-video list, LIBERO-PRO settings and the license check move to LOG-004, which must still be committed before any non-smoke training.
  2. New Section 5 "Base augmentation recipe" and Section 6 "T0 floor gate". The motivation comes entirely from the official SmolVLA diagnostics (Section 3); no AUGUR condition's results had been seen.

---

## 1. Corrections and additions to LOG-002

- **Image size**: LOG-002 said "256 px", but the evaluations at the time actually used LeRobot's default 360×360. The training data `lerobot/libero` is 256×256, and LIBERO-Plus's noise perturbation (`plasma_fractal`) always produces 256×256 images and errors out at 360 px. **All formal evaluations are 256×256** (`--env.observation_height=256 --env.observation_width=256`, the `eval_plan.py` default).
- **LIBERO-Plus batch size**: each LIBERO-Plus sub-environment uses about 2 GB of RAM; 10 of them at 360 px used about 20 GB (WSL limit 23 GB). LIBERO-Plus evaluation uses **8 environments per batch**; vanilla LIBERO stays at 10.
- **Evaluation time**: under perturbation most episodes fail and run to the step limit; measured 29.6–36.0 s per episode (8 envs, 256 px), longer than LOG-002's estimate of about 18 s based mostly on successful episodes. Main-matrix evaluation time is re-estimated in LOG-004 (which needs LIBERO-PRO measurements); if needed, episodes per cell are adjusted, based only on the time budget and not on any result.

## 2. LIBERO-Plus evaluation infrastructure

- **Environment `augur-plus`**: cloned from `augur`. LIBERO-Plus fork `sylvestf/LIBERO-plus` commit `4976dc30`, loaded via `PYTHONPATH`; `hf-libero` removed; `LIBERO_CONFIG_PATH=~/.libero_plus`; robosuite 1.4.0 (same as `augur`; 1.4.1 showed no difference in diagnostics); 9.5 GB of extra assets in `libero/libero/assets` inside the fork.
- **Patch**: `env/libero_plus_numpy2.patch`, changing `np.float_` to `np.float64` on line 105 of `env_wrapper.py` (NumPy 2 removed the old name; numerically equivalent). This is the only such place in the whole fork and robosuite.
- **Variant index** `env/libero_plus_index.csv` (`scripts/plus_index.py`): all 10,030 variants map back to their original tasks; the index for `--env.task_ids` = classification file `id` − 1; 7 perturbation axes; at least 4 variants per (original task, axis).
- **Original task names** `env/libero_task_names.json` (`scripts/dump_libero_names.py`): 40 tasks; indices consistent with the split in LOG-001 Section 5.
- **Evaluation sampling list** `env/eval_plan_plus.csv` (`scripts/make_eval_plan.py`, seed 20261109): for each (suite, original task, axis), draw distinct variants and run 1 episode each; the pilot draws 5 on the dev split (420 episodes per checkpoint; 2 episodes reuse a variant), the main matrix draws 3 on the held-out split (588 episodes). All conditions evaluate the same variants, for paired comparison.
- **Evaluation runner**: `scripts/eval_mixed.py` replaces only LeRobot's `create_libero_envs`, so that sub-environments within one vector environment each load a different variant; everything else follows LeRobot's evaluation flow; video recording off by default; when a single batch errors, `CHUNK FAILED` is logged, that batch's episodes are marked error, and the rest continue. `scripts/eval_plan.py` runs per suite from the list and writes a `results.csv` with one row per episode. `AUGUR_DIAG_LANG` is for diagnostics only and must not be set in formal evaluations.
- **Validation** (official checkpoint, dev-split spatial):

| Test | Env | Image | Result |
|---|---|---|---|
| Runner, original task 1 × 5 initial states | augur | 360 | 4/5 |
| Runner, original tasks 1 and 4, 5 initial states each | augur | 256 | 6/10 |
| LIBERO-Plus language variants × 5, instruction overridden back to the original | augur-plus | 360 | 5/5 |
| Same 5 variants with the rewritten instructions | augur-plus | 360 | 0/5 |

  Conclusion: the LIBERO-Plus environment, the runner and 256 px all work; the official SmolVLA is extremely sensitive to instruction wording.

## 3. Official SmolVLA diagnostic baseline (not the H15 reference row)

Settings: `n_action_steps=5`, bf16, 256 px, 8 envs per batch, pilot list (12 dev tasks × 7 axes × 5 episodes = 420 episodes); 0 batches errored; 248 minutes.

| Axis | spatial | object | goal | libero_10 | All |
|---|---|---|---|---|---|
| Background | 7% | 13% | 0% | 0% | 3/60 |
| Camera | 0% | 0% | 0% | 0% | 0/60 |
| Language | 0% | 13% | 0% | 0% | 2/60 |
| Lighting | 0% | 7% | 0% | 0% | 1/60 |
| Object layout | 0% | 7% | 0% | 20% | 4/60 |
| Initial state | 0% | 0% | 0% | 0% | 0/60 |
| Noise | 0% | 0% | 0% | 0% | 0/60 |

- Split by difficulty, L1 to L5 are all near 0 (L1 2/68 in total); restricting difficulty cannot avoid the floor.
- This is not the H15 reference row: per LOG-002 Section 3, H15 uses official settings (SmolVLA `n_action_steps=1`) on the held-out split and is run separately later.
- Interpretation: the official SmolVLA scores about 60–80% on vanilla LIBERO and almost zero under any perturbation, consistent with "memorizing trajectories from scene and robot state". AUGUR's T0 has the same backbone and data and may also sit at the floor, which would make M1 unmeasurable.

## 4. Floor rule (applied when deciding M1–M4)

- For each target X and each perturbation axis a (held-out split): if T0, X-TR and X-TT **all have success rates below 5%** on a, then a is marked "floor" for X, excluded from X's M1 and M2 computations, and reported separately.
- If an entire family (appearance or geometric/task) is floor for a target, that target is excluded from the M1 interaction test, and this is stated in the results.
- The rule is the same for all targets and both modes.

## 5. Base augmentation recipe (identical for all 13 conditions)

Applies to every training stage that uses robot or human-video images (foresight pretraining, action fine-tuning):

- **Images** (sampled independently for each of the two cameras):
  - Random shift: pad 12 px on each side with edge pixels, then random-crop back to 256×256.
  - Color jitter: brightness 0.3, contrast 0.3, saturation 0.3, hue 0.05.
- **Robot state**: with probability p = 0.3 per sample, replace the whole state vector with 0 (state dropout).
- **Foresight targets are not augmented**: targets for T3 (latent), T4 (latent motion) and T5 (optical flow) are always computed from clean, unaugmented future frames and cached.
- **Input features are no longer cached**: since augmentation makes input images differ every step, the frozen vision encoder is computed online every step. The training throughput in LOG-002 (batch 32, about 38 samples/s) was measured under this setting; time estimates are unchanged.
- **Updated definition of T0-C**: T0-C = (base augmentation) + observation-consistency loss (backbone representations and action predictions of two augmented versions of the same observation must agree, RoVLA/RobustVLA style), with no prediction. The difference from T0 is still "with or without the consistency loss"; the H13 question is unchanged.

## 6. T0 floor gate (before the pilot, around 2026-11-16)

- Timing: after the T0 learning curve and S are done per LOG-002 Section 5, before the pilot.
- Procedure: evaluate T0 (seed 0, S steps) on the pilot list in `env/eval_plan_plus.csv` (dev split, 7 axes, 420 episodes). If LIBERO-PRO is available by then, add the dev-split Position axis.
- **Pass**: mean success rate over appearance axes (camera, lighting, background, noise) ≥ 10%, **and** mean success rate over geometric axes (initial state, object layout; plus LIBERO-PRO Position if available) ≥ 10%.
- **One remedy**: if it fails, switch the base recipe to a stronger version (24 px padding; color jitter 0.5/0.5/0.5/0.1; state dropout p = 0.5) for all conditions, retrain T0 and evaluate once more.
- **Stop**: if it still fails after the remedy, AUGUR-I does not run the pilot or main matrix (M1 cannot be measured); the extended abstract switches to option B or is withdrawn; write a one-page internal note.
- This gate looks only at T0 on the dev split, involves no test-time vs training-time or between-target comparison, and does not affect the M1–M4 or H decisions.

## 7. To be registered in LOG-004 (committed before any non-smoke training)

1. S (LOG-002 Section 5 rule).
2. Foresight pretraining steps and batch (identical across targets).
3. Number of foresight tokens K for the test-time versions.
4. Human-video subset list (SSv2 downloaded and extracted, 220,847 videos; whether EgoDex is used).
5. LIBERO-PRO environment, adapter, sampling list and episodes per cell.
6. Main-matrix evaluation time re-estimated from measured times, and any needed adjustment of episodes per cell.
7. License check: SmolVLA weights, SSv2, EgoDex, LIBERO-Plus, LIBERO-PRO.
