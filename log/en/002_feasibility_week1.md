# LOG-002: Week-1 feasibility measurements and evaluation-setting registration

> English translation of `log/002_feasibility_week1.md`. The Chinese original governs.

- Date: 2026-11-09 (UTC+8)
- Previous: LOG-001 (`prereg-v1`)
- Status statement: as of this log, no AUGUR condition has been trained. All success rates below come from the official checkpoint `HuggingFaceVLA/smolvla_libero`, run only on dev-split libero_spatial task 1, to check the pipeline and timing; they enter no decision.
- Difference from LOG-001 Section 8: LOG-001 said the training budget, episode counts, K and the human-video list would all be in LOG-002. This log first registers the evaluation settings, episodes per cell, and the "decision rule for training steps"; the pretraining budget, K, the human-video list, and the perturbation sampling seeds for LIBERO-Plus/PRO are left to LOG-003, which must still be committed before any non-smoke training.

---

## 1. Hardware and environment

- Hardware: RTX 4080 Laptop 12 GB; 24 CPU threads; WSL2 with 23 GB RAM.
- Conda environment `augur` (cloned from the `lerobot` environment): Python 3.12.14, torch 2.11.0+cu130, transformers 5.5.4, peft 0.21.2, timm 1.0.31.
- LeRobot: v0.6.1, commit `7e241bd6`, a separate clone at `~/augur/code/lerobot`, installed in editable mode; no source code shared with elevate-i.
- LIBERO: hf-libero 0.1.4, robosuite 1.4.0, MuJoCo 3.8.1; official task order `[0..9]`; config file `~/.libero/config.yaml`.
- Video decoding: torchcodec using system FFmpeg 6.1.1 (apt).
- Known miscellany: the environment also contains conda-forge `ffmpeg 9.0.2` and the `libegl`/`libgl` it pulled in; torchcodec does not use it (it supports FFmpeg 4–8 only). A conda downgrade failed (pip had already changed `packaging` and `setuptools`), so it is kept. Rendering time is the same before and after the install (d3d12 cameras, 78.1 → 80.1/80.8 ms per step); judged to have no effect.
- Frozen records: `env/augur_conda_explicit.txt`, `env/augur_pip_freeze.txt`, `env/lerobot_commit.txt`. From this log on, no package in the `augur` environment is upgraded; any necessary change gets a new LOG.
- Dev-split libero_spatial task 1: `pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate`. The remaining split task names are listed in LOG-003.

## 2. Measurements (official checkpoint, dev-split spatial task 1)

### 2-1 Evaluation speed

| Setting | Episodes | Successes | Seconds per episode (eval_ep_s) |
|---|---|---|---|
| 1 env, fp32, n_action_steps=1, EGL default | 2 | 2 | 117.1 |
| 10 envs, bf16, n_action_steps=1, EGL default | 10 | 8 | 36.6 |
| 10 envs, bf16, n_action_steps=5, EGL default | 10 | 8 | 18.5 |
| 10 envs, bf16, n_action_steps=5, d3d12 | 20 | 15 | 13.9 |
| 20 envs | — | — | WSL out of memory (23/23 GB), aborted |

- Official checkpoint settings: `chunk_size=50`, `n_action_steps=1`, `num_steps=10`, `n_obs_steps=1`.
- Time breakdown of one episode (cProfile, 1 env): model inference about 61 s, rendering about 15 s, Hugging Face connections about 14 s (later eliminated with `HF_HUB_OFFLINE=1`).
- VRAM during inference about 2.9–3.1 GB.

### 2-2 Simulator-only timing (`scripts/profile_env.py`, 100 steps)

| Setting | Per step |
|---|---|
| Physics only | 10.7 ms |
| Two cameras at 256 px, EGL default | 122.9 ms |
| Two cameras at 256 px, `GALLIUM_DRIVER=d3d12` | 78.1 ms |

### 2-3 Training throughput (proxy measurement: LeRobot built-in SmolVLA, `load_vlm_weights=true`, 60 steps, `lerobot/libero`)

| Batch | Per step | Samples/s | Peak VRAM |
|---|---|---|---|
| 8 | 0.26 s | 30 | 4.3 GB |
| 16 | about 0.46 s | about 34 | 6.2 GB |
| 32 | 0.83 s | 38 | 8.6 GB |

- After warm-up, `data_s` is about 0.01 s; data loading is not the bottleneck.
- Training data `lerobot/libero`: 1,693 demonstrations, 273,465 frames, 10 fps.

## 3. Registered: evaluation settings (identical for all AUGUR conditions)

1. `n_action_steps=5`; `--policy.use_amp=true` (bf16); `--eval.batch_size=10`.
2. Rendering: `MUJOCO_GL=egl`, `GALLIUM_DRIVER=d3d12`, images at 256 px, the same two cameras as the official LIBERO setup.
3. `HF_HUB_OFFLINE=1`; evaluation seed is LeRobot's default 1000, with fixed initial states for paired evaluation.
4. Official checkpoints in the cross-method reference row (H15) use their own official settings (e.g., SmolVLA LIBERO uses `n_action_steps=1`), noted in the table.

## 4. Registered: episodes per cell and evaluation scope

- One cell = (task, axis).
- **Main matrix**: 28 held-out tasks, 3 episodes per cell.
  - T0, -TR/-TT of T2–T5, TW-S, final design: LIBERO (in-distribution), LIBERO-Plus 7 axes, LIBERO-PRO 5 axes.
  - T3-R, T5-R, T0-C: LIBERO and LIBERO-Plus 7 axes (H1, H3, H13 use only these).
- **Pilot**: 12 dev-split tasks, LIBERO-Plus 7 axes plus LIBERO-PRO Position, 5 episodes per cell (the pilot has fewer seeds, so more episodes reduce noise in the gate decision).
- Estimated GPU time (about 18 s per episode, including a 1.3× factor for long tasks): main matrix about 8–9 days; pilot about 1 day.
- Statistical basis for episodes per cell: M1 compares the mean difference between two families of axes. Per condition, each family has about 4 axes × 28 tasks × 3 episodes × 3 seeds ≈ 1,000 episodes, enough under paired evaluation to estimate differences of a few percentage points.

## 5. Registered: training settings and the rule for the number of steps

- Effective batch size for action fine-tuning is always 32. Conditions that do not fit in VRAM use 16 × gradient accumulation 2, noted in the results table.
- All conditions use the same number of action fine-tuning steps, denoted S.
- **Rule for S**:
  1. Use AUGUR's own T0 implementation (the same code as the other conditions, with foresight turned off), seed 0, trained to 60k steps.
  2. Every 5k steps, evaluate only on **dev-split in-distribution LIBERO** (12 dev tasks across 4 suites, 10 episodes per task); no perturbation axes are evaluated.
  3. S = the smallest step count at which the success rate first reaches 95% of the curve's maximum, capped at 40k steps.
  4. Only after S is written into LOG-003 and committed may any foresight condition be trained.
- Rationale: S is determined only by the no-foresight control on in-distribution data and is unrelated to the M1–M4 and H comparisons.
- This T0 curve run is not used as the main-matrix T0 result; the main-matrix T0 is retrained with S for 3 seeds.

## 6. Still to register (LOG-003, must be committed before training)

1. S (by the Section 5 rule).
2. Foresight pretraining steps and batch (identical across targets).
3. Number of foresight tokens K for the test-time versions.
4. Human-video subset list (SSv2 video IDs; whether EgoDex is used).
5. Perturbation-variant sampling rules and seed lists for each axis of LIBERO-Plus and LIBERO-PRO; their separate conda environments and `LIBERO_CONFIG_PATH`.
6. Names of all 40 tasks in the dev and held-out splits.
7. License check: SmolVLA weights, SSv2, EgoDex, LIBERO-Plus, LIBERO-PRO.
