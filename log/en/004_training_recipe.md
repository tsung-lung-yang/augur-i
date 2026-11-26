# LOG-004: Training recipe registration (shared by all conditions) and how the T0 learning curve is run

> English translation of `log/004_training_recipe.md`. The Chinese original governs.

- Date: 2026-11-10 (UTC+8)
- Previous: LOG-003
- Status statement: as of this log, only a 200-step smoke test has been run (`runs/train/smoke_t0`, enters no decision). The T0 learning curve starts only after this log is committed.
- Difference from earlier logs: of the pending items in LOG-003 Section 7, this log handles the "training recipe" (a prerequisite for the S rule); S, pretraining budget, K, the human-video list, LIBERO-PRO, the evaluation-time re-estimate and the license check move to LOG-005, which must still be committed before training any condition other than T0.

---

## 1. Correction: mixed precision

- LeRobot's `--policy.use_amp=true` uses PyTorch's default CUDA autocast dtype, which is **fp16**. So all evaluations before 2026-11-10 (LOG-002 and the LOG-003 diagnostics) were actually fp16, not bf16 as LOG-002 stated. These were diagnostics only and enter no decision.
- From this log on, `scripts/train_augur.py` and `scripts/eval_mixed.py` call `torch.set_autocast_dtype("cuda", torch.bfloat16)` before LeRobot reads its config (environment variable `AUGUR_AMP_DTYPE`, default `bf16`). **All formal training and evaluation is bf16.**

## 2. Clarification: the dev / held-out split is an evaluation split

- The split in LOG-001 Section 5 only determines "which evaluation results may be used for design choices" (dev) and "which are used to decide hypotheses" (held-out).
- **Training data is not filtered by the split**: all conditions use the full `lerobot/libero` (1,693 demonstrations, 40 tasks). This is the standard LIBERO setup and matches the official SmolVLA. Perturbed evaluation variants (LIBERO-Plus/PRO) are not in the training data.

## 3. Training recipe (identical for all 13 conditions; additions for foresight conditions are registered in LOG-005)

| Item | Setting |
|---|---|
| Code | `scripts/train_augur.py` (LeRobot v0.6.1 `lerobot-train` plus three hooks) |
| Model | `--policy.type=smolvla --policy.load_vlm_weights=true`: VLM weights from `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, first 16 language layers; action expert trained from scratch (`lerobot/smolvla_base` not used) |
| Frozen | Vision encoder and VLM fully frozen (`train_expert_only=true`, LeRobot default); only LoRA is trainable |
| LoRA | `q_proj`, `k_proj`, `v_proj`, `o_proj` of the 16 VLM language layers, 64 projections; rank 16, alpha 32; A initialized Kaiming-uniform, B zero; 1,638,400 parameters; merged into the original weights at save time |
| Trainable parameters | 101,519,392 (action expert, state projection, LoRA) |
| Data | `lerobot/libero`, 256×256 images, two cameras, torchcodec decoding, 8 workers |
| Augmentation | Base recipe of LOG-003 Section 5 (`AUGUR_AUG=base`), run on GPU after LeRobot preprocessing. Implementation details: color jitter in the fixed order brightness, contrast, saturation, hue; state dropout sets the **normalized** state vector to 0, i.e., the dataset mean |
| Actions | Chunk 50; `n_action_steps` has no effect in training |
| Optimizer | AdamW, lr 1e-4, betas (0.9, 0.95), eps 1e-8, weight decay 1e-10, gradient clipping 10 (SmolVLA defaults) |
| LR schedule | Warm-up 1,000 steps, cosine decay over 30,000 steps to 2.5e-6, then constant (SmolVLA default). **The schedule does not depend on total steps**, so the learning-curve checkpoint at step s equals a run trained for only s steps |
| Batch | 32 (no gradient accumulation) |
| Precision | bf16 autocast |
| Seed | Per condition and seed index; the T0 learning curve uses seed 0 |
| Validation | `scripts/test_train_hooks.py` all pass (LoRA initial equivalence, merge equivalence, shift is a crop, state dropout measured at 29.6%); smoke test 200 steps, loss 2.07 → 1.06; saved checkpoint has no LoRA remnants, max difference of layer-0 `q_proj` vs original weights 0.0011; evaluation loading has no missing/unexpected keys |
| Measured | About 0.97 s per step; peak VRAM 8.7 GB |

## 4. T0 learning curve (executing the S rule of LOG-002 Section 5)

- Training: the recipe above, T0 (no foresight), seed 0, 60,000 steps, a checkpoint every 5,000 steps, output `runs/train/t0_curve_s0`. Estimated about 16 hours.
- Evaluation: after training, `scripts/eval_dev_vanilla.py` evaluates the 12 checkpoints in turn, each on dev-split vanilla LIBERO with 12 tasks × 10 initial states = 120 episodes (256 px, batch 10, `n_action_steps=5`, bf16). No perturbation axes are evaluated.
- S = the smallest step count (in 5,000-step increments) at which the success rate first reaches 95% of the curve's maximum, capped at 40,000 steps. S and the whole curve are written into LOG-005.
- The checkpoint at step S on the curve is used directly as the model under test for the "T0 floor gate" of LOG-003 Section 6 (since the schedule does not depend on total steps, it equals a T0 seed 0 trained for S steps).
- If the floor gate goes to the remedy (stronger augmentation), S is unchanged; T0 seed 0 is retrained for S steps with the stronger recipe and evaluated once more.
- The checkpoints of this curve are not used as the main-matrix T0; the main-matrix T0 is trained separately with S for 3 seeds.
