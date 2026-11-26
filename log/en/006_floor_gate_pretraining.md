# LOG-006: Floor-gate result, P, pretraining record, and correction of the foresight-error definition

> English translation of `log/006_floor_gate_pretraining.md`. The Chinese original governs.

- Date: 2026-11-12 (UTC+8)
- Previous: LOG-005 (`prereg-v2`)
- Status statement: at the commit of this log, of the three pretrainings, t3_hr and t3_r are finished and t5_hr is running; **there are no fine-tuning or evaluation results for any foresight condition**. The only closed-loop result is T0 (floor gate).

---

## 1. T0 floor gate (LOG-003 Section 6, LOG-005 Section 8)

Results of T0 seed 0 (curve checkpoint 030000) on the pilot list; 0 errors, no `CHUNK FAILED` in any suite's log:

| Family | Axis | Successes | Success rate |
|---|---|---|---|
| Appearance | Lighting | 34/60 | 56.7% |
| | Background | 30/60 | 50.0% |
| | Camera viewpoint | 11/60 | 18.3% |
| | Sensor noise | 11/60 | 18.3% |
| Geometric | Object layout | 29/60 | 48.3% |
| | Robot initial state | 10/60 | 16.7% |
| | LIBERO-PRO Position | 0/60 | 0.0% |
| Report only | Language rewrite | 7/60 | 11.7% |

- Appearance mean 35.8%, geometric mean 21.7%, both ≥ 10%: **pass** (`runs/eval/pilot/t0_s0/floor_gate.json`).
- LIBERO-PRO Position is 0%. The floor rule (LOG-003 Section 4) excludes an axis only if T0, X-TR and X-TT are all below 5% on the held-out split, so nothing is done for now; this axis is evaluated and reported as usual.
- These numbers are also the pilot results for T0 seed 0.

## 2. Pretraining steps P (rule of LOG-005 Section 3)

- `pretrain_timing` (200 steps, batch 64, run alone): 1.886 s per step. 20,000 × 1.886 s = 10.5 hours > 8 hours → **P = 10,000** (applied automatically by the queue's `set_P`).

## 3. Smoke tests and pretraining record

- `smoke_ft_t3_tt`: a 100-step T3-TT fine-tune (no pretraining) completed within LeRobot's full training flow, was saved, loaded with `eval_mixed.py` and evaluated for 8 episodes without errors.
- Pretraining (P = 10,000, batch 64):

| Run | Time | Final validation loss LIBERO | Final validation loss SSv2 |
|---|---|---|---|
| t3_hr_s0 | 5.48 h | 0.0166 | 0.0749 |
| t3_r_s0 | 5.22 h | 0.0139 | 0.2100 |
| t5_hr_s0 | [running] | — | — |

- t3_hr's validation loss decreases monotonically with steps on both sources (1,000 steps 0.0290/0.0993 → 10,000 steps 0.0166/0.0749); no sign of overfitting.
- Note: T3 targets are produced by each model's own EMA LoRA, so different pretrainings have different target spaces; losses in the table **cannot be compared directly across runs** and are recorded only. The effect of human video is decided only by the pre-registered closed-loop comparison T3-TR vs T3-R.

## 4. Correction of the foresight-error definition (before any foresight-condition result)

- Observation: at step 200 of the timing run, T3's foresight error (cosine distance between ẑ and the target) had already fallen to 0.045 (LIBERO) and 0.076 (SSv2). The T3 target is a VLM hidden state after LayerNorm, which contains a large component that is roughly the same across all frames; predicting only that common component already gives a small raw cosine distance, so the raw definition barely measures per-sample prediction quality and is unsuitable for M2 (foresight accuracy predicting the gain).
- **Correction: the primary foresight error becomes the "centered cosine distance"**: for each model, first compute the mean target m̄ (one per foresight token) with that model's own target function on a fixed set of 2,000 LIBERO training rows (drawn from the valid rows with seed 20261109, identical for all models), then compute 1 − cos(ẑ − m̄, z − m̄), averaged over the K tokens. T5 targets are already standardized per source with a mean near 0; the same definition is applied for consistency.
- The raw cosine distance becomes a secondary metric and is reported.
- This correction changes only the definition of the metric used in analyses such as M2; it does not change any training, evaluation or decision rule; it was decided when no foresight condition had any fine-tuning or evaluation result.

## 5. Measured times (replacing the estimates of LOG-005 Sections 9 and 12)

| Item | Measured |
|---|---|
| T0 curve evaluation (vanilla LIBERO, 120 episodes per checkpoint, run alone) | 20–26 minutes per checkpoint |
| Pilot-list evaluation: LIBERO-Plus 420 episodes | 3.47 hours |
| Pilot-list evaluation: LIBERO-PRO 60 episodes | 0.29 hours |
| Caches: remaining 1,393 LIBERO episodes / 50,000 SSv2 clips | 0.77 / 1.46 hours |
| Pretraining (each) | About 5.2–5.5 hours |

- Revised pilot schedule: pretraining finishes around 11-12 10:30; the 5 foresight conditions of seed 0 around 11-15; the 6 conditions of seed 1 finish around the morning of 11-18, followed immediately by the decision per LOG-001 Section 6.
