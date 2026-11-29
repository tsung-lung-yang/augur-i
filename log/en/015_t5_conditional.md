# LOG-015: Conditional T5 version (uncertainty-gated flow imagination), registered before O1 exists

> English version. The Chinese version is `log/015_t5_conditional.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-014 (`prereg-v9`, commit ef6d49b)
- Status statement: at the commit of this log, the O1 rerun (`o1r_*`, LOG-014 Section 1) has not finished, and `runs/o1/summary.json` does not exist. **No O1 result has been seen.** The condition below is therefore fixed before its input exists.
- Reason: T5 is the target hurt most by imagination. T5-TT is −8.8 against T0, while T5-TR is about −0.3. This suggests the harm comes from acting on inaccurate imagined flow, not from flow as a training signal (C4 for T5). If O1 shows that the true flow would help the actions, the C4 fix is worth one T5 run before the freeze.

---

## 1. The version

`c4_unc_t5tt_s0` is T5-TT with `AUGUR_UNC=1.0`. It is the uncertainty-gated imagination of LOG-011 (θ₀ = 0, τ = 0.05).

Other settings:
- `t5_hr` pretraining;
- seed 0;
- S = 30,000 steps;
- evaluated on the dev pilot list.

The switch is target-independent. The CPU test (`test_candidates.py`) exercised it with the t3 target; the t5 path differs only in the target, which is computed as in the registered T5 runs.

## 2. Condition (applied once by the job `t5slot`, `decide_round1.py --t5slot`)

The version runs only if `runs/o1/summary.json` reports that, for T5, the true future lowers the full-chunk action MSE by **≥ 10%** against the model's own imagination. This is the T5 counterpart of O1 (a).

Otherwise, including when O1 is missing, `t5slot` writes the value and ends without using the GPU.

## 3. Place in the queue

`t5slot` runs right after `slot1` and before the weight-space candidates. The T3 candidate slots and slot 1 keep their places, because T3 is the more promising target (M4).

Expected timing:

| Case | `t5slot` ends |
|---|---|
| The T3 candidate's seed 1 runs | ~2026-12-04 23:00, after the freeze; reported later |
| It does not run | ~12-04 10:00 |
| There is no T3 candidate | ~12-03 21:00 |

If `c4_unc_t5tt_s0` scores ≥ +3 over the T0 dev mean, its seed-1 version takes the next freed slot. This is the LOG-012 Section 3 rule, now also reading the early-slot markers.

## 4. Predictions (one seed, dev; screening only)

- The overall dev Plus mean is ≥ T5-TT s0 + 5. It recovers much of the −8.8.
- The initial-state axis is ≥ T5-TR s0 − 1.
- The mean learned weight w at the end of training is below 0.5.

Advancement follows LOG-008 Section 5.

## 5. Checks run before this commit

On synthetic files, `t5slot`:
- does nothing when O1 is missing or below 10%;
- runs `c4_unc_t5tt_s0` at 25%, with `AUGUR_TARGET=t5` and init `runs/pretrain/t5_hr_s0/final.pt`;
- a +6.0 result gives its seed-1 version to the next freed slot.
