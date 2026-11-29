# LOG-016: O1 result and its limitation; O2 (mixed-conditioning training) registered before it runs

> English version. The Chinese version is `log/016_o1_result_o2.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-015 (`prereg-v10`, commit bd8029b)
- Status statement. At the commit of this log:
  - **O1 has been run and seen** (Section 1).
  - The conditional analysis for T5 is running; its T2 and T3 parts are done but have **not** been looked at.
  - The candidate slots, round 1 and O2 have produced no result.

---

## 1. O1 result (LOG-010 Section 3; LOG-008 Section 6-4)

Full-chunk action MSE on 2,048 validation rows, the same fixed noise in every condition:

| | own | true | off | shuffled |
|---|---|---|---|---|
| T2-TT s0 | **0.405** | 0.440 | 0.491 | 0.560 |
| T3-TT s0 | **0.399** | 0.435 | 0.464 | 0.502 |
| T5-TT s0 | **0.405** | 0.434 | 0.623 | 0.775 |

The true future gives a **higher** error than the model's own imagination, by 8.5%, 9.0% and 7.0%.

Imagination error (own vs true, cosine distance): T2 0.029, T3 0.012, T5 0.268.

Registered predictions:
- (a) not shown: the true future is worse, not ≥ 10% better.
- (b) not shown.
- (c) holds: own is better than shuffled for all three, and off is also clearly worse.
- LOG-015 condition (T5 reduction ≥ 10%) not met: `t5slot` will not run.
- LOG-011 rule 2 now has neither input: the instruction test did not hold, and O1 (b) is false.

The report's column "true vs own … % lower" prints a negative value when true is worse. The wording is the report's; the sign is as described here.

## 2. Limitation of O1 (an error of design, stated as such)

The TT models were trained conditioned on their own imagination only. Conditioning them on the true future at test time is a shift of their input. O1 therefore measures **how sensitive the action expert is to changes in its conditioning**. It does not measure whether accurate foresight would help.

The registration did not separate these two questions. The result is reported against its registered predictions, and this limitation is stated wherever O1 is used.

Exploratory reading, after the result: the action expert is very sensitive to small changes in its conditioning. For T3, a change of 0.012 in cosine distance raises the action error by 9%. Under LIBERO-Plus perturbations the imagination departs further from its usual distribution. This offers a mechanism for the TT harm: the expert is fragile to its conditioning, not merely given inaccurate imagination. It is a reading, not a tested claim.

## 3. O2: does accurate foresight help once the expert has learned to use it?

### 3-1. Model

`o2_t5mix_s0` is T5-TT, `t5_hr` pretraining, seed 0, S = 30,000, with `AUGUR_MIX_TRUE=0.5`.

In training, each sample whose 1 s future exists is conditioned on its **true** future target with probability 0.5, and on its own imagination otherwise. The foresight loss still uses the imagination. Evaluation is unchanged: the model always conditions on its own imagination.

T5 is chosen because its own imagination is far from the truth (0.268). If accurate foresight carries value, T5 shows it most clearly. For T3 the gap is too small to show it.

### 3-2. Test

`o1_test.py` on this model, on the same rows, with the same noise and the same four conditionings as O1 (`runs/o2/t5mix_s0`). The report is `scripts/o2_report.py`.

### 3-3. Predictions (full-chunk action MSE)

- **(a)** true ≤ 0.9 × own.
- **(b)** true ≤ 0.9 × off (accurate foresight beats none).
- **(c)** own ≤ off (mixed training did not make the model's own imagination useless).

All three are exploratory, one seed. O2 is an analysis, not a candidate method, and it is not evaluated in closed loop before the freeze.

### 3-4. Use

- If (a) and (b) hold, accurate foresight has value. "Make the imagination more accurate" becomes a direction for after 2026-12-05: a shorter horizon for flow, and flow combined with a semantic target.
- If they do not hold, the D line concentrates on reducing the expert's dependence on the imagination (`d1_gate`, C4).

### 3-5. Place in the queue

Jobs, in order:
1. `test_o2`: CPU test `scripts/test_o2.py`, alone in the queue;
2. `train_o2_t5mix_s0`: runs only if the test passed;
3. `o2_run` (`o1_test.py`);
4. `o2_report`.

They are inserted after `choose_candidate` and before `cslot1`. The candidate's slots move about 10 h later. If the candidate runs both seeds, slot 1 then ends after the freeze.

## 4. Conditional plan for flow accuracy (promised after O1)

The two follow-ups discussed on 2026-11-29 are not started now:
- shorter-horizon flow;
- flow combined with a semantic target.

Their O1-based conditions failed, for the reason in Section 2. They are reconsidered only if O2 (a) and (b) hold.

## 5. Checks

`scripts/test_o2.py` (CPU; runs in the queue before training) checks:
- with p = 1, valid samples are conditioned on the true target and others on their own imagination;
- the foresight loss is unchanged;
- with p = 0, the registered path is unchanged;
- evaluation is unchanged;
- the setting is recorded.

`o2_report.py` was run on synthetic rows.
