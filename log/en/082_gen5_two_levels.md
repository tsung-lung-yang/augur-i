# LOG-082: gen-v5 and the two levels of a generalization-line success; follow-up seeds; correction of LOG-081 Section 5

> English version. The Chinese version is `log/082_gen5_two_levels.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-12 (UTC+8). Previous: LOG-081 (`prereg-v77`). The author agreed to the two levels at 19:39; the rest was decided by Claude on the author's delegation (19:11).
- At the time of writing, no run of LOG-081 or LOG-082 has a result. The commit command checks that `runs/x82` and the run directories below have no results.

## 1. Correction of LOG-081 Section 5 (deadlines)

- LOG-081 said that every la_guard deadline in December 2026 moves to 2027-01-08 23:59. `jobs.py` applied this to 39 jobs, 32 of which were finished jobs from 12/3–12/10.
- At 19:18 the author ran a fix that restored those 32 from the queue backup (`pilot2.jsonl.bak_1212_191744_p113`).
- **The rule in force:** only jobs that have not run are moved. These are r1_d1l_sel, b3_m_invarrc_t3tr_s1, r1_p1_train, r1_p1_n1, r1_p_mask0, r1_p_mask1 and b3_pathb_zpert_t3tt_s0.

## 2. gen-v5 = `gen5_fs03_t3tt`

- **Recipe:** the d1_gate recipe (T3 target, TT, `AUGUR_GATE=1`, `AUGUR_COND_DROPOUT=0.5`, init `runs/pretrain/t3_hr_s0`, 30,000 steps) with the foresight loss weight raised from 0.1 to **0.3** (`AUGUR_LAMBDA=0.3`).
- **Why this direction:** if the foresight target is what makes d1_gate generalize, more of it should help more. Together with the control (weight 0) and d1_gate (0.1), the three weights form a dose check.
- **Seed 0:** runs only if (X81-NOFS) d1_gate s0 − control s0 ≥ +2. It is queued before rep-v2, because the generalization line has no candidate and the repair line has one.
- **Seed 1:** runs only if gen-v5 seed 0 has a dev gain vs T0 ≥ +3.
- **Evaluation:** both seeds use the LOG-081 two-half evaluation with its early stop.

## 3. Two levels of a generalization-line success (registered before any gen-v5 result)

| Level | Dev (candidate) | Held-out (confirmed, after the stop) |
|---|---|---|
| **Related success** | (X82-CAND) gen-v5 two seeds, mean ≥ +3 and each ≥ +1 vs T0, **and** (X81-NOFS) seed 0 ≥ +2 | three held-out seeds, mean ≥ +3 and each ≥ +1 vs T0 (LOG-079), **and** the attribution holds on a second seed (control s1: d1_gate s1 − control s1 ≥ +2) |
| **Independent success** | the above **and** gen-v5 − d1_gate (same seeds, paired) ≥ +1 on average | the above **and** gen-v5's held-out mean − d1_gate's held-out confirmation mean ≥ +1 |

- **Related success** counts as a generalization-line success. The paper states that gen-v5 shares d1_gate's recipe and that the two lines show different things:
  - repair: the test-time harm is removed;
  - generalization: the foresight training signal is what makes the repaired policy generalize.
- **Independent success** adds the claim "more foresight, more generalization", which does not rest on the repair result.
- **One result, one line** (LOG-081) still holds. d1_gate stays a repair-line result, and gen-v5 is a different model.

## 4. Other follow-ups

- **rep-v2 seed 1** (`d1_gate_t5tt_s1`): LOG-081 said a passing rep-v2 is followed by seed 1 but queued no job; it is queued now. It runs only if (X81-REP2) rep-v2 s0 vs T0 ≥ +3. (X82-REP2-CAND) uses the same candidate rule as above.
- **Control seed 1** (`gcon_nofs_t3tt_s1`): runs now only if (X81-NOFS) is unclear (between 0 and +2). Otherwise it runs at confirmation time, as required by Section 3.
- **Confirmation after the stop** (2027-01-15): the jobs are queued then, from the candidates that exist.
  - gen-v5: held-out evaluations of seeds 0 and 1 (not seen yet, so they count), plus seed 2 trained and evaluated.
  - Control seed 1, if not run yet.
  - d1_gate: held-out seed 1, and seeds 2 and 3 trained and evaluated.

## 5. Queue

`x80_dr` (running) → `x80_ttt` → `x80_report` → `x81_nofs` → `x82_gen5_s0` → `x82_gen5_s1` → `x81_rep2` → `x82_rep2_s1` → `x81_report` → `x82_nofs_s1` → `x82_report` → the rest. Each new job checks its own condition and finishes "not-run" when the condition does not hold. Report: `runs/x82/report.txt`.

## 6. Predictions (independent estimates)

| Tag | Prediction |
|---|---|
| gen-v5 seed 0 runs ((X81-NOFS) ≥ +2) | 中, 40–50% |
| if it runs: gen-v5 seed 0 vs T0 ≥ +3 | 中, 40–50% |
| if it runs: (X82-CAND) | 中低, 30–40% |
| if it runs: (X82-IND) | 低, 15–25% |
| rep-v2 seed 1 runs ((X81-REP2)) | 中低, 25–35% |

## 7. Ledger

`log/versions.md` adds gen-v5 (`gen5_fs03_t3tt`).

Not changed: everything else (LOG-038, LOG-076 apart from LOG-081 Section 4.3, LOG-079, LOG-080, LOG-081).
