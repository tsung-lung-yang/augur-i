# LOG-034: Conditional seed 1 of the TT invariance run, its imagination shift, and the in-distribution cost of invariance

> English version. The Chinese version is `log/034_dline_extras.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-30 (UTC+8)
- Previous: LOG-033 (`prereg-v28`, commit 67ed5df)
- Status statement. At the commit of this log:
  - Seen: `m_invar_t3tr_s0` and S4.
  - No result yet: TT_OFF, S5, S4k, invarrc, T0-C, `m_invarrc_t3tt_s0`, in-distribution, E1, slot 1, d1_gate.
  - The commit command refuses to run if the done file of `eval_ttoff_t3_tt_s0` exists.

---

## 1. Additions

| Job | Where | What | Registered prediction |
|---|---|---|---|
| `s5_m_invarrc_t3tt_s0`, `s5_report3` | right after `eval_m_invarrc_t3tt_s0` | S5 (LOG-032 Section 3-1) on the TT invariance model, about 5 min | **(S5-c)** its normalised RandConv-view shift is ≥ 30% below T3-TT s0's |
| `ttinv1slot` (`scripts/dline_extra.py --ttinv1`) | right after `slot1`, before `dslot1` | seed 1 of `m_invarrc_t3tt`, same settings with `--seed=1`, about 17 h | see 1-1 |
| `indist_m_invar_t3tr_s0`, `indist_m_invarrc_t3tr_s0`, `indist_invar_report` | after `dslot2` | vanilla LIBERO goal + spatial, real instruction, the same 100 episodes as the instruction test (LOG-009), about 1 h each | see 1-2 |

### 1-1. `ttinv1slot`

- It runs only if `m_invarrc_t3tt_s0` met both of its LOG-032 predictions against T3-TT s0 on the same dev episodes (appearance family ≥ +3 and geometric ≥ −2), and at least 17 h remain before the freeze. Otherwise it records `not-run`.
- Prediction for seed 1:
  - appearance family ≥ +3 and geometric ≥ −2;
  - the reference is T3-TT s1 if its dev results exist, otherwise T3-TT s0.
- If it runs, `d1_gate` probably ends after the freeze and is then reported as a post-freeze result.

### 1-2. In-distribution cost

- Each of `m_invar_t3tr_s0` and `m_invarrc_t3tr_s0` is ≥ T3-TR s0 − 5 points (exploratory, one seed).
- These jobs follow d1_gate. They end before the freeze only if neither `ttinv1slot` nor `dslot2` runs.

## 2. Considered and not added before the freeze

| Item | Reason |
|---|---|
| Closed-loop direction check of path B (LOG-027 Section 5) | The perturbation size needs calibration, and it needs S4k first |
| Closed-loop test of mixed true/own training | The model's own imagination improved by only about 1% (O2), and it is on T5 |
| Colour-view TT invariance | Colour jitter hardly harms (S2) |
| Path C's oracle test | Needs simulator state save and restore; too risky in four days |

## 3. Checks before this commit

All on synthetic inputs:
- `dline_extra.py` (dry mode):
  - runs when both seed-0 predictions hold;
  - records not-run when the geometric family is −3.3;
  - records not-run when results are missing;
  - records not-run when time is short.
- `indist_invar.py` reports the difference and the verdict, and marks a missing model as missing.
- The `s5_shift.py` report prints S5-c.

## 4. Not changed

- Every earlier prediction and rule.
- No job is removed.
