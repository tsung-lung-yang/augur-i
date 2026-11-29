# LOG-030: Conditional C-line seeds before the freeze (an early slot 2, T0-C seed 1)

> English version. The Chinese version is `log/030_cline_conditional_seeds.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-30 (UTC+8)
- Previous: LOG-029 (`prereg-v24`, commit b70da54)
- Status statement. At the commit of this log:
  - No remedy, S4, T0-C, E1, TT_OFF or in-distribution result exists.
  - The commit command refuses to run if the done file of `eval_m_invar_t3tr_s0` or `runs/s4/report.txt` exists.

---

## 1. Two gaps in the LOG-028 order

1. Slot 1 replicates one remedy only. If a second C-line remedy also passes seed-0 screening, its seed 1 sits in slot 2, which runs after the freeze.
2. T0-C has seed 0 only. C-ok compares a remedy's two-seed mean with it, and the seed SD is about 2.6 points.

## 2. Two conditional jobs right after `slot1`, before the D-line (`scripts/cline_extra.py`)

| Job | Runs only if | Otherwise |
|---|---|---|
| `slot2early` | slot 1 has decided; slot 2's allocated item is the seed-1 replication of `m_invar`, `m_invarrc` or `m_drift`; its seed-0 run is ≥ +1.5 above T3-TR s0 on the same episodes; at least 16 h remain before the freeze | writes `not-run` |
| `t0c1slot` | a C-line remedy is ADVANCED (LOG-008 Section 5: two-seed mean ≥ +3 over the T0 dev mean and each seed ≥ +1); at least 15 h remain before the freeze | writes `not-run` |

Details:
- `slot2early` runs `decide_round1.py --slot 2`, which is unchanged. The later `slot2` job then finds its marker and is skipped.
- The +1.5 condition is there because all three C-line remedies are T3-TR runs, and T3-TR s0 is already +3.5 over the T0 mean on dev. Passing the T0-based screen alone may only mean "not broken".
- `t0c1slot` trains and evaluates T0-C exactly as `train_t0c_s0` / `eval_t0c_s0`, with `--seed=1`.
- If either job runs, the D-line jobs after it (`d1_gate` seed 0, C4 seed 0) may end after the freeze. They are then reported as post-freeze results.

## 3. Rule change (LOG-022 Section 2-1)

If T0-C seed 1 exists at the freeze, **C-ok** compares the remedy's two-seed dev Plus mean with the **two-seed** mean of T0-C. Otherwise it uses T0-C seed 0, as before.

## 4. Checks before this commit

Run on synthetic result files in a dry mode. `slot2early` writes not-run in each of these cases:
- no slot-1 decision;
- slot 2 holding a non-C-line item;
- a seed-0 gain below +1.5 over T3-TR s0;
- too little time before the freeze.

It runs when the condition holds. `t0c1slot` writes not-run when no remedy is ADVANCED or time is short, and runs when one is ADVANCED.

## 5. Not changed

- Every prediction and the remaining rules.
- No job is removed.
