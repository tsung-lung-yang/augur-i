# LOG-017: Fragility of the action expert, S1 sensitivity test, and d1_gate run early

> English version. The Chinese version is `log/017_fragility.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-016 (`prereg-v11`, commit a4b8e52)
- Status statement. At the commit of this log:
  - O1 has been seen (LOG-016 Section 1).
  - The conditional analysis is still running, and its finished parts have not been looked at.
  - S1, O2, d1_gate, the candidate slots and round 1 have produced no result.
- Reason: O1 suggests that the action expert reacts strongly to small changes in its conditioning (LOG-016 Section 2). Two things follow:
  - test this directly (S1);
  - run the registered remedy that reduces dependence on the imagination (`d1_gate`, LOG-008 Section 6-4, LOG-009 Section 3-1) now. It would otherwise run only if the D-line signal of LOG-009 Section 2 held.

  The motivation comes from a result already seen. Both are therefore exploratory, but their predictions are fixed here, before their own results.

---

## 1. S1: sensitivity curve (`scripts/s1_sensitivity.py`)

### 1-1. Setup

The rows, fixed action noise and pipeline are those of O1 (1,024 rows). The model's own imagined future z is perturbed:

z' = z + s · sd(z) · ε, with ε fixed per batch and level, and s ∈ {0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.8}.

For each row and level, two quantities are recorded:
- the achieved cosine distance d = foresight_error(z', z);
- the action MSE, over the full chunk and over the first 5 steps.

### 1-2. Models

- T2-TT, T3-TT and T5-TT seed 0, run now;
- `d1_gate_t3tt_s0`, after it is trained (Section 2).

### 1-3. Predictions

- **(S1-a)** For T2-TT and T3-TT, the action MSE at d = 0.02 (linear interpolation) is ≥ 5% above s = 0.
- **(S1-b)** For `d1_gate_t3tt_s0`, that increase is at most half of T3-TT's.

S1-b is the mechanism check: does the remedy make the expert less fragile?

## 2. d1_gate now (`decide_round1.py --early`)

### 2-1. Runs

The version is the one registered in LOG-009 Section 3-1: T3-TT, zero-initialised gate, conditioning dropout 0.5, seed 0, S = 30,000, dev evaluation.

- **`dslot1`** runs it now.
- **`dslot2`** runs its seed-1 version only if seed 0 scored ≥ +3 over the T0 dev mean.

A version already run this way is not allocated again in the freed slots.

### 2-2. Predictions

These come in addition to those of LOG-008 Section 6-4, against T3-TT s0 and T3-TR s0 on dev:
- **(G1)** the initial-state axis is ≥ T3-TR s0 − 1 (TT no longer below TR there);
- **(G2)** the overall mean is ≥ T3-TT s0 + 3.

Advancement follows LOG-008 Section 5.

## 3. Order

After `choose_candidate`, the jobs run in this order:

1. `s1_t2`, `s1_t3`, `s1_t5`, `s1_report`;
2. O2 (LOG-016);
3. `dslot1`, `s1_d1gate`, `s1_report_gate`, `dslot2`;
4. the candidate slots `cslot1`, `cslot2`;
5. as before.

If a candidate is selected, it moves about 13 h later and slot 1 ends after the freeze. If none is selected (rules 1–2 both need inputs that are still pending, and rule 2 can no longer hold), the candidate slots do nothing and slot 1 ends before the freeze.

## 4. Checks run before this commit

On synthetic files:
- the S1 report interpolates the increase at d = 0.02 and applies S1-a and S1-b;
- `--early` runs the item and writes its marker;
- `--if_pass` skips the seed-1 run below +3 and runs it at +6.0;
- a version run early is removed from the allocation.
