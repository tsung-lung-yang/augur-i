# LOG-019: Conditional-analysis and S1 results; C4 run as an exploratory deviation; S2 path decomposition; gating ceiling B

> English version. The Chinese version is `log/019_imagination_error.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-018 (`prereg-v13`, commit 48f8f12)
- Status statement. At the commit of this log:
  - **The conditional analysis has been seen** (Section 1).
  - **S1 has been seen** (Section 1b).
  - The CPU test of O2 has passed, and O2 is training.
  - C4, S2 and analysis B have not run.

---

## 1. Conditional analysis (LOG-010 Section 2): result

The same-outcome rate against the pilot runs was 99.8% for T3 and 98.8% for T5, so logging does not change the episodes.

| | E3 (a) | E3 (b) | E4 (low-error half TT − TR) |
|---|---|---|---|
| T3-TT | not shown (initial-state axis ranks 3/7, below the others) | **holds**: TT − TR −20.0 in the high-error half vs −6.7 in the low-error half | **not shown**: −1.9 [−8.6, +4.8], threshold −1 |
| T5-TT | **holds** (+0.144) | not shown | **holds**: +1.4 |
| T2-TT | not shown | no TR dev run | no TR dev run |

### 1-1. Observations (exploratory)

- For all three targets, err_early is higher in failed than in successful TT episodes: T2 0.154 vs 0.120, T3 0.032 vs 0.022, T5 0.344 vs 0.176.
- The axes with the largest imagination error (sensor noise, camera viewpoints) have the lowest TT success.
- The error grows during the episode for all three targets.

These are associations, and a hard scene can cause both the error and the failure. They are not causal claims.

### 1-2. LOG-011 rule

Rule 1 needs both E3 (b) and E4 for T3, and E4 failed. Rule 2 has no input left. `choose_candidate` therefore selected nothing (`item: null`). Rule 3 is applied at slot 1, as registered.

## 1b. S1 (LOG-017 Section 1): result

Action-MSE increase when the imagined future is perturbed by isotropic noise:

| cosine distance | T2-TT | T3-TT | T5-TT |
|---|---|---|---|
| 0.02 | +0.1% | +0.4% | — |
| ≈ 0.07 | +0.4% | +0.3% | — |
| ≈ 0.22 | +2.0% | +2.4% | — |
| 0.32 / 0.50 / 0.65 | — | — | +2.8% / +7.4% / +13.5% |

**S1-a is not shown** for T2 or T3. In O1, replacing the imagination with the true future (cosine distance 0.012 for T3) raised the action MSE by 9%. Random noise of twice that size raises it by 0.4%.

The exploratory "fragile expert" reading of LOG-016 Section 2, which says the expert is sensitive to any change, is therefore **not supported**.

Revised exploratory reading: the expert ignores most directions of its conditioning, and is sensitive only to specific, structured differences. Such a difference is what separates its own imagination from the true future, perhaps the model's own intended motion. This reading is tested by S2 (Section 3).

S1-b (`d1_gate`) still runs as registered. Both curves are near flat at d = 0.02, so it has little power, and it is reported without weight.

## 2. C4 run anyway, as an exploratory deviation

### 2-1. Deviation

The registered rule did not select C4. Having seen Section 1, we run it nonetheless. This is a **deviation from LOG-011**, decided after seeing its inputs. C4's result is reported as exploratory: it is never presented as a pre-registered method selection.

Reasons:
- E3 (b) holds for T3, and E4 missed its threshold narrowly with a wide interval.
- The error–failure association appears for all three targets.
- The two candidate slots that the rule left empty (about 26 h) fit C4 without moving anything else past the freeze.

### 2-2. Runs

- `c4slot1` runs `c4_unc_t3tt_s0`, as defined in LOG-011, **only if S2-a holds for T3** (Section 3): at least 25% of the harm passes through the imagination, read from `runs/s2/summary.json`. This condition is fixed here, before S2 exists. Without it, after S1, C4 would have no shown path to act on. If the condition fails, or S2 is missing, `c4slot1` does nothing and `c4slot2` follows (seed 0 absent, so seed 1 does not run).
- `c4slot2` runs its seed-1 version only if seed 0 is ≥ +3 over the T0 dev mean.

They take the place of `cslot1` / `cslot2` in the queue; those two do nothing, since no candidate was selected. The predictions are those of LOG-011 Section 3 for C4, fixed before C4's result exists.

## 3. Test A dropped; S2 path decomposition instead (`scripts/s2_paths.py`)

### 3-1. Why test A was dropped

Test A, as first written in this log before it was committed, added isotropic noise (s = 0.2, d ≈ 0.02) to the imagination in closed loop. S1 shows such noise barely changes the actions, so A could not test whether imagination shifts cause failure. It is not run.

The switch `AUGUR_ZNOISE` remains in the code, off by default, and unused.

### 3-2. S2 setup

S2 uses the same rows, action noise and pipeline as O1 (1,024 rows). Three appearance views of both cameras are generated once with fixed seeds, as in E1:
- colour jitter;
- RandConv;
- pixel noise with sd 0.03.

For each view there are four conditions, with the same noise:
- **clean**: clean images, own imagination;
- **full**: perturbed images, imagination from the perturbed images;
- **z_only**: clean images, imagination from the perturbed pass;
- **img_only**: perturbed images, imagination from the clean pass.

The share of the harm that passes through the imagination is (z_only − clean) / (full − clean).

### 3-3. Predictions

- **(S2-a)** For T3-TT and T5-TT, this share is ≥ 25% (mean over the views).
- **(S2-b)** For each of T2, T3 and T5-TT, full > clean for at least 2 of the 3 views.

### 3-4. Use

- If S2-a holds, appearance changes hurt partly through the imagination, and gating it (C4, `d1_gate`) aims at a real path.
- If the share is near 0, the D-line remedies have little to act on.

## 4. Analysis B: ceiling of gating (`scripts/gate_ceiling.py`)

### 4-1. Method

This is an offline analysis on existing dev episodes, for T3 and T5. Episodes whose TT err_early is above a quantile take the TR outcome; the others keep TT.

The **median switch is the pre-specified readout**; other quantiles and "perfect" (best of TT and TR per episode) are descriptive.

### 4-2. Caveats

- The thresholds are in-sample.
- "Perfect" also contains seed luck.
- The analysis uses data already seen (Section 1), so it is descriptive.

### 4-3. Use

It bounds how much a gate that falls back to TR could recover. It answers whether gating can only repair the harm, or can also reach T0 + 5.

## 5. Order and timing

- S2 runs right after O2, about 1.5 h for the three TT models.
- `c4slot1` and `c4slot2` go where `cslot1` and `cslot2` stand, after the texture-invariance remedy.
- The C4 seeds then end on about 2026-12-02 and, if seed 0 passes, 2026-12-02 evening.
- Slot 1 ends about 2026-12-03 evening, before the freeze when C4's seed 1 does not run.
