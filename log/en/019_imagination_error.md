# LOG-019: Conditional-analysis result; C4 run as an exploratory deviation; causal test A; gating ceiling B

> English version. The Chinese version is `log/019_imagination_error.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-018 (`prereg-v13`, commit 48f8f12)
- Status statement. At the commit of this log:
  - **The conditional analysis has been seen** (Section 1).
  - S1 has run, but its report has not been looked at.
  - The CPU test of O2 has passed, and O2 is training.
  - C4, test A and analysis B have not run.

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

## 2. C4 run anyway, as an exploratory deviation

### 2-1. Deviation

The registered rule did not select C4. Having seen Section 1, we run it nonetheless. This is a **deviation from LOG-011**, decided after seeing its inputs. C4's result is reported as exploratory: it is never presented as a pre-registered method selection.

Reasons:
- E3 (b) holds for T3, and E4 missed its threshold narrowly with a wide interval.
- The error–failure association appears for all three targets.
- The two candidate slots that the rule left empty (about 26 h) fit C4 without moving anything else past the freeze.

### 2-2. Runs

- `c4slot1` runs `c4_unc_t3tt_s0`, as defined in LOG-011.
- `c4slot2` runs its seed-1 version only if seed 0 is ≥ +3 over the T0 dev mean.

They take the place of `cslot1` / `cslot2` in the queue; those two do nothing, since no candidate was selected. The predictions are those of LOG-011 Section 3 for C4, fixed before C4's result exists.

## 3. Test A: causal check of imagination deviation (`AUGUR_ZNOISE`)

### 3-1. Run

T3-TT seed 0 is evaluated on the dev pilot list with noise added to its imagined future at test time:

z ← z + 0.2 · sd(z) · ε, from a dedicated generator.

This gives a cosine distance of about 0.02 from its own imagination (see S1), and the policy's own random numbers are unchanged. The run is `znoise_t3tt_s0` in `pilot2_report.py`.

### 3-2. Prediction

The dev Plus mean is **≥ 3 points below** T3-TT s0 ("vs start"). If it holds, a change in the imagination, with the scene unchanged, causes failure.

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

- Test A runs right after O2, about 3.5 h.
- `c4slot1` and `c4slot2` go where `cslot1` and `cslot2` stand, after the texture-invariance remedy.
- The C4 seeds then end on about 2026-12-02 and, if seed 0 passes, 2026-12-02 evening.
- Slot 1 ends about 2026-12-03 evening, before the freeze when C4's seed 1 does not run.
