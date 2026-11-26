# LOG-001: Pre-registration (AUGUR-I v2.1)

> English translation of `log/001_preregistration.md` (tag `prereg-v1`). The Chinese original governs.

- Date: 2026-11-09 (UTC+8)
- Corresponding plan: `PLAN_augur1.md` (v2.1, 2026-11-05)
- Status statement: as of the commit of this log, AUGUR-I has no training or evaluation results of any kind (including pilots, smoke tests, and evaluations of official checkpoints).
- Timestamp: the time at which this commit and tag `prereg-v1` were pushed to GitHub.

This log registers what must be fixed before any result is seen. Any later change is made in a new LOG marked "deviation from registration"; this file is not edited.

---

## 1. Primary quantities

- **Δ_TT**: for the same target, success rate of the test-time version (-TT) minus success rate of the training-time-only version (-TR); in percentage points, averaged over 3 seeds.
- **Foresight error**: cosine distance between the foresight and the actual future 1 second later, in that target's space; standardized per target. For test-time versions it is decoded from the generated foresight tokens; for training-time versions it is computed offline with the auxiliary prediction head.
- **Win criterion**: decided on the point estimate. The 95% confidence interval from a two-level bootstrap (seed and episode) is reported.
- **Interaction hypotheses** (M1, M4, H3): tested with interaction tests, with Holm correction.

## 2. Shift taxonomy (M1 is decided on this; axes are not moved after the fact)

| Family | Axes | Prediction |
|---|---|---|
| Appearance | LIBERO-Plus: camera, lighting, background, noise; LIBERO-PRO: environment | Δ_TT ≈ 0 or negative |
| Geometric / task | LIBERO-Plus: initial state, object layout; LIBERO-PRO: position, task | Δ_TT > 0 |
| Report only | LIBERO-Plus: language; LIBERO-PRO: semantics, object attributes | No prediction; not in the M1 test |
| In-distribution | The four LIBERO subsets | Expected to saturate; reported only |

Registered sensitivity analysis: M1 "without the camera axis", labeled post hoc; it does not replace the main decision.

## 3. Hypotheses and decision rules

| ID | Hypothesis | Decision rule |
|---|---|---|
| M1 (primary) | The gain from test-time foresight depends on the shift type | Averaged over the four targets: mean Δ_TT over geometric/task axes − mean Δ_TT over appearance axes > 0, with the interaction 95% CI excluding 0 (Holm); also report each family's Δ_TT and direction |
| M2 | Foresight accuracy predicts the test-time gain | Over the 48 "target × axis" cells, the Spearman point estimate between test-time foresight error and Δ_TT < 0; also report the partial correlation controlling for base success rate |
| M3 | Wrong imagination drags down actions | Episodes in the top quartile of foresight error are "wrong imagination"; the increase in failure rate on these episodes (relative to the rest) is larger for the test-time version than for the training-time version, difference point estimate > 0 |
| M4 | Target rankings depend on mode | At least one pair in the target × mode interaction has a CI excluding 0 (Holm); motion targets (T4, T5) are predicted to rank relatively higher in test-time mode |
| H1 | Human video buys robustness, not accuracy (reproducing the direction of ThinkWorld Fig. 6 and VLA-JEPA) | Averaged over T3 and T5, human-video version vs robot-only version: Δ on LIBERO-Plus > 0, and larger than Δ on LIBERO |
| H3 | The net effect of human video depends on the target | Difference between the net human-video effects of T3 and T5 has a CI excluding 0 (Holm) |
| H5 (secondary) | The (target, mode) selected from the map beats the JEPA-style one | For T3 (the better of the two modes): mean Δ over LIBERO-Plus/PRO > 0; 5 seeds, paired evaluation. For TW-S, report Δ and interval; do not write "beats ThinkWorld" |
| H13 | The gain is not just invariance training | Vs T0-C: mean Δ on LIBERO-Plus > 0; reported as is if it fails |
| H15 (reference) | Cross-method reference row | No decision; numbers and intervals reported only |
| H7 (if time allows) | M1 direction holds on the real robot | Test-time vs training-time version: gap under geometric conditions > gap under appearance conditions (point estimate); Wilson intervals |
| H8 (stage B) | M1 direction is unchanged across scale | At 0.25B / 0.5B and 10K / 25K / 50K, the geometric-minus-appearance Δ_TT difference has the same sign |
| H9 (stage B) | The H5 gain does not shrink with scale | 0.5B ≥ 0.25B, 50K ≥ 10K (point estimates) |

Wording of conclusions: for M1 and H5, report each seed's paired difference, the number of positive axes, and whether the gain falls in the predicted family. Write "holds under controlled experiments" only if all three are positive; write "a small effect in a consistent direction" if only the mean is positive; report a negative mean as is.

## 4. Conditions (13)

T0; T2-TR, T2-TT; T3-TR, T3-TT; T4-TR, T4-TT; T5-TR, T5-TT; T3-R, T5-R; T0-C; TW-S. Definitions in Section 4-2 of the plan.

## 5. Dev / held-out split

- Unit: tasks of the four LIBERO suites; indices refer to the official task order of `libero.benchmark`. LIBERO-Plus and LIBERO-PRO perturb the same tasks, so one split applies to all.
- Rule: from each suite, 3 tasks are drawn as the dev split (about one third); the rest are held-out. Generated by `scripts/make_split.py` with seed = 20261109; the output must match the table below.

| Suite | Dev | Held-out |
|---|---|---|
| libero_spatial | 1, 4, 5 | 0, 2, 3, 6, 7, 8, 9 |
| libero_object | 0, 1, 9 | 2, 3, 4, 5, 6, 7, 8 |
| libero_goal | 0, 2, 4 | 1, 3, 5, 6, 7, 8, 9 |
| libero_10 | 3, 4, 7 | 0, 1, 2, 5, 6, 8, 9 |

- Use: the final design is selected on the dev split only; M1–M4 and H5 are decided only on the held-out split.
- Task names are recorded in the next LOG once LIBERO is installed; this table's indices are authoritative.

## 6. Pilot gate (Section 11-1)

- Conditions: T0, T3-TR, T3-TT, T3-R, T5-TR, 2 seeds each.
- Evaluation: the registered LIBERO-Plus subset plus the LIBERO-PRO Position subset. **Addition to the plan: pilot evaluation uses dev-split tasks only**; the held-out split is not touched before the main-matrix decision.
- Pass: T3-TR vs T3-R mean Δ ≥ +3 on the LIBERO-Plus subset with both seeds in the same direction, or at least two axes with Δ ≥ +5 in the same direction; and T3-TR is not worse than T0 (Δ > −3).
- Preliminary M1 evidence: differences of T3-TT vs T3-TR on the Position subset and the lighting axis are recorded only and do not affect go/no-go.
- One fix: if the gate fails, only one pre-registered component may be changed (human video replaced by an egocentric subset, or enlarged to 100K), finished before 12/2.
- Stop: if it still fails after the fix, do not submit to RSS 2027; write a one-page internal note.

## 7. Branches at the analysis gate (2027-01-25)

E1: appearance ≈ 0, geometric/task > 0. E2: both > 0. E3: both ≈ 0. E4: appearance clearly negative. The stories and the consequences for AUGUR-II are in Section 5 of the plan.

## 8. Items not yet registered that must be registered before the first training

These depend on the first week's VRAM and per-step time measurements, which produce no success rates, so registering them later does not violate "register before seeing results":

1. Training steps and hyperparameter search budget for each condition (identical for all conditions).
2. Episodes per axis (separately for the pilot and the main matrix), and seed lists for initial states and perturbations.
3. Number of foresight tokens K for the test-time versions (tentatively 4–8).
4. Human-video subset list (SSv2 50K video IDs, and whether EgoDex is used).

These go in LOG-002, which must be committed before any training other than smoke tests.
