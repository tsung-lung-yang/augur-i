# LOG-029: Sensitivity-weighted imagination error; plans registered for after 2026-12-05

> English version. The Chinese version is `log/029_sensitivity_weighted.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-30 (UTC+8)
- Previous: LOG-028 (`prereg-v23`, commit 4fc2d9a)
- Status statement. At the commit of this log:
  - Seen: O1, S1, the conditional analysis, B, O2 seed 0, and S2 and S3 on seeds 0 and 1.
  - No remedy, S4, T0-C, E1, TT_OFF or in-distribution result exists.
  - The commit command refuses to run if the done file of `eval_m_invar_t3tr_s0` or `runs/s4/report.txt` exists.
- Scope:
  - Analyses and one method idea, all after 2026-12-05.
  - Nothing before the freeze changes.

---

## 1. Motivation (from LOG-027 Section 1)

- For T2-TT and T3-TT, only 7–9% of the squared imagination error lies in the top-10 components, which are where the expert is sensitive. The remaining 91–93% lies in directions to which it hardly responds (S1, S3).
- For T5-TT the share is 43–45%. T5-TT is also the weakest TT model (about −6 against T0 on dev).
- err_early (cosine distance over the whole imagination, LOG-010) therefore mostly measures error that does not reach the actions. That may explain why the gating ceiling B was low (LOG-021 Section 4).

## 2. Definitions

- **Sensitive subspace S_k**: the top-k right singular vectors of the stacked Jacobians ∂a/∂z of the action chunk with respect to the imagination, taken at the model's own z on the 1,024 S2 rows; k = 10.
  - It is reported together with its overlap with the top-10 principal components used in S3 and S4: the mean squared cosine of the principal angles.
- **Sensitivity-weighted error (SWE)**: ||P_S (ẑ − z*)||², where z* is the training-time target of the future and P_S is the projection on S_k.

## 3. Analyses after 2026-12-05 (registered now)

- **W1, closed loop.**
  - Setup: one closed-loop dev run of T3-TT s0, logged as in the conditional analysis (LOG-010). For each call it also logs SWE, as the projection of the logged error onto S_k.
  - Prediction: SWE averaged over the first 4 counted calls separates failed from successful episodes better than err_early. AUC(SWE) − AUC(err_early) ≥ 0.05.
- **W2, gating ceiling with SWE.** B repeated with SWE in place of err_early, using the same switch to the TR outcome and the same pre-specified median switch.
  - Prediction: the score is ≥ 2 points above B's median switch with err_early (32.4).
  - It is also reported against TR (33.3).
- **W3, which directions** (descriptive). For each direction in S_k, the change of each action dimension (xyz translation, rotation, gripper) per unit shift, to name what the expert responds to.

## 4. Method idea A2: an action-relevant foresight loss (exploratory, path A family)

- The foresight loss is reweighted toward S_k: L = λ_S ||P_S (ẑ − z*)||² + λ_0 ||ẑ − z*||², with λ_0 small, and S_k recomputed every 2,000 steps.
- A2 is part of the exploratory path A (LOG-026). Its own gate is W1: A2 is trained only if W1 holds.
- If W1 holds, the same target (SWE in place of the total error) is also the first change to C4's uncertainty head and to `d1_gate` after 2026-12-05.

## 5. Order in the first week after 2026-12-05

All of these are cheap checks before any training:
1. path C's oracle test (LOG-022 Section 2-4);
2. path B's closed-loop direction check (LOG-027 Section 5);
3. the W1 logging run, then W2 and W3;
4. O2 seed 1 (LOG-026).

The paths then proceed by their own gates and stop-losses.

## 6. Not changed

- Every rule, prediction and job before the freeze.
