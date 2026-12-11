# LOG-076: how the generalization and repair lines continue — a diagnose-design-diagnose loop with a mechanism check per version; diagnoses G1, G2; selection at the stop and confirmation on a fresh list

> English version. The Chinese version is `log/076_loop_rules_diagnosis_confirmation.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-11 (UTC+8). Previous: LOG-075 (`prereg-v71`). Decided by the author on 2026-12-11.
- Status statement: no held-out result of m_invar or d1_gate exists; the analyses of G1 have not been computed.
- Scope: the generalization line (C) and the repair line (D) are reopened for new methods (this reverses the 2026-12-06 decision "no new C/D-line methods"), under the rules below and LOG-038's window (no new candidate after 2027-01-08 23:59; stop by 2027-01-15). The reasoning line keeps its own rules (LOG-066 to 071).

## 1. Why

On 2026-12-11 a dev gain seen with one seed (T3-TR +3.5) did not appear on the held-out split (−0.2, three seeds; LOG-073). Choosing methods by dev scores alone, one seed at a time, is therefore not reliable. The lines now proceed as the author's earlier successful project did: diagnose, design one version for the diagnosed cause, find why that version fails, redesign.

## 2. The loop (each version)

1. **Diagnosis first.** The first version starts from the 2026-12-13 results: (HO-m), (HO-d), DX-1 to DX-4 (LOG-075), G1 and G2 (Section 3). Each later version starts from the diagnosis of the previous one.
2. **Registration.** Each version is registered before it runs: the diagnosed cause it targets, the mechanism it is expected to change, a **mechanism check** with a threshold (measured after training, before the full evaluation, about 1 h; e.g. the policy's dependence on its imagination, or the shift of the imagination under held-out-type perturbations), and its dev bar.
3. **One seed is for diagnosis only.** Train one seed → mechanism check → if it fails, stop: the failure is diagnosed and the next version is designed; no full evaluation. If it holds → dev evaluation (420).
4. **Advance:** mechanism check holds and dev gain over the T0 dev mean ≥ +3 → **one more seed only** (about 1 day), so that later versions are not built on one lucky seed. A version whose two-seed mean is ≥ +3 with each seed ≥ +1 is a **candidate**. No version is called successful before Section 4.
5. Priority on the GPU: generalization and repair versions first; reasoning-line evaluations in the gaps. SeeAheadVLA GPU windows only (12/12–12/20, 12/26–01/08), as the joint schedule.

## 3. Diagnoses G1 and G2 (computed on 2026-12-13, from existing results; registered now)

- **(G1) What predicts held-out generalization.** The Stage-1 analysis that found action sensitivity to be the only significant predictor of generalization (dev, p = 0.047) is repeated with the held-out three-seed means as the outcome, over the same model types (adding m_invar and d1_gate if their held-out results exist). Prediction: the same sign, p < 0.10. If it holds, versions that lower action sensitivity are preferred; if not, the predictor is reported as dev-only.
- **(G2) Where held-out failures sit.** Per axis: held-out T0 rate, best rate of any model, and how often each model type is above T0. Axes with T0 < 15% (camera, initial state, sensor noise) are reported separately as near-floor. Descriptive; it decides which axes a version targets.

## 4. Selection at the stop and confirmation on a fresh list

- **Confirmation list (new):** drawn from the LIBERO-Plus held-out split, excluding every variant in the 588-episode held-out list, 3 variants per (suite, task, axis), seed 20261211 → 588 episodes. It is built and committed before any version is evaluated on it, and it is never used to choose a version. The 588-episode held-out list stays reserved for the Charter.
- **T0 baseline on the confirmation list:** three seeds, evaluated in a SeeAheadVLA window before 2027-01-08 (it involves no new method).
- **Stop (by 2027-01-15, LOG-038):** per line, the candidate (Section 2-4) with the highest two-seed dev mean is selected; the stop record names it, the number of versions tried, and why the others stopped.
- **Confirmation (2027-01-30 to 02-03):** the selected candidate gets a third seed, and all three seeds are evaluated on the confirmation list. **(CONF)** mean − T0 mean on the confirmation list ≥ +3 and each seed ≥ +1 → "confirmed". At most one candidate per line; if the capacity allows only one, the generalization line goes first.
- Rebuttal (2027-02-12) reports the state on 2027-02-03, every version tried and its diagnosis.

## 5. Not changed

Every other prediction, criterion and rule, including LOG-071 (reasoning line, v1 content), LOG-073 (held-out verdicts and (HO-m), (HO-d)), LOG-075 (DX checks).
