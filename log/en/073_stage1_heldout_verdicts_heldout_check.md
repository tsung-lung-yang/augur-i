# LOG-073: the registered held-out analysis of LOG-007 (verdicts); v1 reports held-out as primary; held-out evaluation of m_invar and d1_gate now (deviation)

> English version. The Chinese version is `log/073_stage1_heldout_verdicts_heldout_check.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-11 (UTC+8)
- Previous: LOG-072 (`prereg-v68`)
- Status statement. Seen since LOG-072: every result in `runs/eval/main/` (Section 1), first read on 2026-12-11 at about 15:25, and the output of `scripts/stage1_report.py` (committed with LOG-007, before any held-out result was seen), at about 15:26. Not seen, because none exists: any held-out result of m_invar or d1_gate. The commit command refuses to run if any of `runs/eval/main/{m_invar_t3tr_s0,m_invar_t3tr_s1,d1_gate_t3tt_s0,d1_gate_t3tt_s1}` exists.

---

## 1. Verdicts of the registered analysis (LOG-007 Section 4-2; held-out, 588 episodes, 3 seeds)

- **M4 (target × mode interaction): holds** for T2 vs T5 (+8.2 [+3.7, +13.3], Holm p < 0.001) and T3 vs T5 (+7.5 [+3.1, +11.7], Holm p = 0.003); not for T2 vs T3 (+0.7). Whether feeding the imagination at test time costs success depends on what is imagined: for T5 it costs about 8.5 points against training-only use; for T2 and T3 the difference is near zero.
- **M1** (the test-time cost is larger on geometric/task axes than on appearance axes): −2.1 [−5.8, +1.4], Holm p = 0.51: **not established**.
- **H1** (T3-TR − T3-R on LIBERO-Plus > 0 and > the vanilla-LIBERO difference): +3.1 [−2.4, +9.9] vs −4.4: **holds** by the registered point-estimate rule. Seeds +10.4, +0.5, −1.7; 6/7 axes positive. Under LOG-001 Section 3's wording it is "a small effect", not "holds under controlled experiments" (not every seed is positive).
- **Descriptive (not registered):** X − T0 on the Plus mean: T2-TR −2.9 [−5.3, −0.7], T2-TT −3.2 [−6.1, −0.3], T3-TR −0.2 [−3.2, +2.9], T3-TT −1.1 [−3.9, +1.5], T5-TR −0.3 [−4.5, +3.5], T5-TT −8.8 [−11.3, −6.3], T3-R −3.2 [−8.1, +1.6]. No foresight variant is above T0.

## 2. Consequences for the claims

- The Stage-1 paper's statements that training-only foresight raises generalization (TR 33.3 vs T0 29.8) and that test-time imagination lowers it (TT 26.4) rest on one dev seed each. On the registered held-out analysis, the first does not hold (T3-TR −0.2), and the second holds for the motion target T5 (M4) but is small for T3 (−1.1). Dev results remain exploratory (LOG-007 Section 4-2).
- **arXiv v1 (amends LOG-071 Section 4 on this point only):** the held-out analysis is the primary result (M4; no foresight variant above T0; H1 as "a small effect"); dev-list results, including the locate analyses (S4k, O1-k) and the repairs (m_invar, d1_gate), are labelled dev and exploratory, with Section 3 below if it is in. The reasoning-line rule of LOG-071 is unchanged. The title may differ from the Stage-1 title (LOG-045 Section 4 governed the Stage-1 title only).
- **Rebuttal:** states that the Stage-1 paper reported dev results only, that the held-out analysis registered in LOG-007 was first read on 2026-12-11, and gives its verdicts.

## 3. Held-out evaluation of the two dev-selected methods (deviation, decided by the author on 2026-12-11)

- **Deviation:** held-out evaluation of new methods was to wait for the Extension Charter. It is moved forward because these two numbers now decide what the paper can claim, and the rebuttal will ask for them. Predictions are registered here, before any result.
- **Runs:** m_invar seeds 0 and 1, d1_gate seeds 0 and 1 (the seeds of their dev two-seed rule), held-out LIBERO-Plus, 588 episodes each (`scripts/ho_eval.py`: the newest checkpoint, `eval_plan.py --phase main`, batch 8, the dev-evaluation settings). LIBERO-PRO is not run (at the floor). First in the queue, after the running job.
- **(HO-m):** m_invar, both seeds, Plus mean − T0 held-out mean (30.1, 3 seeds): mean ≥ +3 and each seed ≥ +1 (the dev rule of LOG-008 Section 5) → "m_invar improves held-out generalization". Descriptive: against T3-TR (30.0).
- **(HO-d):** d1_gate, the same rule against T0 → "d1_gate improves held-out generalization". Descriptive: against T3-TT (29.1).
- If either is not shown, the paper reports it as a dev-only effect that did not transfer to the held-out split.

## 4. Not changed

Every other prediction, criterion and rule, including LOG-071 (queue and reasoning line), LOG-038 (stop window) and the remaining Charter commitments.
