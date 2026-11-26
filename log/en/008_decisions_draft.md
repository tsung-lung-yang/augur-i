# Basis for LOG-008: decision record (2026-11-26)

> English version of `log/008_decisions_draft.md`, committed together with it. If the two differ, this English version governs.

Purpose: collect the decisions made between 11/21 and 11/26 in one place, as the basis for writing the formal LOG-008 on 11/27.
LOG-008 must be committed (timestamped) **before** the pilot starts on 11/28. This file is not LOG-008 itself.

---

## A. Data observed so far (to be cited in LOG-008, labeled as exploratory observations already seen)

Held-out split, as of 11/26 14:50 (T2 and T5 have only 2 seeds; the third seed is complete around noon on 11/28):

| Comparison vs T0 (Plus 7-axis mean) | Per seed | Mean | Leave one seed out |
|---|---|---|---|
| T5-TT | −10.5, −8.2 | −9.4 | −8.2 / −10.5 |
| T2-TT | −3.4, −5.1 | −4.3 | −5.1 / −3.4 |
| T2-TR | −3.1, −2.0 | −2.6 | −2.0 / −3.1 |
| T3-TR | +2.2, −2.4, −0.3 | −0.2 | −1.4 / +0.9 / −0.1 |
| T3-TT | +0.2, −3.1, −0.3 | −1.1 | −1.7 / −0.1 / −1.4 |
| T3-R | −8.2, −2.9, +1.4 | −3.2 | **without s0 only −0.8** |
| T5-TR | −4.6, +0.9 | −1.9 | opposite signs |

- H1 (T3-TR − T3-R): +10.4 (1 seed) → +5.4 (2) → **+3.1** (3), interval [−2.4, +9.9]. Under the LOG-007 point-estimate rule it "holds", but the three seeds disagree → conservative wording in the paper.
- T3-R − T0: −3.2, interval [−8.1, +1.6] → a "trend" only, driven mainly by seed 0. **Seed 0 must not be dropped after the fact.**
- M4 (2 seeds): T2 vs T5 +5.8 (Holm p 0.007) and T3 vs T5 +6.1 (Holm p 0.048) hold; T2 vs T3 does not. Formal verdict at 3 seeds (11/28). T3 vs T5 barely passes and may flip.
- M1 (2 seeds): −2.9, opposite to the prediction; does not hold.
- Test-time imagination on the initial-state axis: TT < TR in 7 of 7 (target × seed) pairs (about −8 on average).
- Appearance family: DINO-TT's +2.1 at seed 0 was not reproduced at seed 1 (−4.5) → corrected statement: semantic targets are roughly neutral on appearance shifts; optical flow hurts.
- Training loss: nearly identical across seeds within a condition (e.g., T3-R 0.3657 vs 0.3635, with scores 21.8 vs 28.9) → training loss cannot predict robustness. Across conditions, higher total loss goes with lower scores (the total includes the foresight loss; optical flow is harder to predict) → derived hypothesis in D-3.
- T3-R s0: nothing abnormal during training; broadly fragile (clearly low on background, lighting, initial state and noise); T3-TR s0 with the same seed is normal. T3-R's three seeds span 8.3 points, the largest of any condition.
- On the held-out split, seed ranges within a condition are mostly 2–4 points, at most about 8 (correcting the earlier "5–15 points"; 15 points was an extreme case on the dev split).
- Vanilla LIBERO: all models 77.5–87.5%.

## B. Pilot (starting 11/28): contents and order

1. Weight space, about 13 dev-split evaluations: seed soups of T0, T3-TR, T3-R and T2-TR; interpolation of T3-TR and T3-R toward T0 (0.3 / 0.5 / 0.7). **Optional: weight averaging of the last few checkpoints of one training run.** T0 s0 (`runs/train/t0_curve_s0`) saved a checkpoint every 5,000 steps (LOG-004), so it can be done for T0 s0; other runs saved only step 30,000. If no other run has intermediate checkpoints, checkpoint averaging is registered only as a next-round candidate.
2. Representation drift and appearance sensitivity, **extended to all 24 models** (8 conditions × 3 seeds): feature difference from T0 (CKA and similar) and feature change under perturbation; test the correlation "drift / sensitivity ↔ held-out score"; includes the exploratory hypothesis "robot-only foresight pretraining makes robustness less reliable (larger seed-to-seed variance)".
3. Training-log comparison (already done; included in the record).
4. D-line upper-bound analysis (no GPU): per axis, the better of TR and TT, for three targets and three seeds.
5. Training-based methods, seed 0 (round-1 screening, dev split), starting from T3-TR:
   - constrain backbone drift
   - foresight does not update the backbone
   - appearance-invariant foresight
6. **Conditional foresight-error analysis (replacing the "more human video" slot, 12/2–12/3)**: record the per-step foresight error during evaluation; re-evaluate T2-TT and T5-TT, 1 seed each (dev split); compare whether TT beats TR on low-error episodes. Corresponds to M2 and M3 of LOG-001.
   - The code must be written and tested before 11/28; if it does not pass, it moves to after 12/5 and Stage-1 describes it as a plan only.
7. "More human video" **moves to after 12/5** (lowest priority; the human-video effect weakened at 3 seeds).

Second seed: only for methods reaching +3 or more at seed 0 (from 12/4); a method advances only if both seeds meet the bar.

## C. Rules for remedy methods (shared by the C-line and D-line)

- Five candidate families: weight space, constraining backbone drift, appearance-invariant foresight, human-video data, switching test-time imagination by foresight error.
- Selection uses the dev split only.
- Advancement: Plus 7-axis mean at least +3 over T0, with the same direction in two seeds.
- Confirm before searching further: an advancing method is first confirmed with more seeds before new candidates are added; after confirmation, diagnosis decides whether to keep searching (search only if some family remains unfixed; if tier 1 is reached and every family improves, stop searching for new methods and turn to explaining the mechanism).
- Versioned improvement (no limit on the number of versions): each version is frozen; before running, the LOG registers the change, the predictions (which shifts, how much improvement) and the target tier; only one diagnosis-justified change per version; **each version is evaluated on a batch of LIBERO-Plus perturbation variants not used before** (variant count to be checked on 11/27; rotate if insufficient).
- Success criteria (two tiers; both seeds must meet them):
  - Tier 1: overall 7-axis mean at least +5 over T0.
  - Tier 2: one pre-specified shift family (only the appearance or geometric family as defined in LOG-001) at least +5 over T0, with no other family below T0 −3; at held-out confirmation, that family must also beat the augmentation-only control (T0-C).
  - Axes or families may not be picked after the fact; a single-axis target must be registered in advance with a mechanistic reason (supporting evidence only).
- Stopping: **a date range from 2027-01-15 to 2027-02-10**.
  - 1/15 checkpoint: if the criteria are not met, continue only if either holds: the best version is at least +3.5 overall or at least +4 on the specified family (two seeds); or each of the last two versions improved by at least +1.5.
  - After that, check weekly; each decision and its data are written into the LOG.
  - Latest end 2/10; if the RSS Charter includes the remedy, it may extend per the Charter to 3/15 at the latest.
  - If the criteria are not met at the stop: take the best dev-split version, evaluate it on the held-out split with 3 seeds, labeled exploratory; report all versions.
  - Exploration beyond this range goes in a separate LOG, labeled post hoc exploration.
- Confirmation: the final version is confirmed on the held-out split only once, with multiple seeds (3 for arXiv v1, 5 for v2), compared against T0 and T0-C.
- All versions and candidates are reported, including failures.
- Condition for developing the D-line: decided after the upper-bound and conditional analyses (around 12/10); develop "switching by foresight error" only if TT clearly beats TR on low-error episodes; otherwise write it up as a mechanistic conclusion.

## D. New exploratory hypotheses to pre-register (LOG-008)

1. Models with larger representation drift (or appearance sensitivity) score lower on the held-out split; T3-R s0 is expected to be among the most drifted.
2. Robot-only foresight pretraining increases seed-to-seed variance of robustness (3 seeds are not enough to confirm; descriptive only).
3. The harder a foresight target is to predict (larger foresight error), the more test-time imagination hurts; foresight error on the initial-state axis is expected to be higher than on other axes.
4. Conditional analysis: on episodes where imagination is accurate (low error), TT is not worse than, or better than, TR.

## E. Schedule and deliverables

- 11/27 morning: all three T2 seeds complete → Claude delivers the LOG-008 draft + pilot zip (code for the remedy methods, weight-space tool, representation analysis, foresight-error logging, queue).
- 11/28 after 12:40: everything complete → **rerun all analyses with 3 seeds** (formal M1 and M4 verdicts; per seed / per axis / leave one seed out; initial-state axis pairs; training loss; upper bound; 24-model representation analysis) → commit LOG-008 → start the pilot.
- Writing: the user writes the draft in one pass later, starting by 11/29 at the latest; all Stage-1 numbers use the 3-seed versions.
- Before noon on 12/5: submit only the RSS Stage-1 (anonymous), **no arXiv**. The deadline is 12/5 19:59 Taipei time.
- arXiv v1: submitted **around 12/22** (fixed date; contents depend on the state then: criteria met and confirmed with 3 seeds / still advancing / analysis version).
- arXiv v2: formal 5-seed confirmation after the stop (about late January to late February).
- Extra seeds (T0, T3-TR, T3-R up to 5; about 3.5 GPU-days): **pending the user's decision**; suggested for the Christmas holidays; must be registered in advance.

## F. Key points for the Stage-1 paper

- Main results: M4; test-time imagination consistently hurts on the geometric family (especially initial state); T5-TT harm; foresight design effects are smaller than training noise (with a small noise-vs-effect table or figure); in-distribution evaluation shows no difference; conservative wording for H1 and T3-R; a worked example of "few seeds overestimate effects" (H1 10.4 → 5.4 → 3.1).
- Recommendations: multiple seeds and per-shift evaluation; model selection must use separate validation data, never the best seed on the held-out split. Weight averaging is written as a preliminary finding only if the pilot supports it; otherwise as a hypothesis in the extension plan.
- Preliminary diagnosis + round-1 screening table (labeled dev split, single seed, screening only; all candidates listed) + D-line upper-bound analysis + preliminary conditional-analysis results (if ready in time).
- Extension plan: C-line and D-line, the versioning protocol, the two-tier success criteria, "a stopping window with pre-registered continuation criteria", report everything; for the D-line, write "first test whether imagination helps when it is accurate, then decide whether to develop error-gated imagination".
- Do not mention ElevateHead (double-blind; also under review at RSS).

## G. Items to verify

- 11/27: whether enough unused LIBERO-Plus perturbation variants exist to cut several fresh evaluation pools.
- 11/27: whether intermediate training checkpoints exist (decides whether checkpoint averaging enters round 1). Known: T0 s0 (`runs/train/t0_curve_s0`) has checkpoints every 5,000 steps per LOG-004; other conditions to be checked.
- Before 12/3: whether RSS 2027 submissions are public during review (affects the point of delaying arXiv).
- Before 12/6: whether the arXiv account can submit to cs.RO (may need endorsement); arXiv holiday schedule.
- Report-script cosmetic issue: `grep: binary file matches` (harmless; fix later).
