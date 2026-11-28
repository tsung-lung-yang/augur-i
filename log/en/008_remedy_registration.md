# LOG-008: Stage-1 observations, remedy protocol, and registration of round 1 (C-line, D-line)

> English version. The Chinese version is `log/008_remedy_registration.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).
> Drafted 2026-11-27; completed with the full 3-seed results on 2026-11-28 (Sections 1 and 2b). Nothing in round 1 (Section 6) runs before this commit: the queue's first job checks it.

- Date: drafted 2026-11-27; committed 2026-11-28 (UTC+8)
- Previous: LOG-007 (`prereg-v3`); decision record `log/008_decisions_draft.md` (2026-11-26)
- Status statement: at the commit of this log, the stage-1 held-out matrix of LOG-007 is complete (8 conditions × 3 seeds) and has been seen. No remedy (Section 6) has been trained or evaluated. The analyses of held-out data in Sections 2–3 are therefore **exploratory**: they were done after seeing results and are labeled as such wherever they are reported.

---

## 1. Stage-1 held-out results (LOG-007 decisions)

LIBERO-Plus 7-axis mean, difference from T0 (percentage points), per seed and mean (all 24 runs complete, 0 episodes dropped for errors).

| Comparison | Seed 0 | Seed 1 | Seed 2 | Mean | 95% interval | Positive axes |
|---|---|---|---|---|---|---|
| T2-TR − T0 | −3.1 | −2.0 | −3.7 | −2.9 | [−5.3, −0.7] | 1/7 |
| T2-TT − T0 | −3.4 | −5.1 | −1.0 | −3.2 | [−6.1, −0.3] | 0/7 |
| T3-TR − T0 | +2.2 | −2.4 | −0.3 | −0.2 | [−3.2, +2.9] | 4/7 |
| T3-TT − T0 | +0.2 | −3.1 | −0.3 | −1.1 | [−3.9, +1.5] | 2/7 |
| T3-R − T0 | −8.2 | −2.9 | +1.4 | −3.2 | [−8.1, +1.6] | 0/7 |
| T5-TR − T0 | −4.6 | +0.9 | +2.7 | −0.3 | [−4.5, +3.5] | 3/7 |
| T5-TT − T0 | −10.5 | −8.2 | −7.7 | −8.8 | [−11.3, −6.3] | 0/7 |

These are descriptive comparisons (LOG-007 Section 4-3), not registered tests.

- **M1** (primary): −2.1, interval [−5.8, +1.4], p = 0.255, Holm p = 0.509. **Not established**; the point estimate is opposite to the prediction.
  - T2: −3.0. D_TT geometric −3.0 (per seed −6.5, −4.2, +1.8); D_TT appearance 0.0.
  - T3: −3.9. D_TT geometric −3.8 (−6.0, −1.2, −4.2); D_TT appearance +0.1.
  - T5: +0.7. D_TT geometric −9.1 [−14.1, −4.2]; D_TT appearance −9.8 [−13.7, −6.0]; both families harmed.
  - Without the camera axis (post hoc, LOG-001 Section 2): −0.9 [−4.7, +2.7].
  - Descriptive reading: for semantic targets (T2, T3), test-time imagination is neutral on appearance shifts (0.0, +0.1) and harmful on geometric shifts (−3.0, −3.8). For flow (T5), it is harmful on both.
- **M4**: **holds** for T2 vs T5, +8.2 [+3.7, +13.3], Holm p < 0.001, and for T3 vs T5, +7.5 [+3.1, +11.7], Holm p = 0.003. T2 vs T3: +0.7 [−3.2, +4.5], not significant. Flow imagination is far more harmful than semantic imagination.
- **H1**: T3-TR − T3-R = +3.1, interval [−2.4, +9.9], per seed +10.4, +0.5, −1.7, positive axes 6/7; vanilla LIBERO −4.4.
  - Verdict under LOG-007's rule: holds, on point estimates. The paper reports it as "positive point estimate, inconsistent across seeds".
- **Floor rule**: PRO Position is excluded for all three targets (T2, T3, T5).
- **Vanilla LIBERO**: all models score 76.7–87.5%; no condition stands out.

## 2. Exploratory observations (seen before this log)

1. **Seed dependence.** H1 fell from +10.4 (1 seed) to +5.4 (2) to +3.1 (3). Its seed-0 value is driven by T3-R seed 0 being unusually weak (−8.2 vs T0), not by T3-TR seed 0 being strong (+2.2). T3-R − T0 without seed 0 is −0.8.
2. **Weak seeds are weak on background and lighting.** In the three conditions with the largest seed range, the weakest seed's deficit relative to its other seeds is:

   | Weakest seed | Overall deficit | Background | Lighting |
   |---|---|---|---|
   | T3-R seed 0 | −7.7 | −16.7 | −12.5 |
   | T5-TR seed 0 | −7.3 | −29.8 | −10.7 |
   | T5-TT seed 0 | −4.3 | −16.7 | −13.1 |

   T3-R seed 0 is low on 7 of 8 axes (whole-model weakness).
3. **No shared seed-index effect.** Across the 6 conditions with 3 seeds, no seed index is low in most conditions (deviations within ±2.6), except T3-R seed 0 (−5.2).
4. **Training loss does not predict robustness.** For example, T3-R seeds score 21.8 / 28.9 / 30.1 with final losses 0.3644 / 0.3637 / 0.3639.
5. **Gradient norm (weak clue).**
   - In T3-R, T5-TR and T5-TT, the weakest seed has the largest pre-clipping gradient norm at the end of training (e.g., T5-TT 1.845 vs 1.545). Across conditions, T5 has the largest gradient norm and the lowest scores.
   - This does not hold in T0 or T3-TR, where the largest-gradient seed scores best.
6. **Initial-state axis: test-time imagination hurts.** TT < TR in 8 of 9 (target × seed) pairs, mean −7.7. The exception is T2 seed 2 (TT 8.3 vs TR 7.1). T5 seed 2: TT 7.1 vs TR 21.4.
7. **DINO foresight lowers robustness in both modes.** All 6 seeds of T2-TR and T2-TT are below T0; leave-one-seed-out means are all negative.

## 2b. Final update with all 24 runs (2026-11-28; exploratory, seen before this commit)

1. **T5-TR ≈ T0, T5-TT −8.8 in every seed.** Learning to predict flow during training does not hurt. Using the imagined flow at test time does. This supports the view that the harm comes from acting on inaccurate imagination (E3, E8), not from the foresight objective itself.
2. **E8 with T5 seed 2.**
   - Camera: T5 TT − TR = −3.6, −10.7, −5.9 (semantic targets unchanged: 6/6 not worse).
   - Sensor noise: TT < TR in 8 of 9 pairs (T5 s2: 0.0 vs 8.3).
   - Initial state: 8 of 9 pairs (Section 2 item 6).
3. **A1 (screening).** A no-effect candidate shows ≥ +3 with probability 25% on one seed and 17% on the mean of two seeds; seed SD 2.6. The stricter advancement rule of Section 5 stands.
4. **A2 (headroom).** 27.4% of held-out episodes are never solved by any of 24 runs; background and lighting are 95% and 91% "sometimes".
5. **A4 (training curves).** Within a condition, a larger gradient norm goes weakly with a lower held-out score in the late phase (mean Spearman −0.36 over 7 conditions; −0.21 early). This is weak, because each condition has 3 seeds; the gradient-norm clue of Section 2 item 5 is kept only as a weak lead (E5).
6. **Weak seeds: seed 0 with non-T3-hr pretraining.**
   - The weakest seed of T5-TR (background −23.8, lighting −13.1) and of T5-TT is seed 0, as for T3-R. T3-TR and T3-TT seed 0 are not weak.
   - Seed 0 is the lowest seed in 4 of 8 conditions (mean −1.2).
   - Exploratory reading: the same fine-tuning seed gives an appearance-sensitive model from some pretrainings (t5_hr, t3_r) but not from t3_hr. The drift and appearance-sensitivity analysis (E1) checks this.
7. **E7 tests (a) and (b), language and suites.**

   | Suite or axis | Held-out (per condition, mean over 3 seeds) | Dev (pilot, T3/T5 conditions) |
   |---|---|---|
   | LIBERO-goal | below T0 in 5 of 7 conditions; every seed below for T2-TT, T5-TT, T3-R | below T0 in 4 of 5 (T3-R −17.6, T5-TT −17.1, T3-TR −6.2, T3-TT −6.2) |
   | LIBERO-spatial | below T0 in 7 of 7 (T5-TT −14.5, T2-TR −10.4, T3-R −9.8) | mixed (3 of 5 below) |
   | LIBERO-object | above T0 for every semantic-target condition (T2-TR +2.7, T2-TT +0.9, T3-TR +2.5, T3-TT +3.4, T3-R +6.6); below for T5-TT | above T0 for T3-TR +5.7, T3-TT +7.1, T3-R +5.2 |
   | Language axis | below T0 in 7 of 7; every seed below in 5 of 7 | mixed (2 of 5 below) |

   - (a) holds for the language axis and partly for LIBERO-goal.
   - (b) replicates the LIBERO-goal harm but not the language-axis harm.
   - E7 is **partly supported**; the decisive test is (c).
8. **E9 (new, exploratory; refines E7).** Semantic foresight helps where the object's identity tells the policy what to do (LIBERO-object; gain replicated on both splits for all three T3 conditions). It hurts where the instruction must pick among visually similar options:
   - LIBERO-spatial: two identical bowls, the relation words say which one;
   - LIBERO-goal: one scene, several goals.

   Predictions:
   - in the instruction-removal test, the success drop is smaller for foresight models than for T0 on LIBERO-goal and LIBERO-spatial;
   - in O1, the gain of the true future over the imagined one is largest on LIBERO-goal and LIBERO-spatial, and smallest on LIBERO-object.
9. **Change to the instruction-removal test (E7 (c)), made before any of it has run.** It is extended to LIBERO-spatial at no extra cost: LIBERO-goal and LIBERO-spatial each have 10 tasks × 5 initial states, instead of LIBERO-goal 10 × 10. The prediction is unchanged and is evaluated per suite and on both suites together.

## 3. Exploratory hypotheses registered now (tested in round 1 or later; reported as exploratory)

- **E1 (drift).** Models whose backbone representation drifts more from T0 (CKA on prefix features), or that are more sensitive to appearance perturbations, score lower on the held-out split. T3-R seed 0 is predicted to be among the most drifted or most appearance-sensitive of the 24 models.
- **E2 (robot-only pretraining).** Robot-only foresight pretraining makes robustness less reliable across seeds. Descriptive only: 3 seeds cannot confirm it.
- **E3 (imagination error).** The harder a target is to predict, the more test-time imagination hurts. On the initial-state axis:
  - (a) imagination error is higher than on other axes;
  - (b) within that axis, high-error episodes fail more often under TT than under TR (M3 restricted to this axis);
  - (c) the error is highest at the start of the episode.
- **E4 (conditional).** On low-error episodes, TT is not worse than TR.
- **E5 (gradient conflict).** The foresight gradient on the shared backbone competes with the action gradient. Prediction: removing it (the detach remedy) moves TT toward TR on the initial-state axis.

## 3b. Further diagnostics on existing data (exploratory, `scripts/deep_diag.py`, run before round 1)

- **A1. Screening reliability.** Dev vs held-out agreement for the 12 checkpoints that have both. From the episode SE and the seed SD it computes the false-advance rate: the chance that a no-effect candidate shows ≥ +3 with one seed, and with the mean of two seeds. If one seed gives many false advances, the second-seed requirement (Section 5) is what protects the search.
- **A2. Headroom.** The share of held-out episodes never, sometimes and always solved across all runs. Remedies can only gain on "sometimes" episodes without a new capability.
- **A3. Weak seeds by axis × LIBERO-Plus difficulty level.**
- **A4. Training trajectories.** Loss and gradient norm by training phase, compared with the held-out score.
- **A5. Task-level effects.** Seed-to-seed consistency of per-task differences from T0.

**Results seen on 2026-11-27** (T5 with 2 seeds; the 2026-11-28 rerun with all 24 runs is in Section 2b):

- **A1.** Dev and held-out Plus means correlate at Pearson 0.81 across 12 checkpoints. For the difference from T0, the correlation is 0.74, but the sign agrees in only 6 of 10 pairs; single-seed dev differences overstate (e.g., T5-TR s1 +10.7 on dev, +0.9 on held-out).
  - Noise of "candidate − T0": episodes SE 2.4, seed SD 2.4. One seed SD 4.1; mean of two seeds SD 2.9.
  - A no-effect candidate shows ≥ +3 with probability 23% on one seed and 15% on the mean of two seeds, so about 2 false advances at seed 0 among 9–10 candidates.
  - Consequences (Section 5): candidates are compared with the mean of all T0 seeds on the dev list, and T0 seed 2 is added to the dev list (`eval_t0_s2_dev`, first in the queue). Advancement also requires each of the two seeds ≥ +1. Every screening table reports this false-advance rate.
- **A2.** Of held-out episodes, 28% are never solved by any of 22 runs, 71% sometimes, and 1% always.
  - Background and lighting are mostly "sometimes": never 5% and 7%; T0 at 59% and 58%.
  - Camera, language, noise and initial state are often "never": 38%, 46%, 42% and 36%; T0 at 10–19%.
  - So the room a remedy can use without a new capability is mainly background and lighting.
- **A3.** The weak seeds' losses on background and lighting occur at every LIBERO-Plus difficulty level (e.g., T3-R s0 background −9 to −25 at L1–L5), not only at the most severe one. This points to a general sensitivity of the representation, not to failure under extreme perturbations.
- **A4.** Within a condition, loss and gradient norm in any training phase do not predict the held-out score (mean Spearman −0.2 to 0.0 over 5 conditions). Training curves cannot flag a weak seed, and the gradient-norm clue of Section 2 item 5 is not supported.
  - Exception: T5-TT s0, whose early loss and gradient norm were clearly higher than s1's (0–5k: 0.907 vs 0.762; 5.37 vs 4.22).
- **A5.** Task-level effects of a condition are weakly consistent across seeds (correlation −0.05 to +0.33). T5-TT loses on 15 of 28 tasks in every seed (broad harm).
  - Some tasks recur across conditions: goal #1 is among the worst for T2-TR, T2-TT, T3-R and T3-TT (−14 to −25); object #5 is among the best for five conditions (+11 to +21).

**Registered consequences**:

1. **Pre-specified tier-2 families.** C-line versions target the **appearance** family, where A2 locates the room (background, lighting). D-line versions target the **geometric** family.
2. **E7 (exploratory, language grounding).** Goal #1 is "put the bowl on the stove", and object #5 is "pick up the tomato sauce and place it in the basket". LIBERO-goal tasks share one scene, so only the instruction tells which future to expect. Hypothesis: foresight training pushes the shared backbone toward the visual future and weakens language grounding. Its harm is then larger where the scene does not determine the goal (LIBERO-goal) and on the language axis.
   - Supporting observation: on the language axis, 18 of 19 foresight runs are below the T0 seed mean (19.0%).
   - Check: `deep_diag.py` A6 (by suite and on the language axis, per seed).
   - If it holds, it supports remedies that keep the backbone's language pathway: detach, the drift penalty, and language-conditioned foresight targets as a later version.
   - **E7 tests, registered with predictions** (exploratory):
     - (a) A6 on held-out: LIBERO-goal and the language axis are below T0 for most conditions and seeds.
     - (b) A6-dev: the same direction on the pilot's dev split, which has different tasks (goal 0, 2, 4); an independent replication.
     - (c) **Instruction-removal test** (vanilla LIBERO-goal and LIBERO-spatial, 10 tasks × 5 initial states each, as changed in Section 2b item 9; GPU about 5 h; code in the next delivery):
       - T0, T2-TR, T3-TR and T5-TR seed 0 are evaluated once with the real instruction and once with an uninformative one ("complete the task", via `AUGUR_DIAG_LANG`).
       - Prediction: the success drop when the instruction is removed is at least 10 points smaller for at least two of the three foresight models than for T0.
       - These are vanilla tasks seen in training, not the LIBERO-Plus/PRO held-out evaluation.
     - (d) Mechanism: in the conditional analysis, imagination error on LIBERO-goal is higher than on the other suites; and the drift penalty and detach raise LIBERO-goal and the language axis relative to their starting runs.
     - E7 counts as supported only if (a), (b) and (c) all hold.
3. **E8 (exploratory, where imagination helps).** TT − TR per axis, per target and seed (held-out, 2026-11-27):

   | Axis | T2 | T3 | T5 | Pattern |
   |---|---|---|---|---|
   | Camera viewpoint | 0, 0, +2.3 | +11.9, +4.8, +2.4 | −3.6, −10.7 | TT ≥ TR in 6 of 6 semantic-target pairs; worse for flow |
   | Sensor noise | −9.5, −9.5, +2.4 | −1.2, −2.3, −4.8 | −15.4, −2.4 | worse in 7 of 8 |
   | Robot initial state | −15.4, −5.9, +1.2 | −9.6, −2.4, −2.4 | −2.3, −17.8 | worse in 7 of 8 |

   - Hypothesis: semantic imagination is fairly invariant to viewpoint and gives a stable summary when the camera moves. Flow imagination is tied to the viewpoint. Imagination from noisy or out-of-distribution observations is wrong and misleads the action.
   - This would also explain why flow is the most harmful target (M4).
   - Each axis has 84 episodes (single-difference SE about 4–5 points), so this rests on the consistency of directions, not on any single value.
   - Predictions for the conditional analysis:
     - imagination error is lower on the camera axis than on the sensor-noise and initial-state axes, for T2 and T3;
     - for T5 it is high on the camera axis as well.
   - If these hold, they support imagination gated by its estimated reliability (Section 6-4).
   - **Qualitative videos** (next code delivery; about 20 min GPU): T3-TR and T3-TT seed 0, about 10 episodes each on the initial-state and camera axes of the dev list, recorded to see how the action goes wrong or right. Illustration only, no statistics.
4. **E6 (exploratory).** Foresight's effect differs by task in a way shared across conditions (goal #1 harmed, object #5 helped). The task contents are inspected from `env/libero_task_names.json`. This is direction only: held-out task patterns are never used to set a method's parameters.

## 4. D-line diagnostics (exploratory, `scripts/d_line_diag.py`)

On held-out results (direction only) and replicated on the pilot's dev results:

1. Share of episodes TT solves and TR does not, and the reverse, per axis.
2. Luck-corrected ceiling of per-episode switching.
   - excess = oracle gain (TR, TT) − mean oracle gain between two seeds of the same condition;
   - ceiling = max(TR, TT) + excess, reported against T0.
3. Consistency of TT wins across seeds and targets (phi, within-axis shuffle null).
4. Predictability of TT wins from pre-action information (axis, task, suite, difficulty), fitted on other seeds and scored on the held-out seed.

**Rule.** These analyses use held-out data, so they may set direction only. Any gate threshold or rule is fitted on the dev split. Held-out data is used once, for final confirmation.

## 5. Remedy protocol (C-line and D-line)

Unchanged from `log/008_decisions_draft.md` Section C, restated here as registered:

1. Candidate families:
   - weight space;
   - constraining backbone drift;
   - appearance-invariant foresight;
   - human-video data;
   - switching test-time imagination by foresight error.
2. Selection on the dev split only.
3. **Advancement**: compared with the mean of all T0 seeds evaluated on the same list.
   - Seed 0 ≥ +3 triggers seed 1.
   - The candidate advances only if the mean of the two seeds is ≥ +3 and each seed is ≥ +1.
   - The expected false-advance rate (Section 3b, A1) is reported with every screening table.
4. **Confirm before searching further**: an advancing method is confirmed with more seeds before new candidates are added.
5. **Versions**, no limit on their number. Each version:
   - is frozen;
   - has its change, predictions and target tier registered before it runs;
   - makes one diagnosis-justified change;
   - is evaluated on a fresh pool of LIBERO-Plus variants (`scripts/variant_pool.py` counts them). If no unused variants remain, new initial-state seeds of unused variant × seed combinations are used, and this is stated.
6. **Success** (two seeds), with two tiers:
   - Tier 1: overall +5 over T0.
   - Tier 2: a pre-specified family (appearance or geometric, LOG-001) +5, no other family below −3, and, at held-out confirmation, that family must also beat T0-C.
7. **Stopping window 2027-01-15 to 2027-02-10.**
   - At the 1/15 checkpoint, continue only if one of these holds:
     - the best version is ≥ +3.5 overall or ≥ +4 on the specified family (two seeds); or
     - each of the last two versions improved by ≥ +1.5.
   - After that, check weekly; each decision and its data are logged.
   - Latest end 2/10, or 3/15 if the RSS Extension Charter includes the remedy.
   - If nothing meets the criteria at the stop, the best dev version is evaluated on held-out with 3 seeds and labeled exploratory.
8. **Final confirmation** once on held-out: 3 seeds for arXiv v1, 5 for v2; vs T0 and T0-C.
9. **Report everything**, including failures.
10. **D-line decision** (about 12/10): develop error-gated imagination only if TT clearly beats TR on low-error episodes (E4) and Section 4 shows an excess clearly above 0. Otherwise the D-line is written up as a mechanistic conclusion.

## 6. Round 1 (C-line), registered (`scripts/make_pilot2_queue.py`, `runs/queue/pilot2/pilot2.jsonl`)

**Screening setup**:
- dev split, pilot list (LIBERO-Plus 420 episodes; PRO Position is 0% on dev and is skipped);
- single seed (0);
- paired against T0 of the same seed;
- report: `scripts/pilot2_report.py`.

Round 1 reuses the pilot list because the reference runs (T0, T3-TR, T3-TT, T3-R) were evaluated on it. Later versions use fresh pools.

### 6-1. Weight space (no training)

Expert initialisation: the action expert is trained from scratch.
- Runs with the same seed share its initial weights: it is created before any foresight-specific random draw.
- Different seeds do not share them.
- `w_sim` checks this from the trained weights (`scripts/weight_similarity.py`) before any evaluation is read.

| Candidate | Definition | Prediction |
|---|---|---|
| w_interp_t3tr_s0_a30/50/70 | T3-TR s0 moved toward T0 s0 (weight on T0 0.3 / 0.5 / 0.7), merged weights | Between the two endpoints, within ±2 of T0; does not advance |
| w_interp_t3r_s0_a50 | T3-R s0 halfway to T0 s0 | Recovers most of T3-R s0's deficit (above T3-R s0 by ≥ +3), but not above T0 + 3 |
| w_ckptavg_t0_s0 | T0 s0 checkpoints 20k, 25k, 30k averaged (no training beyond S) | 0 to +2 vs T0 s0 |
| w_soup_t0 | T0 seeds 0, 1, 2 averaged | Below T0 by more than 10 (different expert initialisations); if `w_sim` shows a shared initialisation instead, about T0 |

### 6-2. Training-based remedies (seed 0, from `runs/pretrain/t3_hr_s0`, S = 30,000 steps, otherwise the LOG-004/005 recipe)

Order in the queue: invar, drift, detach.

**m_invar_t3tr_s0 (appearance-invariant foresight)**
- Definition: T3-TR plus λ · w · MSE(ẑ(view 2), stop-grad ẑ), with w = 1.0 and λ = 0.1.
- View 2 is the first half of the batch with an extra colour jitter (brightness, contrast and saturation 0.5; hue 0.1; no shift).
- Prediction: appearance family ≥ +3 over T3-TR s0, mainly background and lighting; geometric family within ±2; overall ≥ +2 over T0.

**m_drift_t3tr_s0 (drift penalty)**
- Definition: T3-TR plus λ_d · D, where D = Σ‖scale·B·A‖²_F over the LoRA projections.
- λ_d is set so that at T3-TR s0's final drift the penalty equals 0.1 × its final loss (0.364).
- Prediction: Plus moves toward or above T0 (0 to +3); appearance family ≥ +2 over T3-TR s0.

**m_detach_t3tt_s0 (no backbone update from foresight)**
- Definition: T3-TT where the foresight loss does not update LoRA. Queries, head and TT conditioning still learn from it, and the action loss is unchanged.
- In TR mode this switch would make the action pathway equivalent to T0, so it is tested in TT mode.
- Prediction (E5): initial-state axis ≥ +3 over T3-TT s0; overall ≥ T3-TR s0 − 1.

**m_invarrc_t3tr_s0 (appearance-invariant foresight, texture-level view)**, added 2026-11-27, last in the round-1 order:
- Definition: as m_invar, but view 2 is a random convolution (RandConv). A random k × k colour filter, k in {1, 3, 5, 7}, is min-max rescaled and mixed with the image by α ~ U(0, 1). This changes textures as well as colours.
- Rationale: the weak seeds lose most on the background-texture axis (Section 2, item 2), which a colour jitter cannot imitate.
- Prediction: background ≥ +5 over T3-TR s0; appearance family ≥ +3; geometric within ±2.

**T0-C moved earlier.** T0-C (LOG-003 Section 5; deferred in LOG-007) is implemented in the next code delivery and run on the dev list, seed 0, before the freed-slot allocation. It is the augmentation-only control that any appearance remedy must beat for tier 2, so seeing it early tells whether an appearance gain is specific to foresight. This changes scheduling only.

Implementation and tests: `scripts/train_augur.py` (env switches, off by default) and `scripts/test_remedies.py`. The switches are recorded in each checkpoint's `augur_train.json`.

### 6-3. After round 1 (until the Stage-1 freeze, 2026-12-04 18:00)

- **Conditional analysis** (E3, E4): re-evaluate T2-TT, T3-TT and T5-TT seed 0 on the dev pilot list with per-step logging of the imagined future. The logging code and its test are delivered separately and registered in an addendum before they run.
- **Freed slot rule.** The GPU time left after round 1 and the conditional analysis is allocated when round 1 ends, in this order:
  1. second seed (seed 1) of every candidate that advanced, best first;
  2. if none advanced, and Section 4 shows a mean excess > +2 with significant same-target consistency in at least half of the pairs: one D-line version;
  3. otherwise, the cause-map tests of Section 9 in this order: C5 dose (λ = 0.03), C6 horizon (0.5 s); then one C-line version justified by the drift and appearance-sensitivity analysis (E1).

  Every such version is registered in an addendum before it starts.
- **Representation drift and appearance sensitivity** (E1) for all 24 models: GPU, a few hours. The code is delivered separately and registered in the same addendum.

### 6-4. D-line: first diagnostics seen, and the first candidate version (registered now)

**D-line diagnostics seen on 2026-11-27** (Section 4; exploratory; T5 with 2 seeds):

- Luck-corrected excess of per-episode switching is about 0 on both splits:
  - held-out: −2.6 to +1.7;
  - dev: −2.5 to +4.4.
- The ceiling against T0 is −4.2 to +3.9 on held-out.
- A gate from pre-action information gains at most +2.1 over TR on held-out (axis × task) and about 0 on dev.
- Conclusion: switching between the existing TR and TT behaviours cannot reach tier 1. The present imagination adds little that TR lacks.
- The consistency of TT wins across seeds on held-out (5 of 7 same-target pairs with p < 0.05) is not seen on dev. It may only reflect borderline episodes that any model sometimes solves. A control is added to `d_line_diag.py`: the same consistency for wins between two seeds of one condition.
- On the initial-state axis, TR-only successes far outnumber TT-only successes (e.g., T2 s0 18% vs 2%; T5 s1 20% vs 2%).

**Diagnosis.** The current TT models start below T0 (T3-TT −1.1, T2-TT −3.2, T5-TT about −9). From the first step, imagination is fed into the action expert through a randomly initialised projection. The D-line therefore has to repair harm before it can add anything.

**D-line candidate version 1, `d1_gate_t3tt` (definition and predictions registered now).** The start point is moved to TR, so that imagination can only add:

1. Zero-initialised gate: the conditioning tokens are multiplied by a learnable scalar g initialised at 0, so that at step 0 the TT model's actions equal the TR model's.
2. Imagination dropout: with probability 0.5 per sample, the conditioning tokens are dropped during training, so one model learns to act with and without imagination.

Everything else is as T3-TT: `t3_hr` pretraining, S steps, seed 0, dev pilot list.

Predictions:
- overall ≥ T3-TR s0 − 1;
- initial-state axis no longer below TR (≥ T3-TR s0 − 1 on that axis);
- the learned g stays small if imagination carries no extra information.

Scheduling follows the freed-slot rule of Section 6-3: before the Stage-1 freeze only if no C-line candidate advanced and the D-line shows signal; otherwise it is the first D-line version after 2026-12-05. The code and its CPU test are delivered with the conditional-analysis logging and recorded in the addendum.

**Order of the geometric targets.**

1. Robot initial state first. It is the most consistent harm: TT < TR in 7 of 8 pairs.
2. Object layout second. TT is also below TR there, mostly for T3 and T5, less consistently.

The conditional analysis records imagination error on both axes. A layout-specific version is registered only if the error on that axis is high and goes with TT failures. Both axes belong to the geometric family, the tier-2 target for D-line versions.

**Uncertainty-gated imagination** is a candidate after the conditional analysis: use the imagined future only when the model's own estimate of its foresight error is low. It is justified only if E3 (a) and (b) hold.

**Perfect-foresight test (O1; registered now; code in the next delivery; about 30 min GPU per model).** Does accurate imagination carry extra value at all?
- Setup: on demonstration episodes held out from training (the 1-in-50 validation split of LOG-005), T2-TT, T3-TT and T5-TT seed 0 predict action chunks under three conditionings:
  - (i) the model's own imagined future;
  - (ii) the true future target, computed from the frame 1 s later with that model's target function;
  - (iii) shuffled imagination, taken from another episode.
- Measure: action-chunk MSE, overall and per suite.
- Predictions:
  - (a) For T2 and T3, (ii) lowers the action error by ≥ 10% relative to (i). Accurate imagination has value, so making imagination more accurate (C6, C3) is worth GPU time.
  - (b) The gain of (ii) over (i) is largest on LIBERO-goal, where the future also tells which task is meant (E7).
  - (c) (i) is better than (iii). If (i) ≈ (iii), the current imagination carries no usable information.
- If (a) fails, the D-line's upside is capped at repairing harm (about T0), and the remaining D-line effort moves to the C-line.
- Limits: this is open-loop action error, not closed-loop success; the models were trained on their own imagination, so (ii) is a mild distribution shift. It estimates an upper bound and is read together with the conditional analysis.

**Further D-line versions** follow the Section 5 protocol, each justified by diagnosis. Candidates are training with unusual start poses (if E3 holds) and uncertainty-weighted conditioning. A two-stage variant is a third candidate: TR first, then imagination added through the zero-initialised gate, starting from the best available TR model, including a C-line winner.

## 7. Deferred (unchanged)

T4, T5-R, T0-C, TW-S, the H15 reference row, 5 seeds, the other 4 LIBERO-PRO axes, the full M2/M3 analysis, and more human video. All follow their original decision rules.

## 8. Release plan (registered now; contents depend on the outcome)

Released once accepted or with arXiv v2 (whichever is first), after an independent reproduction from a clean environment. Nothing that identifies the authors is linked during review.

**Released in every outcome**
1. **Robustness evaluation toolkit**:
   - paired LIBERO-Plus / LIBERO-PRO evaluation by shift type (`eval_mixed.py`, `eval_plan.py`, the sampling lists);
   - the multi-seed two-level bootstrap report (`stage1_report.py`);
   - seed decomposition (`seed_diag.py`);
   - D-line diagnostics (`d_line_diag.py`).
2. **Foresight module for SmolVLA**: targets T2/T3/T5 × modes TR/TT, as a LeRobot add-on (`augur_foresight.py`, `train_augur.py`, cache builders).
3. **Pre-registration record**: LOG-001 onward in English and Chinese, with the commands that reproduce every table.

**Released in addition if a remedy meets a success criterion**
4. **The remedy** as a training switch or pip package for LeRobot.
5. The confirmation checkpoints and a one-command reproduction of the final result.

**Licences**
- Something-Something v2 is research-only. Its frames and target caches are not redistributed, and checkpoints pretrained on it are marked research-use.
- LIBERO, LIBERO-Plus, LIBERO-PRO, SmolVLM2 and LeRobot permit release (LOG-005 Section 10).

**In the Stage-1 paper**, the release is stated without a link. Suggested wording: "We will release the evaluation toolkit, the foresight module, the pre-registration record and all checkpoints."

## 9. Cause map: why might foresight not help, and what covers each cause (added 2026-11-27)

The directions in Sections 3, 3b and 6 came from looking at the data, and several clues (E6–E8) were found by scanning many slices: 7 axes × 3 targets × suites × 28 tasks. Some consistent-looking patterns are therefore expected by chance. This map lists the candidate causes systematically, so that gaps are visible.

Rules:
- A clue found by scanning counts only after an independent check: the dev split, a new experiment, or fresh variants.
- Each cause is tested before a method built on it receives GPU time beyond screening.

| # | Candidate cause | Evidence so far | Test (when) | Remedy candidate (status) |
|---|---|---|---|---|
| C1 | Foresight gradients reshape the shared backbone | TR conditions are also below T0 (T2-TR −2.9 in 3/3 seeds) | detach, drift penalty (12/1, 11/30); drift analysis E1 (12/2) | drift penalty, detach (round 1); PCGrad-style gradient projection (candidate) |
| C2 | The representation becomes appearance-sensitive | Weak seeds lose on background and lighting at every difficulty level (A3) | Appearance-sensitivity analysis E1 (12/2) | invariance with colour and with RandConv views (round 1); must beat T0-C (12/3) |
| C3 | Language grounding weakens | Language axis 18/19 below the T0 mean; goal #1 repeatedly harmed (E7) | A6 held-out and dev (11/28); instruction removal (12/2) | language-conditioned foresight (candidate, after E7) |
| C4 | Imagination is wrong out of distribution | Initial state and noise worse in 7/8 pairs; camera not worse for semantic targets (E8) | Conditional analysis (12/3) | zero-init gate with imagination dropout (registered); reliability-gated imagination (candidate, after E3/E8) |
| C5 | Foresight competes with the action objective (weight too high) | Never varied: λ = 0.1 fixed | **Dose test**: T3-TR with λ = 0.03 and 0.3, seed 0 (not yet run) | lower λ, or a λ schedule (candidate) |
| C6 | The horizon is too long, so imagination is too hard | Never varied: 1 s fixed; flow (hardest) is the most harmful | **Horizon test**: T3-TT with a 0.5 s horizon (+5 frames; T2 and T3 targets need only a new future index, T5 needs new flow) (not yet run) | shorter horizon (candidate) |
| C7 | The target is the wrong representation | M4: flow is worse than semantic targets | Done (stage-1); T4 deferred | semantic targets preferred |
| C8 | Seed instability hides small effects | Seed SD 2.4; single-seed screening gives 23% false advances (A1) | Weight space (11/29) | weight averaging (round 1); two-seed screening rule (in force) |
| C9 | Ceiling: many episodes need a capability no variant has | 28% never solved; camera, language, noise and initial state 36–46% (A2) | Done | not a remedy target; tier 1 is hard, so tier 2 (appearance) is the main target |

**Gaps closed by this map.** C5 (dose) and C6 (horizon) are the most basic knobs and had not been varied. Each is about 13 h GPU per seed. They are registered as the first candidates after round 1:
- they run in the freed slot if no candidate needs a second seed on 12/2;
- otherwise they run first after 2026-12-05.

Predictions:
- **C5**: if competition is a cause, λ = 0.03 is closer to T0 than λ = 0.1, and λ = 0.3 is further below it (a monotone dose response on the Plus mean and on the language axis).
- **C6**: if imagination difficulty is a cause, the 0.5 s horizon reduces TT's harm on the initial-state and noise axes by ≥ 3 points relative to T3-TT s0.
