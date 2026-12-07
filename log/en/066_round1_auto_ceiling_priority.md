# LOG-066: C-line and T2 pass@2 results; two deviations; reasoning line first (amends LOG-063 rule 7); per-step ceiling and S6; round 1 decided automatically by registered rules

> English version. The Chinese version is `log/066_round1_auto_ceiling_priority.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-07 (UTC+8)
- Previous: LOG-065 (`prereg-v60`); path fix `prereg-v61` (section 2)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-065; the C-line result (`c_actinv_t3tr_s0`, section 1); the T2-TT pass@2 (section 1); the failed smoke job (section 2).
  - Not seen: any output of the direction-B model (its training is running); S1; the direction-B gate; W1, S4 and the T3-TT pass@2; any ceiling run.
  - The commit command refuses to run if the direction-B gate report, the S1 report or `runs/r1` exists.

---

## 1. Results recorded

**C line (LOG-059 2-1).** `c_actinv_t3tr_s0` (m_invar plus action-space invariance) scores 31.4 on the dev list.
- (C-1) ≥ +3 over the T0 mean (29.8): +1.7, not shown.
- (C-2) ≥ +2 over m_invar s0 (35.7): −4.3, not shown.
- As registered, the C line keeps m_invar. Reported as: weighting the invariance by action sensitivity (penalising the change of the predicted actions between views, on top of m_invar) did not add to m_invar (one seed). Not reported as harm: the gap to the two-seed m_invar mean is −3.0 with about 3 points of standard error of a difference.
- Correction of a statement made in conversation, not in any log: c_actinv is m_invar plus the action term, not the action term alone.

**T2-TT pass@2 (LOG-065).** 420 episodes, agreement 77.9% (independent). pass@1 30.4, pass@2 41.4, gain +11.1 [90% +9.4, +12.7]: **headroom confirmed**. Largest on Objects Layout, Light and Background (+15 to +16); smallest on Sensor Noise, Language and Robot Initial States (+6 to +8). The T3-TT pair follows W1.

## 2. Deviations

1. **Smoke job `b3_smoke_plog` (LOG-062) never ran.** Its job line began with environment assignments followed by a parenthesis (`VAR=x (cmd)`), which bash rejects (rc 2); all three attempts failed at once. It was re-queued on 2026-12-07 at 11:36 as `b3_smoke_plog2` (queue change only), with the direction-B checkpoint, right after its training and before `spec_s1`; it now fails loudly if no log is written. The direction-B gate does not depend on it.
2. **`pass2_report.py` path (LOG-065).** The T2-TT plain dev run is `runs/eval/cond/t2_tt_s0` (420 episodes, the same list as the gate's n1), not `runs/eval/pilot/t2_tt_s0`, which does not exist. Fixed in `prereg-v61` before any pass@2 had been computed or seen; rules, pairs and thresholds unchanged.

## 3. Priority: reasoning line first (amends LOG-063 rule 7)

- LOG-063 rule 7 ("C and D lines' confirmation jobs first") is replaced by: **the reasoning line first; the C and D lines run only confirmations**: d1_gate seed 1 (`dslot2`), m_invar seeds 2 and 3 (seed 4 to follow), m_invarrc seed 1, and the in-distribution checks. They run after the round-1 jobs of section 5 and before any deferred job.
- **Deferred** to the end of the queue (they run only when nothing else is queued): the D-line two-path method and its random control, the path-B direction check and path-B training, the stop-gradient mechanism check, c6_horizon. The two-path method and c6_horizon are not started after 2027-01-08 00:00 (LOG-063); the random control runs only if (D-1) or (D-2) of the two-path method holds.
- Reason: H3a and H3b already pass their Stage-1 rules; what the paper needs from those lines is confirmation, while the reasoning line has no pass yet. The C-line test of section 1 cost about 18 GPU hours for a negative.

## 4. Per-step ceiling and S6 (planned in LOG-065 section 3)

**Measurement** (`r1_ceiling.py`, mode `ceil:4` of `lookahead.py`). Direction-B model; 44 dev episodes (every 10th row of each suite, offset 4); probe calls 4, 12, 24 (2, 6, 12 s; one call every 5 steps). For each probe call c and candidate k (0..3), a full run in which 4 candidates are drawn at every call (dedicated generator), candidate 0 is executed everywhere except at call c, where candidate k is executed. At call c every candidate is also run open loop for 30 steps; progress at 1, 2, 3 s, success within the lookahead and the 1 s foresight error are logged. 12 runs; about 5–6 hours.

**Registered readouts** (`r1_ceiling_report.py`), with y[k] the eventual success when candidate k is chosen at call c:
- **(CEIL)** G_step = 100 × mean over (episode, call) of [max_k y − mean_k y]. ≥ +3: per-step selection is worth pursuing; < +3: it stops, and the reasoning line turns to D4 (2026-12-11).
- **(TIME)** among reached calls whose candidates' outcomes differ: AUC over (succeeding, failing) candidate pairs of the progress read at 1, 2 and 3 s (success within the lookahead counts highest); the first horizon with AUC ≥ 0.60.
- **(S6)** for scorers prog1, prog2, prog3 and fs: single-call gain G_x of the scorer's top candidate; capture ρ_x = G_x / G_step; **predicted gate gain = ρ_x × 11.1** (the T2 headroom of section 1). A gate of a design using that scorer runs only if the prediction is ≥ +3.
- **(CRIT)** m = mean over the 4 candidates of the 1 s foresight error (the direction-3 signal): AUC of m for "outcomes differ" ≥ 0.60.
- **(CRIT-S6)** the prog1 prediction restricted to calls with m ≥ θ, θ = median of m over all calls of the direction-B gate's sel run (its plog): ≥ +3.
- Descriptive: share of differing outcomes per call, G_any, determinism checks, bootstrap intervals.

## 5. Round 1, decided by rule (`r1_decide.py`, after the ceiling and S4)

| Branch | Runs if | What |
|---|---|---|
| B confirmation | the direction-B gate passes | train `b_prog_t3tt_s1`; its n1 and sel; (R1-BCONF gate) sel − n1 ≥ +3. Both seeds pass → **the reasoning line is confirmed** (LOG-063). |
| D3: longer lookahead | B gate does not pass, S5 holds, G_step ≥ +3, max(S6 prediction of prog2, prog3) ≥ +3 and above prog1's | the B model with `prog:4` and a lookahead of H = 20 (if prog2's prediction ≥ prog3's) or 30 steps; gate against the B gate's n1 |
| B + direction 3 | B gate does not pass, S5 holds, G_step ≥ +3, (CRIT) ≥ 0.60, (CRIT-S6) ≥ +3 | the B model with `bdir3:4`: the progress choice only at calls with m ≥ θ, candidate 0 elsewhere; gate against the B gate's n1 |
| 2026-12-11 (with the user) | — | D4 if S4 holds; D1 if S1 or S2 does not hold; D2 if S3 does not hold. Not started automatically. |

- **Gates** (`r1_report.py`): sel − n1 ≥ +3 on the full dev list, as every gate. A design gate that passes is "passed, pending confirmation"; its second seed is registered separately.
- **Specs for eval-only variants of the B model** (amends LOG-064's loop rule 2 for these two designs only): S5 and S6 are the specs they must meet before a gate; S1–S3 are reported. They change only how the B model's own progress head is used, so S6, measured on the same model, is the relevant check.
- **Smoke tests** (`r1_smoke.py`, about 20 minutes, before the ceiling): each new use on 2 episodes; a use whose smoke test fails is skipped by its jobs.
- **Order** after the direction-B gate and its specs: smoke tests → ceiling → its report → W1, w1_report, S4, T3 pass@2 (moved forward) → choice → B confirmation → B + direction 3 → D3 → round-1 report → confirmations (section 3) → the rest → deferred jobs.

## 6. Not changed

Every other prediction, criterion and rule, including LOG-063 (except rule 7), LOG-064 (except as stated in section 5) and LOG-065.
