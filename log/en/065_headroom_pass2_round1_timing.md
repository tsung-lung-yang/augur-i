# LOG-065: headroom on the full dev list (pass@2), registered before it is computed; the first reasoning-line design moves to 2026-12-12; a per-step ceiling and S6 are planned

> English version. The Chinese version is `log/065_headroom_pass2_round1_timing.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-06 (UTC+8)
- Previous: LOG-064 (`prereg-v59`)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-064, including the success rates of the T2-TT s0 dev evaluation and of the T2 gate's n1 run separately.
  - Not seen: their per-episode union (pass@2); the W1 run; any result of the direction-B model.
  - The commit command refuses to run if `runs/spec/pass2.txt` exists. It commits and tags first, then computes the T2-TT pair once and prints it.

---

## 1. Why

The headroom figure (best of 4 runs: 29.5% → 47.7%, LOG-046) comes from 44 episodes. Three limits were noted: (1) it is a whole-episode figure, not the ceiling of step-by-step selection; (2) the specs S1–S5 are necessary, not sufficient; (3) the sample is small. This log answers (3) now and plans (1) and (2).

## 2. Headroom on the full dev list (`pass2_report.py`)

- Per model, two existing full-dev runs with different candidate noise; on their common episodes: pass@1 = mean of the two success rates; pass@2 = share of episodes that at least one run solved.
  - T2-TT s0: the plain dev evaluation and the T2 gate's n1 run (computed now).
  - T3-TT s0: the plain dev evaluation and the W1 run (after `w1_report`, job `spec_pass2`).
- **Independence check:** if the two runs agree on more than 95% of episodes, the pair is not independent and is not judged.
- **(H) headroom confirmed:** pass@2 − pass@1 ≥ +6 points and the lower end of a paired bootstrap 90% interval > 0.

## 3. Planned, registered with their code before they run (2026-12-08 zip)

- **Per-step ceiling.** On about 40 dev episodes, at a few calls each: from the saved state, each of the 4 candidates is continued to the end of the episode with the plain policy; the eventual outcome and the predicted progress at 1, 2 and 3 s are logged. Reported: the share of calls whose candidates' outcomes differ; the gain of perfect step-wise selection over random choice; when the outcome becomes visible. Bar to be registered: if perfect step-wise selection gains less than +3 points, step-wise selection stops and the reasoning line moves to D4.
- **S6 selection accuracy**, from the same logs: at calls whose candidates' outcomes differ, how often a scorer picks one that eventually succeeds; with the ceiling, a predicted gate gain before a gate runs.

## 4. Timing

- The first reasoning-line design is registered on **2026-12-12** (after S4), not 2026-12-15. The C and D lines keep the 2026-12-14 review.

## 5. Not changed

- Every earlier prediction, criterion and rule, including LOG-063 and LOG-064.
