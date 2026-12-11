# LOG-071: round-1 results; the D1 head with a longer lookahead; the progress model's second seed and masking; v1 on 2026-12-16 with a minimal reasoning-line section

> English version. The Chinese version is `log/071_round1_results_long_lookahead_v1.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-11 (UTC+8)
- Previous: LOG-070 (`prereg-v66`)
- Status statement. Seen since LOG-070: everything in Section 1. Not seen, because none exists: the 5 s ceiling, any run of Sections 2–3, m_invar seed 4, m_invarrc seed 1. The commit command refuses to run if `runs/r1/ceil5`, `runs/r1/d1l`, `runs/r1/p1` or `runs/r1/p` exists.

---

## 1. Results seen (as reported by the queue; no rule below uses them other than as stated)

- **Direction-B gate (LOG-059):** n1 30.7, sel 31.7, +1.0 [90% −3.1, +5.0]: not passed. Diagnostics: (1) ratio 12.0: not shown; (2) AUC 0.418 < 0.55: holds (the head reads elapsed time; ρ with the call index 0.43); (3) −0.4: not shown. S1 0.883 (T3-TT −0.007): holds. S2 0.418: not shown. S3a 12.0: holds; S3b 0.486: not shown. S5 30.7 vs 26.4: holds.
- **Ceiling (LOG-066):** G_step +6.8 [+3.8, +10.2]: holds. TIME AUC 0.502 / 0.449 / 0.471 (1/2/3 s; 20 calls with differing outcomes). S6 of the B head +0.0 / −6.2 / +2.5; CRIT 0.487.
- **S4 (LOG-064):** AUC 0.648 [0.602, 0.692]: holds. **T3 pass@2:** the two runs agree on 99.0%: not judged.
- **Round 1 (LOG-066/067/069/070):** D4 gate −2.1 [−4.8, +0.5]: not passed. D1-S2 0.860: holds; D1-S6 best +2.5 (3 s; −4.9, +1.2 at 1, 2 s): not shown; no gate. D2-S2 0.854: holds; D2-S6 +0.0: not shown; no gate. D3, B + direction 3: not run by their rules.
- **Confirmation seeds:** d1_gate seed 1 32.9 ≥ TR − 1 = 32.3: **(H3b) holds on the second seed** (seeds 33.3, 32.9). m_invar seeds 0–3: 35.7, 33.1, 31.7, 29.3; mean +2.7 over T0; (C-seeds) mean ≥ +3 and each ≥ +1: **not shown**, whatever seed 4 gives (seed 3 is −0.5).

## 2. The D1 head with a longer lookahead (D1L)

- **Why.** The D1 head reads episode success well (D1-S2 0.860) but not which candidate succeeds; its predicted gate gain rises with the horizon (−4.9, +1.2, +2.5 at 1, 2, 3 s). Whether it reaches +3 at 4–5 s is the next registered question. Evaluation only; no training.
- **5 s ceiling (`r1_ceil5.py`):** as LOG-066, with each candidate run open loop for 5 s and outcome marks at 1..5 s (`AUGUR_CEIL_M=5`), on **88 fresh dev episodes** (every 5th row of each suite, offset 2; disjoint from the first ceiling). Smoke test first (2 episodes, checks 5 marks).
- **(D1L-S6):** LOG-066's S6 with the D1 head (unchanged, trained in LOG-067) on these episodes, at 1..5 s; the best horizon's predicted gate gain ≥ +3.
- **(D1L-GATE):** runs iff D1L-S6 holds (D1-S2 already holds): the D1 checkpoint, prog:4, AUGUR_LA_H = 10 × best horizon, full dev list. **(R1-D1L gate)** sel − n1 ≥ +3 against the direction-B gate's n1; a pass is "passed once, pending confirmation" (LOG-063), and the second seed and R1–R4 (LOG-070 Section 5b) are registered before they run. Not started after 2026-12-18 00:00.

## 3. The progress model: second seed and masking

- **Seen:** the direction-B model's n1 is 30.7 vs T3-TT 26.4 (one seed, descriptive).
- **(P1):** seed 1 of the same recipe (`b_prog_t3tt_s1`), n1 on the full dev list ≥ T3-TT s0 + 2 (28.4) → "the progress objective removes the test-time harm" holds on two seeds.
- **(P-MASK0), (P-MASK1):** each seed with its imagination masked at test time (`AUGUR_TT_OFF=1`, as LOG-010 Section 5, with the n1 generator (fs:1)), n1. masked − on ≤ −3 (outside the ±3 no-difference band) → the policy **uses** its imagination.
- **Combination (decided by the author on 2026-12-08; the only exception to "no new C/D-line methods"):** if (P-MASK0) holds and (P-MASK1) is not "not shown", the combination TT + progress objective + appearance invariance is registered (two seeds, bars before results) and started before 2027-01-08 23:59. Otherwise it is not run.

## 4. arXiv v1 (amends LOG-063 and LOG-069; decided by the author on 2026-12-11)

- **Path B timing:** submitted on **2026-12-16 in the evening (Taiwan, before 12-17 03:00)**, online 12-17.
- **Content (to limit leads to others):** the main line in full (measure, locate, repair; d1_gate with both seeds; m_invar with the mean and interval of all seeds then available; m_invarrc seed 1 if in; T0-C as is), and the headroom for selection (pass@2). The reasoning line in one statement: selection with the policy's own scorer did not pass its registered gates in the first round, and selection results will be reported in a later version. **Not in v1:** the round-1 diagnostics (episode-level vs candidate-level success, the horizon trend, the ceiling details), S1/S5 of the progress model and Section 3, S4, and any result of Section 2, even a pass. They go into v2 and the rebuttal. v1 makes no claim that these would contradict.

## 5. Queue (order only)

After the running `b3_m_invar_t3tr_s4`: `r1_ceil5_smoke > r1_ceil5 > r1_d1l_spec > r1_d1l_sel > b3_m_invarrc_t3tr_s1 > r1_p1_train > r1_p1_n1 > r1_p_mask0 > r1_p_mask1 > gpu_hold_1226 >` the rest unchanged. Jobs that could still run at 2026-12-21 00:00 are skipped if they start too late (la_guard). `gpu_hold_1226` holds the queue until 2026-12-26 00:00 (the other project's GPU block). T0-C seed 1 and the official checkpoint are not queued yet.

## 6. Not changed

Every other prediction, criterion and rule, including LOG-038's stop window (no new candidate after 2027-01-08 23:59; stop by 2027-01-15).
