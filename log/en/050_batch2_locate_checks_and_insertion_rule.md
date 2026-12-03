# LOG-050: second batch, part 1 — where the test-time harm sits (L1–L3), the rule for inserting investigations, and the arXiv v1 requirement

> English version. The Chinese version is `log/050_batch2_locate_checks_and_insertion_rule.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-03 (UTC+8)
- Previous: LOG-049 (`prereg-v44`, commit 81d9e82)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-049, and the output of the `ttinv1` check (appearance −0.8, geometric +6.7 against T3-TT s0; n 420).
  - Not seen, because none exists: any result of L1–L3, any candidate-diversity result, any result of `slot2`, and any lookahead readout.
  - The commit command refuses to run if `runs/locate`, `runs/s2/m_invarrc_t3tt_s0`, `runs/o1/m_invarrc_t3tt_s0`, `runs/cand_div/*.npz` or `runs/pilot2/slots/slot2.done` exists.
- Not changed: every earlier prediction, threshold and rule, except the registration dates of Section 4.

## 1. Why these checks

**What is known.**
- S5 measures how far the appearance views move the *imagined future* that is fed to the action expert.
- In `m_invarrc_t3tt_s0`, the RandConv view moves it 65% less than in T3-TT s0 (S5-c).
- Yet its dev appearance family is −0.8 against T3-TT s0, while its geometric family is +6.7 (one seed, n 420).

**Three readings.**
1. The appearance harm reaches the actions mostly through the direct image path, which an invariant imagination does not touch.
2. The imagination is still inaccurate in the directions the actions use, whatever the view.
3. The synthetic views differ from the LIBERO-Plus perturbations.

L1 tests reading 1 and L2 tests reading 2, both offline. Reading 3 has no cheap test; it is stated as a limitation. L3 checks whether the E1-k result is more than a difference between pretraining groups.

## 2. Rule for inserting investigations (from now on)

**Cheap investigations.** These need no training and at most about 3 h of GPU.
- When a result points to one, it may be inserted at once.
- It is registered with its predictions in a log before it runs.
- Before the freeze, it is placed so that d1_gate's offline checks still end before 2026-12-05 06:00. Otherwise it waits until after the freeze.

**Expensive investigations.** These include any training or more than about 3 h of GPU.
- One is inserted only if the following still end before 2026-12-22: the oracle gate, R1–R4, and every registered seed-0 version.
- It too is registered before it runs.

**Unchanged.** No new method after 2027-01-08; the stop window is 2027-01-01 to 01-15.

## 3. L1–L3

All three compare `m_invarrc_t3tt_s0` with T3-TT s0 on the rows, views and noise of the earlier runs, so no new seed is chosen. One seed each; exploratory.

| Check | Code | Registered prediction |
|---|---|---|
| **L1-a** | `s2_paths.py` on `m_invarrc_t3tt_s0`; against `runs/s2/t3_tt_s0` | The action harm through the imagination (z_only − clean), averaged over the 3 views, is ≥ 30% lower than T3-TT s0's |
| **L1-b** | same | The total action harm (full − clean), averaged over the 3 views, is less than 30% lower than T3-TT s0's |
| **L2** | `o1_test.py` on `m_invarrc_t3tt_s0`; against `runs/o1/t3_tt_s0` | The relative gain from the true future, (own − true) / own, is ≥ 0.8 × T3-TT s0's |
| **L3** | `locate_tt.py`, from `runs/e1` (CPU) | Within pretraining groups (models demeaned within their group), ρ(asens, appearance) − ρ(fsens, appearance) < 0. The 90% bootstrap, with models resampled within groups, is printed as descriptive |

**Measures.**
- L1 uses action MSE against the demonstrations over the full chunk, as in S2 (LOG-019).
- L2 uses the same measure as O1 (LOG-010).
- O1's imagination error is printed but not compared across models, because the T3 target passes through each model's own text layers.

**Reading.**

| L1-a | L1-b | L2 | Reading for the paper |
|---|---|---|---|
| holds | holds | — | Appearance harm reaches the actions mostly by the direct image path (reading 1) |
| — | — | holds | The imagination remains inaccurate where the actions use it (reading 2) |
| holds | not shown | not shown | Offline harm shrinks without a closed-loop gain; reading 3 becomes the main candidate |

- Results are reported whichever way they fall.
- The readings guide the design of the next C-line and D-line versions (Section 4). They are not claims of the Stage-1 paper beyond "one seed, exploratory".

**Jobs.** `scripts/make_locate_jobs.py` makes three jobs, inserted right after `cand_div_report2`:
- `loc_s2`: about 15 min;
- `loc_o1`: about 20–30 min;
- `loc_report`: CPU, writes `runs/locate/report.txt`.

The two GPU jobs start only before 2026-12-04 12:00 and never block the queue. They run online, as LOG-049 fixed for candidate diversity.

**Cost.** About 45 min of GPU. d1_gate is then expected about 04:15 on 2026-12-05 and its offline checks about 05:15, still before the freeze. This assumes attempt 2 of `slot2` finishes.

## 4. Registered now; code and exact settings registered before each runs

**arXiv v1 requirement.**
- The oracle gate (LOG-022 Section 2-4: full dev list, seed 0, oracle ≥ +3 over random choice) and R1–R4 (LOG-022 Section 2-5) finish before arXiv v1.
- v1 targets 2026-12-15 and may wait for them until 2026-12-22.
- If they are still unfinished on 2026-12-22, v1 is posted anyway and lists them as pending. The paper then calls nothing "reasoning", and the reasoning line stays a hypothesis with a registered test.

**Deviation from LOG-040.**
- LOG-040 said the oracle test and W1 would be written and registered on 2026-12-03. Their code is not written today.
- Their predictions stay as registered: the gate ≥ +3 (LOG-022), and W1 with AUC(SWE) − AUC(err_early) ≥ 0.05 (LOG-029).
- Their implementations are registered in a log with their code before they run. The target is 2026-12-04; the latest is the first day after the freeze on which they would start.

**C-line seed 0.**
- k1 and k3 hold, so LOG-039 applies: the first C-line version after the freeze weights the invariance loss by action sensitivity.
- Its exact form, weight, views and screening prediction are registered after L1–L3, before it trains (planned 2026-12-05 evening).
- If L1 shows that the harm goes through the direct path, the version uses invariance in action space.

**D-line seed 0** (the action reads a representation instead of, or beside, the imagination):
- registered after L1–L2, before it trains;
- its form depends on which reading holds (Section 3).

**Remaining reasoning-line cells** (after the freeze, descriptive, not part of the Stage-1 criterion of LOG-048):
- the T5-TT ruler: lookahead fs4 against n1 on T5-TT s0, after the two-frame flow-target code is written;
- the horizon cell: the same on `c6_horizon_t3tt_s0` (0.5 s foresight), after it is trained.

Each uses the form of t2-dir: (fs4 − n1) ≥ 0 and > −2.3.
