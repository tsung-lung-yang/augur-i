# LOG-038: Method search after 2026-12-05: dated stop window (2027-01-01 to 01-15), selection and confirmation

> English version. The Chinese version is `log/038_search_stop_window.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-01 (UTC+8)
- Previous: LOG-037 (`prereg-v32`, commit 4f16f4b)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-037; the training progress of `m_invarrc_t3tr_s0` (no evaluation).
  - No result yet: the evaluation of `m_invarrc_t3tr_s0`, T0-C, `m_invarrc_t3tt_s0`, slot 1, d1_gate, indist, E1.
  - No candidate is ADVANCED (LOG-008 Section 5). `m_invar` has seed 0 only.
  - The commit command refuses to run if `runs/eval/pilot2/m_invarrc_t3tr_s0/plus/results.csv` or `runs/eval/pilot2/t0c_s0/plus/results.csv` exists.
- Scope: how long the method search after 2026-12-05 runs, how it stops, how the final method is selected, and how it is confirmed.
- Replaced:
  - LOG-008 Section 5, item 4 (confirm before searching further) → Section 4 below;
  - LOG-008 Section 5, item 7 (stopping window 2027-01-15 to 02-10) → Section 2 below;
  - LOG-022 Section 2-3, item 3 (per path at most two methods and 14 days of GPU time) → Section 3 below.
- Not changed:
  - no job before the freeze is added, removed or reordered;
  - no prediction or selection rule before the freeze changes;
  - LOG-008 Section 5, items 1–3, 5, 6, 8–10;
  - LOG-022 Sections 2-1, 2-2, 2-4, 2-5 and 3 (inputs, paths, path C gate and claims, freeze record).

---

## 1. Why the change

- The 14-day cap of LOG-022 is too short for diagnosis-driven rounds.
- The old window of LOG-008 (to 02-10, or 03-15 with the Charter) leaves too little time, after the RSS 2027 Extension Charter (expected 2027-02-26), for the Charter's work and the final paper (due 2027-04-16).
- The new rule allows a longer search, fixes a hard end before the Charter, and keeps the final test clean: confirmation uses only seeds and data not touched during the search.

## 2. Stop window

- The search starts after the freeze record (2026-12-04 18:00).
- **Stop day: any day from 2027-01-01 to 2027-01-15 (UTC+8), chosen by us.**
- **Hard stop: 2027-01-15 23:59 (UTC+8).** A candidate whose evaluation is not complete by the stop is excluded from selection and reported.
- **No new candidate starts training after 2027-01-08 23:59 (UTC+8).**
- **Stop record.** On the stop day, a dated log is committed and tagged before any confirmation job starts. It contains:
  - the date and the reason;
  - the full dev table of every candidate tried;
  - the selected method under Section 5.
- The paper reports the stop date, its reason and the number of candidates tried.

## 3. Directed rounds

Each round consists of a diagnosis, one method and its screening.

1. **Basis.** A new diagnosis or method must build on an existing result, such as the S_k chain (LOG-029, LOG-037) or the shift along scene-coding directions, or it must explain why an earlier method failed. The log cites that basis.
2. **Registration before running.** Each new diagnosis is registered, with its prediction, before it runs. Each method is registered as a version under LOG-008 Section 5, item 5 (one change, predictions, target tier), with a log and a tag, before it trains.
3. **Dev only.** Diagnoses use training or dev data. Methods are screened on the dev list. The held-out split and seeds 2–4 are not used.
4. **Screening per method.** LOG-008 Section 5, item 3, unchanged: seed 0 ≥ +3 over the T0 dev mean triggers seed 1. ADVANCED requires a two-seed mean ≥ +3 and each seed ≥ +1.
5. **Per path.** A path (LOG-022 Section 2-2) is closed after two consecutive methods in it fail to advance, unless a newly registered diagnosis gives a reason for the next method. There is no cap in GPU days; the window of Section 2 is the cap.
6. **Baselines fixed.** T0 and T0-C are not changed during the search.

## 4. Searching after a method advances

- An ADVANCED method does not stop the search. Its further seeds are run in the confirmation period (Section 6), not during the search.
- Reason: searching for a larger gain is allowed within the window. Confirmation on fresh seeds after the stop protects the final claim from selection among many candidates.
- At the time of this log, no candidate is ADVANCED.

## 5. Selection at the stop

In this order:

1. Among versions that meet tier 2 on dev (LOG-008 Section 5, item 6), the one with the highest two-seed dev mean on its pre-specified family.
2. If none meets tier 2: among versions that meet tier 1, the one with the highest two-seed dev mean overall.
3. If none meets either: LOG-008 Section 5, item 7, last sentence, is kept. The best dev version is evaluated on held-out with 3 seeds and labelled exploratory.

The dev comparison of the selected method with T0-C is reported in every case.

## 6. Confirmation

### 6-1. On dev, after the stop (until about 2027-01-31)

- The selected method is retrained with three fresh seeds (2, 3, 4) and evaluated on the dev list.
- T0-C seeds are trained as needed to reach three.
- **Registered prediction:** the three-fresh-seed mean is ≥ +3 over the T0 dev mean on the criterion the method was selected by (its family for tier 2, overall for tier 1), and above T0-C on that criterion.
- The result is reported whether or not the prediction holds.

### 6-2. On held-out, once, after the Extension Charter

- LOG-008 Section 5, item 8, is kept: one final held-out evaluation with 3 seeds (seeds 2–4 from Section 6-1), against T0 and T0-C.
- It runs after the Extension Charter is received (expected 2027-02-26).
- If the Charter specifies a different final test, the Charter's test is run and the difference is reported.
- If the paper is not invited to Stage 2, the held-out evaluation is still run once, by 2027-03-15.

### 6-3. Between the end of confirmation and the Charter

No new candidate is trained. Any further analysis is labelled exploratory.
