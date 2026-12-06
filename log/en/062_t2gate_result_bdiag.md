# LOG-062: T2 gate not passed; why the gate's selection run was stopped twice; direction B before the D line (order only); diagnostics of the direction-B gate, registered before its result

> English version. The Chinese version is `log/062_t2gate_result_bdiag.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-06 (UTC+8)
- Previous: LOG-061 (`prereg-v56`)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-061; the T2 gate report (`runs/eval/gate/report.txt`); `runs/b3/smoke/prog_report.txt` (ok).
  - Not seen, because none exists: any result of a batch-3 item (the C line is training); any run of the direction-B model.
  - The commit command refuses to run if `runs/eval/bgate/sel` or `runs/eval/bgate/report.txt` exists.

---

## 1. T2 gate (LOG-022, LOG-053): not passed

| Range | n | n1 | sel | gain [90%] |
|---|---|---|---|---|
| **Full dev list (the gate)** | 420 | 30.0 | 30.0 | **+0.0** [−3.6, +3.6] |
| Without the pilot episodes (registered second reading) | 376 | 29.0 | 30.3 | +1.3 [−2.4, +5.1] |
| Without pilot and confirmation episodes (descriptive) | 336 | 27.4 | 30.4 | +3.0 [−0.9, +6.8] |

- **(gate) not shown**; **(gate, without pilot) not shown**. Selecting with the fs ruler of T2-TT (fs:4) does not raise success. This agrees with the ruler check-up (LOG-054) and the fresh-episode confirmation (LOG-057).
- The third row is descriptive; it is not a pass and is reported as a weak, non-significant trend on untouched episodes.
- R1–R4 are not triggered by the T2 gate. The reasoning line's selection now rests on the direction-B gate (LOG-059 Section 2-5); its detection result is direction 3 (LOG-061, reproduced).

## 2. Operations: the gate's selection run was stopped twice (no result affected)

- `gate_sel` was stopped by the queue as stalled at 18:55 and 21:55 on 2026-12-05. Cause: with 4 candidates one suite takes 3–5 h (libero_spatial 276 min), and `eval_plan.py` prints only when a suite ends, so the job log was silent for more than the default 3 h. The eval logs show it was progressing.
- Fix (2026-12-05 23:20): a keep-alive touched the job log every 10 minutes only while the eval's `lerobot.log` was being written (so a real hang would still be caught); the queue entry of `gate_sel` now also watches its eval directory, with 6 h; the direction-B gate jobs have 6 h.
- Each attempt restarted from scratch (`oracle_gate.py --exec` renames a partial run); the report is from the third attempt, 17.76 h. Earlier partial runs are kept and were not read.

## 3. Order (order only) and travel

- The direction-B training and gate now run right after the C line, before the D line (2026-12-06 18:49), so that the reasoning line's open question is answered first (expected about 2026-12-08 19:00). The D line and everything after it keep their order.
- 2026-12-09 to 12-11: no checks. The queue continues; conditional jobs decide by their registered rules.

## 4. Diagnostics of the direction-B gate (registered now)

- **Logging.** In prog mode with a log directory, `lookahead.py` now also saves, per call: every candidate's predicted progress (before the success override), whether its 1 s look succeeded, the executed index, the progress the head reads from the imagination, and the imagination–outcome disagreement (fs). `eval_plan.py` sets the log directory for `prog:` runs. The selection itself is unchanged.
- **Diagnostics (`bdiag_report.py`, after the gate report).** Counted calls as in LOG-054.
  - **(1) Differences too small.** ratio = median (max − min of the 4 candidates' progress) / median (increase of the executed candidate's progress from one counted call to the next). **ratio < 0.25 → (1) holds**; the next version looks 2–3 s ahead or uses more candidates.
  - **(2) A timer, not task progress.** At the 4th counted call, AUC of the executed candidate's progress for later success. **AUC < 0.55 → (2) holds**; the next version trains the head on the policy's own rollouts with success labels. Descriptive: Spearman ρ of progress with the call index.
  - **(3) Select only where the imagination and the world disagree.** Episodes in the top third of the direction-3 signal (inside the sel run) against the rest: gain = success(sel) − success(n1) on the same episodes. **gain(top) − gain(rest) ≥ +5 → (3) holds**; the next version combines direction B with direction 3.
- These do not change the gate's verdict. Whatever the gate shows, the first search round (2026-12-15) uses them to choose the next version, under criteria (a)–(e) of LOG-059.
- **Smoke test.** `b3_smoke_plog` (about 5 minutes, right after the C line) runs prog:2 on 2 episodes with the smoke checkpoint and checks that the logs are written. It never blocks the queue.

## 5. Not changed

- Every earlier prediction, criterion and rule, including the direction-B gate rule and every LOG-059 item.
