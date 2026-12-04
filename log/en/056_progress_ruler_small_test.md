# LOG-056: a conditional small selection test with the progress ruler; the T2 gate stays

> English version. The Chinese version is `log/056_progress_ruler_small_test.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-04 (UTC+8)
- Previous: LOG-055 (`prereg-v50`, commit faf50c1)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-055.
  - Not seen, because none exists: the fresh-episode confirmation, any ruler check-up result, the progress basis.
  - The commit command refuses to run if `runs/eval/la2/confirm/report.txt`, `runs/pg` or `runs/eval/rlog/report.txt` exists.

## 1. The registered T2 gate is kept whatever the confirmation shows

- The oracle gate with the ruler chosen under LOG-051 (fs4_t2) runs on the full dev list and is reported (LOG-053).
- The fresh-episode confirmation is descriptive (LOG-051). Its result changes neither whether the gate runs nor its order.
- A further gate with another ruler is registered in batch 3, from the ruler check-up. It runs after the T2 gate and is reported beside it, together with the number of rulers tried.

## 2. Small selection test with the progress ruler (exploratory, after the freeze)

- **Selection run.** T3-TT s0 with `sk:4`, using the progress basis of LOG-055 as the subspace. It runs on the same 44 rows as the check-up (every 10th dev row, offset 2).
- **Control.** The check-up's own T3-TT run on the same rows. There, the executed candidate is drawn at random among 4 from the same generator, which is the registered random-choice control. So no extra control run is needed.
- **Condition.** The test runs only if the check-up report does not mark pg "not promising" (`la_guard.py --skip-if`). It starts only before 2026-12-05 12:00.
- **Report.** `scripts/pgtest_report.py` gives the success of both runs, the difference and a paired bootstrap 90% interval. The result is descriptive only. With 44 episodes the interval is about ±11 points.
- **Queue.** After `rlog_report`, before `eval_official_smolvla_libero`; about 1.2 h. It ends around 08:15 on 2026-12-05, after the 07:30 freeze, and is reported as a post-freeze result (LOG-049).
