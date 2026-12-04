# LOG-057: the fresh-episode confirmation did not reproduce; the ruler check-up moves before the closed-loop check; the closed-loop check enters Stage 1 as a post-freeze result

> English version. The Chinese version is `log/057_confirmation_result_queue_order.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-04 (UTC+8)
- Previous: LOG-056 (`prereg-v51`, commit 1e8375a)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-056; the fresh-episode confirmation (`runs/eval/la2/confirm/report.txt`); the two smoke runs (`rlog_smoke`, `rlog_smoke_pg`, both rc 0 with `c0000.npz`); the progress basis summary (`runs/pg/t3_tt_s0/summary.json`).
  - Not seen, because none exists: d1_gate, its offline checks, the closed-loop on-versus-masked check, any ruler check-up result, the progress-ruler small test.
  - The commit command refuses to run if `runs/eval/rlog/report.txt` exists, or if any job moved or edited here has a done file.

## 1. Fresh-episode confirmation (LOG-051): not reproduced

| | Success |
|---|---|
| N = 1 | 45.0 |
| fs4_t2 (the chosen ruler) | 35.0 |
| difference | **−10.0**, 90% interval [−22.5, +0.0] |

- The chosen ruler gained +2.3 on the pilot episodes; on fresh episodes it did not.
- **Deviation.** LOG-051 expected about 44 fresh episodes. The run used 40. The rows were the registered ones (every 10th dev row, offset 5); "about 44" was an estimate. Nothing was dropped after seeing results.
- **Consequences, all as registered:**
  - The T2 gate runs on the full dev list unchanged (LOG-056 Section 1).
  - The abstract keeps the LOG-048 wording ("preliminary sign") and adds, beside it, "not reproduced on 40 fresh episodes" (LOG-051).
- Progress basis (LOG-055), descriptive: the three directions shown have phase R² 0.30, 0.22 and 0.16, against 0.03–0.04 for the imagination as a whole (S5-a).

## 2. Correction of LOG-054 Section 4, and the new order

- LOG-054 expected the ruler check-up to end around 06:50 on 2026-12-05. That estimate was wrong.
- The main check-up jobs were inserted after `d1gate_off_report`. Before that job sits `eval_ttoff_d1_gate_t3tt_s0` (LOG-036), about 4.5 h.
- With that order, the check-up would start around 09:15. Its registered 07:00 guard (LOG-054) would then skip it, and the progress-ruler test would have no input.
- **New order** (order only):

| Job | Expected time on 2026-12-05 |
|---|---|
| d1_gate, `s1_report_gate`, `o1_d1_gate_t3tt_s0`, `d1gate_off_offline` (unchanged) | ~03:45 / ~04:45 |
| `rlog_t3tt_s0`, `rlog_t2tt_s0`, `rlog_report` | ~04:45 → ~07:10 |
| `eval_ttoff_d1_gate_t3tt_s0`, `d1gate_off_report` | ~07:10 → ~11:45 |
| `rlog_pgtest`, `rlog_pgtest_report` | ~11:45 → ~13:00 |
| `eval_official_smolvla_libero` and the rest (unchanged) | after |

- The check-up's 07:00 guard is unchanged. If d1_gate is late by more than about an hour, `rlog_t2tt_s0` records not-run, as registered.
- The progress-ruler test's guard moves from 12:00 to **15:00**, so the new order does not skip it. Its result is post-freeze and descriptive either way (LOG-056).

## 3. The closed-loop check in Stage 1

- LOG-035 registered the check and its reading rule (masked − on ≥ +3: the imagination harms at test time; ≤ −3: it helps; otherwise no clear difference). LOG-035 and LOG-040 registered that a result ending after the freeze is reported as post-freeze.
- LOG-036 stated that this result decides the wording of the core finding: misleading at test time, or dependency from training.
- **Rule.** If `d1gate_off_report` ends by 2026-12-05 13:00, Stage 1 reports its result, labelled post-freeze, read by the LOG-035 rule. Otherwise Stage 1 says only that the check is registered and reported in the full version.
- The freeze (07:30) and every number frozen at it are unchanged.

## 4. Not changed

- Every earlier prediction, criterion and rule, including the LOG-035 reading rule, the gate (LOG-022, LOG-053) and the freeze time.
- No job is removed.
