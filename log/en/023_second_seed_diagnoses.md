# LOG-023: S2 and S3 on a second seed; amendment to the LOG-022 rule

> English version. The Chinese version is `log/023_second_seed_diagnoses.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-022 (`prereg-v17`, commit cf9225f)
- Status statement. At the commit of this log:
  - O2 is still training. O2, S2, S3, every remedy, T0-C and E1 have produced no result.
  - The commit command refuses to run if `runs/o2/report.txt` exists.
- Reason:
  - Every diagnosis so far uses seed-0 models only.
  - The seed SD is about 2.6 points, and seed-0 runs have been extreme in both directions: T3-R s0 was −8.2 against T0, and T3-TR s0 is +3.5 on dev.
  - LOG-022 picks the direction after 2026-12-05 partly from S3. A seed-0 artefact could send two weeks of work the wrong way.

---

## 1. New jobs (after `s3_report`)

| Job | Checkpoint |
|---|---|
| `s2_t2_tt_s1`, `s3_t2_tt_s1` | `runs/train/stage1/t2_tt_s1` |
| `s2_t3_tt_s1`, `s3_t3_tt_s1` | `runs/train/pilot/t3_tt_s1` |
| `s2_t5_tt_s1`, `s3_t5_tt_s1` | `runs/train/pilot/t5_tt_s1` |
| `s2_report_s1`, `s3_report_s1` | write `runs/s2/report_s1.txt` and `runs/s3/report_s1.txt` |

- The method, rows, noise, views and directions are as in LOG-019 Section 3 and LOG-020. Only the checkpoint differs.
- The report functions now also print S2-a, S2-b, S3-a and S3-b for the seed-1 models. The computation is unchanged.
- Cost: about 2.5 h, all offline. Every later job shifts by about the same amount.

## 2. Amendment to LOG-022

- **S3-ok** now requires S3-a for both T2-TT and T3-TT, **in seed 0 and in seed 1**.
- **O2-ok** stays a single-seed input, because a seed-1 O2 needs about 8.5 h of training and does not fit before the freeze. The freeze record states this. If path A is selected, its first step after 2026-12-05 is O2 on seed 1, with the same mixed training and the same test. Path A continues only if O2 (a) and (b) hold again.
- **Path C's oracle test** (LOG-022 Section 2-4) runs at the start of the work after 2026-12-05, in parallel with whichever path is selected. It does not change which path is selected; it only obtains the information earlier.
- **S2** seed-1 results are reported next to seed 0. The C4 condition (LOG-019 Section 2-2, LOG-021) is **not** changed: it still reads `t3_tt_s0` only. C4 is a screening run, and its own seed-1 rule covers it.

## 3. Not changed

- No other job is added, removed or reordered.
- No prediction or rule before the freeze changes.
