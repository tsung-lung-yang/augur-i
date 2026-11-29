# LOG-021: Correction, a skipped package (p052); the gating-ceiling B result

> English version. The Chinese version is `log/021_queue_correction.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-020 (`prereg-v15`, commit 0ebeb66)
- Status statement. At the commit of this log:
  - O1, S1, the conditional analysis and B have been seen.
  - O2, S2, S3 and every remedy have produced no result. O2 training is running.

---

## 1. What went wrong

Package p052 was meant to replace p050 and p051. It was never applied: p050, p051 and then p053 were applied. As a result:

1. **Test A stayed in the queue.** `eval_znoise_t3tt_s0` came from p050. LOG-019 as committed in 939f33f says test A is dropped and not run, but the job was still queued after `s3_report`.
2. **C4 had no S2-a condition.** `c4slot1` was queued from p050 without `--if_s2`. `decide_round1.py` had no `--if_s2` option. The LOG-019 in the repository did not state the condition either.
3. **The tag `prereg-v14` points to 1fff195.** That is the p050 version of LOG-019, which still described test A as a run. The p051 version (939f33f) has no tag, because the second `git tag prereg-v14` failed ("already exists").

## 2. Fix (this commit, before O2, S2 or any remedy has a result)

- LOG-019 is replaced by its intended version: Section 2-2 now runs C4 only if S2-a holds for T3. The text is the p052 text, written at 16:03 on 2026-11-29, before S2 existed.
- `decide_round1.py` gains `--if_s2 MODEL SHARE`. It reads `runs/s2/summary.json`; if the share is below the threshold or missing, it writes a `not-run` marker and exits.
- In the queue:
  - `eval_znoise_t3tt_s0` is removed.
  - The command of `c4slot1` becomes `--early c4_unc_t3tt_s0 --tag c4slot1 --if_s2 t3_tt_s0 0.25 --S 30000`.
  - The queue goes from 82 to 81 jobs.
- The new tag is `prereg-v16`. No existing tag is moved. Read `prereg-v14` as superseded by 939f33f and by this commit.

## 3. Correction to LOG-020

LOG-020's status statement says B had "produced no result". That is wrong. B had already been run by the p050 command block, a few seconds before commit 1fff195. Its script and pre-specified readout (median switch) were written into the package at 15:58–15:59, before the run. The output had not been read when LOG-020 was written, and S3 does not depend on it.

## 4. B result (LOG-019 Section 4)

The pre-specified readout is the median switch. The numbers are the LIBERO-Plus 7-axis mean (%) on the 420 common dev episodes, seed 0.

| | TT | TR | median switch | vs TT | vs TR | vs T0 mean | best quantile vs TR | "perfect" |
|---|---|---|---|---|---|---|---|---|
| T3 | 26.7 | 33.3 | 32.4 | +5.7 | −1.0 | +2.6 | −0.2 (q = 0.25) | 41.4 |
| T5 | 23.8 | 23.8 | 24.5 | +0.7 | +0.7 | −5.2 | +1.7 (q = 0.25) | 34.8 |

Reading (descriptive; the thresholds are in-sample):

- For T3, falling back to TR on high early error repairs most of the TT harm. No quantile beats TR alone, though.
- For T5, switching gains at most 1.7 points and stays at least 4 points below the T0 mean.
- So err_early is not a strong enough signal for a fall-back gate to reach T0 + 5.
- "Perfect" includes seed luck and is only a loose upper bound.
- B does not test `d1_gate`, which is a gate learned in training, not a post-hoc switch on err_early. It does lower the prior that a gate driven by imagination error alone reaches tier 1.
