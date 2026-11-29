# LOG-024: O2 on seed 1 in the time C4 leaves free

> English version. The Chinese version is `log/024_o2_seed1_conditional.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-023 (`prereg-v18`, commit 9f0c05f)
- Status statement. At the commit of this log:
  - O2 seed 0 is still training. O2, S2, S3, every remedy, T0-C and E1 have produced no result.
  - The commit command refuses to run if `runs/o2/report.txt` exists.
- Reason:
  - LOG-023 left O2 single-seed before the freeze, because a seed-1 O2 needs about 8.5 h of training.
  - C4 runs only if S2-a holds for T3 (LOG-019, LOG-021). If it does not, about 26 h of queue time is free.
  - A seed-1 O2 fits there without delaying any job that is already registered.

---

## 1. Jobs (after `c4slot2`)

### `o2s1slot` (`scripts/o2s1_slot.sh`)

The job does nothing, and writes a `not-run` marker, if any of these holds:
- the marker of `c4slot1` is missing;
- `c4slot1` ran C4;
- training plus the test could not end before the freeze (2026-12-04 18:00), counting 9.5 h for both.

Otherwise it runs, as a separate model:
- **Training**: O2 as registered in LOG-016 Section 3-1, seed 1. T5-TT, `AUGUR_MIX_TRUE=0.5`, S = 30,000, output `runs/train/pilot2/o2_t5mix_s1`. The initialisation is the same `runs/pretrain/t5_hr_s0` as seed 0. Pretraining exists for seed 0 only, and the registered seed-1 models (for example `t5_tt_s1`) also start from it.
- **Test**: `o1_test.py`, with the same rows, noise and four conditionings, output `runs/o2/t5mix_s1`.

### `o2_report_s1`

It runs `scripts/o2_report.py --seed 1` and writes `runs/o2/report_s1.txt` and `runs/o2/summary_s1.json`. The seed-0 report and its files are unchanged.

## 2. Amendment to LOG-022 and LOG-023

- If `runs/o2/report_s1.txt` contains a result at the freeze, **O2-ok** requires O2 (a) and (b) **in both seeds**.
- If O2 seed 1 did not run, O2-ok stays single-seed, and path A begins with O2 seed 1, as in LOG-023.

## 3. Checks before this commit

Checked on synthetic files with a stub interpreter:
- `o2s1_slot.sh` skips when the marker of `c4slot1` is missing, when C4 ran, and when the end time would pass the freeze;
- otherwise it calls the training with `--seed=1` and the test, then writes its marker;
- `o2_report.py` without `--seed` writes the same seed-0 files as before;
- `o2_report.py --seed 1` writes `summary_s1.json`.

## 4. Not changed

No other job, prediction or rule before the freeze changes. If C4 runs, the queue is exactly as before.
