# LOG-026: Path A added as an exploratory track after O2 seed 0

> English version. The Chinese version is `log/026_path_a_exploratory.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-025 (`prereg-v20`)
- Status statement. At the commit of this log:
  - O2 seed 0 has been seen.
  - S2 and S3 may already have results on disk, but no S2 or S3 report has been read.
  - The commit command refuses to run if `runs/s3/report.txt` exists.
  - O2 seed 1, every remedy, T0-C, E1 and TT_OFF have produced no result.

---

## 1. O2 seed 0 result (LOG-016 Section 3-3)

| | Full-chunk action MSE | Ratio | Prediction |
|---|---|---|---|
| (a) true vs own | 0.3644 vs 0.4012 | 0.908 (threshold 0.900) | **not shown** |
| (b) true vs off | 0.3644 vs 0.5557 | 0.656 | holds |
| (c) own vs off | 0.4012 vs 0.5557 | — | holds |

Context:
- The model's own imagination after mixed training: 0.4012, against 0.4053 in O1. Mixed training did not cost the model's own imagination.
- Secondary measure, the first 5 steps: true/own is 0.755 overall and 0.689 on LIBERO-goal.
- In O1, the registered T5-TT had true/own 1.070. Training with the true future reversed the sign.

Under LOG-022, LOG-023 and LOG-024, **O2-ok is false**. That stays the case, and O2 seed 1 cannot change it, because the rule needs both seeds.

## 2. Path A as an exploratory track

- Path A (LOG-022 Section 2-2) is added after 2026-12-05 as an **exploratory** track, beside the paths the rule selects.
- It is a deviation from LOG-022 and is reported as one. No result from path A is presented as a confirmed prediction.
- **Gate for investing beyond its first step.** Path A's first step is O2 seed 1: before the freeze if C4 leaves the time free (LOG-024), otherwise first after 2026-12-05. Path A continues past this step only if O2 seed 1 on its own shows (a) true ≤ 0.9 × own **and** (b) true ≤ 0.9 × off. Seed 1 has no result at this commit.
- **Budget.** Path A has the same stop-loss as the other paths: at most two methods and 14 days of GPU. It runs after the first method of the rule-selected path (B or C) and after path C's oracle test, so it does not delay them.
- **First candidate method.** Mixed true/own conditioning, evaluated in closed loop, as it did not cost the model's own imagination.

## 3. Not changed

- The LOG-022 rule and its inputs.
- The queue, every prediction and every rule before the freeze.
