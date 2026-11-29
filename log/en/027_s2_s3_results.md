# LOG-027: S2 and S3 results (two seeds); a flaw in the S2 summary statistic; consequences for the queue

> English version. The Chinese version is `log/027_s2_s3_results.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-30 (UTC+8)
- Previous: LOG-026 (`prereg-v21`, commit fecd160)
- Status statement. At the commit of this log:
  - Seen: O1, S1, the conditional analysis, B, O2 seed 0, and S2 and S3 on seeds 0 and 1.
  - No remedy has a result. `train_m_invar_t3tr_s0` is training.
  - The commit command refuses to run if the done file of `eval_m_invar_t3tr_s0` exists.

---

## 1. S3 (LOG-020), seeds 0 and 1

| Model | S3-a: structured vs random (t = 1) | S3-b: top-10 PCs vs PCs 101–105 | Share of the imagination error in the top-10 PCs |
|---|---|---|---|
| T2-TT s0 | +7.4% vs +0.0%, holds | +3.7% vs +1.0%, holds | 6.9% |
| T2-TT s1 | +9.9% vs +0.4%, holds | +4.5% vs +0.5%, holds | 7.1% |
| T3-TT s0 | +9.2% vs +0.2%, holds | +4.3% vs +0.3%, holds | 8.5% |
| T3-TT s1 | +12.6% vs +0.1%, holds | +6.2% vs +0.2%, holds | 8.7% |

- **S3-ok (LOG-022 as amended by LOG-023) is true.** Path B is eligible.
- Descriptive observations:
  - Within the top 10, sensitivity sits on a few components. For T3, the 4th, 5th, 7th and 8th are largest in both seeds; the 8th is +18.2% in seed 0 and +21.8% in seed 1. The components are computed per model, so matching indices across seeds is suggestive only.
  - For T2 and T3, only about 7–9% of the squared imagination error lies in the top-10 components. Most of the error is in directions the expert hardly responds to.
  - T5 is outside the S3 predictions. Structured and random directions are about equal for it (ratio about 0.8), and 43–45% of its error lies in the top 10.

## 2. S2 (LOG-019 Section 3), seeds 0 and 1

### 2-1. Registered reading

| | Mean of per-view shares | S2-a |
|---|---|---|
| T3-TT s0 | 63.8% | holds |
| T5-TT s0 | −8.6% | not shown |
| T3-TT s1 | −33.2% | not shown |
| T5-TT s1 | 1230.1% | holds |

- S2-b holds for all six models.
- The C4 condition reads `t3_tt_s0` only (LOG-019 Section 2-2, LOG-021), and it holds. **C4 runs.**

### 2-2. Flaw in the statistic

The registered statistic is the mean, over the three views, of (z_only − clean) / (full − clean). One view, colour jitter, causes almost no harm: full − clean is between −0.0006 and +0.0024. Its ratio is then dominated by noise (−184.9%, 87.7%, 3571.4%), and so is the mean. The registered statistic is reported as registered, but it should not be read as a measure of the imagination's share. I should have used a pooled ratio when registering S2.

### 2-3. Post-hoc pooled reading (descriptive; enters no rule)

The pooled share is Σ(path − clean) / Σ(full − clean) over the three views.

| | T2 s0 | T2 s1 | T3 s0 | T3 s1 | T5 s0 | T5 s1 |
|---|---|---|---|---|---|---|
| through the imagination (z_only) | 30% | 39% | 39% | 37% | 33% | 62% |
| through the image features (img_only) | 53% | 52% | 45% | 50% | 41% | 17% |

- Read this way, the imagination carries about 30–40% of the offline appearance harm for T2 and T3 in both seeds, and the image features about half. The two paths do not add to 100%, because they interact.
- Almost all of the harm comes from the random-convolution (texture) view and the noise view, not from colour jitter.
- The paper reports the registered statistic first and labels the pooled one post hoc.

## 3. Consequences for the queue (no job changes)

- `c4slot1` will run C4 seed 0.
- `o2s1slot` (LOG-024) will therefore skip. O2 seed 1 becomes path A's first step after 2026-12-05 (LOG-026).
- If C4 seed 0 reaches +3, its seed 1 runs, and slot 1 then ends after the freeze (LOG-019 Section 5).
- `train_m_invar_t3tr_s0` runs at about 1.35 s per step, because each step processes two views. Its dev result is expected at about 17:00 today.

## 4. State of the LOG-022 inputs

| Input | Value |
|---|---|
| O2-ok | false (LOG-026) |
| S3-ok | true |
| C-ok | open (read at the freeze) |

## 5. Path B: first step after 2026-12-05 (registered now)

Closed-loop check of the S3 directions, before any path-B training:
- T3-TT s0 on the dev list, with the imagination shifted at every call along each model's most sensitive top-10 components;
- compared with a random direction of equal norm;
- one fixed size, chosen so that the offline action-MSE increase is about 5%.

Path B's training methods go ahead only if the structured shift lowers the closed-loop success by at least 3 points more than the random shift.

## 6. Not changed

- Every rule, prediction and job before the freeze.
