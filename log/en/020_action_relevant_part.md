# LOG-020: S3, which part of the imagined future the action expert uses

> English version. The Chinese version is `log/020_action_relevant_part.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-019 (`prereg-v14`)
- Status statement. At the commit of this log:
  - O1, S1 and the conditional analysis have been seen.
  - O2, S2, S3, B and every remedy have produced no result.
- Reason. Two seen results point the same way:
  - In O1, replacing the imagination with the true future (cosine distance 0.012 for T3) raised the action error by 9%.
  - In S1, random noise of twice that size raised it by 0.4%.

  Together they suggest the action expert uses a specific, structured part of its conditioning. S3 tests this directly. It is exploratory, since it is motivated by seen results, but its predictions are fixed here.

---

## 1. Method (`scripts/s3_directions.py`)

S3 uses the same validation rows (512), fixed action noise and pipeline as O1. Let z be the model's own imagination, g the true future target (as in O1), and u = g − z.

### 1-1. Direction test

The perturbation norm is matched per row between the two kinds:
- **struct(t)**: z + t·u, with t ∈ {0.25, 0.5, 1}. t = 1 is O1's "true" condition.
- **random(t)**: z + t·‖u‖·r/‖r‖, with r ~ N(0, 1). This has the same L2 norm in a random direction.

### 1-2. Principal-component sweep

PCA is fitted to the flattened z over all rows. Each of the top-10 variance components, and components 101–105, is added at the same norm: the median ‖u‖.

### 1-3. Measures

- The action MSE (full chunk and first 5 steps) and its increase over own z.
- The share of ‖u‖² that lies in the top-10 variance components.

### 1-4. Models

T2-TT, T3-TT and T5-TT seed 0.

## 2. Predictions (exploratory, one seed)

- **(S3-a)** For T2-TT and T3-TT, the increase of struct(1) is ≥ 3 × that of random(1).
- **(S3-b)** For T2-TT and T3-TT, the mean increase over the top-10 components is ≥ 3 × the mean over components 101–105.

## 3. Use

- **If S3-a holds:** the expert is sensitive to a structured direction, namely the one separating its own imagination from the truth, and not to arbitrary change.
- **If S3-b also holds:** that sensitivity sits in the main components of the imagination. A follow-up would read what those components encode (planned motion vs appearance), and could protect or isolate them.
- **Together with S2:** S2 tells whether appearance changes reach the actions through the imagination at all; S3 tells which part carries it.

Neither enters any selection rule.

## 4. Place in the queue

`s3_{t2,t3,t5}_tt_s0` and `s3_report` run right after `s2_report`. They are offline and take about 1 h in total.
