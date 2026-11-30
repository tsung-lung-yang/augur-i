# LOG-037: S4k and S5 results; path B is redefined on the Jacobian subspace S_k

> English version. The Chinese version is `log/037_s4k_s5_results.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-30 (UTC+8)
- Previous: LOG-036 (`prereg-v31`, commit 6188d9b)
- Status statement. At the commit of this log:
  - Seen: TT_OFF, S4k and S5 (six models).
  - No result yet: invarrc (training), T0-C, `m_invarrc_t3tt_s0`, slot 1, d1_gate.
  - The commit command refuses to run if the done file of `eval_m_invarrc_t3tr_s0` exists.

---

## 1. S4k (LOG-032 Section 3-2): S4 on the sensitive subspace S_k

| Model | Squared shift in S_k | Share of the z_only harm from S_k | From the rest | Per-unit ratio, S_k / rest | Overlap of S_k with the top-10 principal components |
|---|---|---|---|---|---|
| T2 s0 | 10.3% | 60.2% | −12.2% | ∞ (rest harm ≤ 0) | 0.10 |
| T2 s1 | 8.6% | 62.2% | 9.1% | 72.4 | 0.08 |
| T3 s0 | 9.1% | 61.6% | 11.0% | 56.2 | 0.11 |
| T3 s1 | 7.5% | 61.1% | 24.3% | 30.7 | 0.09 |

**S4k-a 4/4, holds. S4k-b 4/4, holds.**

Reading:
- About 8–10% of the appearance-induced imagination shift lies in a 10-dimensional subspace S_k, defined by the Jacobian of the actions with respect to the imagination. That part causes about 60% of the harm that reaches the actions through the imagination.
- S_k overlaps little with the high-variance components (0.08–0.11), so the expert's sensitive directions are nearly separate from where the imagination varies most.
- S4 failed (LOG-032) because principal components are not the sensitive directions. S_k was defined in LOG-029, before S4 had a result.
- Mechanism link 3 therefore holds in its direct form (offline, two seeds): the harm runs through a small, action-sensitive subspace.

## 2. S5 (LOG-032 Section 3-1)

**S5-a 4/4, holds.**
- The top-10 components of T2-TT and T3-TT, seeds 0 and 1, encode the task/scene: variance-weighted η²(task) is 0.86–0.88.
- They do not encode episode phase: R² is 0.03–0.04.
- Together with S4 and S4k: appearance changes move the imagination mostly along scene-coding directions, to which the expert hardly responds, and a small part along S_k.

**S5-b (m_invar), holds.**
- Normalised jitter-view shift: 0.0083 against 0.0140 for T3-TR s0, which is 41% lower.
- Not predicted: the RandConv shift is 49% lower (0.0447 against 0.0879), and the noise shift is 35% lower (0.0258 against 0.0394).
- `m_invar` is a TR model and does not use its imagination at test time. Its foresight head reads the prefix features, so the smaller shift indicates that the backbone features themselves became more appearance-invariant. That is a candidate explanation for its background, camera and noise gains, and remains to be tested in the mechanism study of LOG-032 Section 5.

S5-b for `m_invarrc` and S5-c for `m_invarrc_t3tt` have not run yet.

## 3. Consistency with TT_OFF (LOG-035)

- Masking the whole imagination costs 9 points, so the imagination is useful to the TT model as a whole.
- S4k locates the harmful part: errors in about 10 sensitive directions.
- The remedy target is therefore those directions, not the imagination as a whole.

## 4. Redefinition registered now, before any closed-loop data on it

- **Path B** (LOG-022, LOG-027 Section 5) uses **S_k**, the top-10 right singular vectors of ∂a/∂z as in LOG-029 and S4k, instead of the most sensitive principal components:
  - its closed-loop direction check (perturb along S_k vs a random direction of equal norm);
  - its training perturbations.
- The basis is recomputed per model as in `s4_projection.py --basis jac`. That basis is not stored by S4k.
- **W1 and W2** (LOG-029) use the same S_k definition, unchanged.

All other rules and predictions are unchanged. The results above are offline, on validation rows seen in fine-tuning, and on action MSE; closed-loop confirmation is path B's first step after 2026-12-05.
