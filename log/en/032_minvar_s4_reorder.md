# LOG-032: m_invar seed 0 and S4 results; S5, S4k and an exploratory TT invariance run before the freeze; queue reorder

> English version. The Chinese version is `log/032_minvar_s4_reorder.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-30 (UTC+8)
- Previous: LOG-031 (`prereg-v26`, commit ad7fb99)
- Status statement. At the commit of this log:
  - Seen: `m_invar_t3tr_s0` (dev) and S4.
  - No result yet: TT_OFF, invarrc, T0-C, drift, E1, in-distribution, d1_gate, O2 seed 1, C4, S5, S4k and `m_invarrc_t3tt_s0`.
  - The commit command refuses to run if the done file of `eval_ttoff_t3_tt_s0` exists.

---

## 1. m_invar seed 0 (dev, 420 episodes; LOG-008 Section 6-2)

- Plus 35.7: +6.0 over the T0 dev mean, +2.4 over T3-TR s0. Screening: seed 1 is allocated.
- Per axis over T3-TR s0, same episodes: background +3.3, camera +6.7, language +8.3, lighting −1.7, layout −3.3, initial state −1.7, noise +5.0.
- Families (LOG-001): appearance = camera, lighting, background, noise; geometric = initial state, layout.

| Registered prediction | Result | Verdict |
|---|---|---|
| Appearance ≥ +3 over T3-TR s0, mainly background and lighting | +3.3; background +3.3, lighting −1.7 | family threshold met; "mainly background and lighting" not shown |
| Geometric within ±2 of T3-TR s0 | −2.5 | not shown |
| Overall ≥ +2 over T0 | +6.0 | holds |

- Against T0: appearance +7.4, geometric +2.8. That is the tier-2 pattern at one seed, still to be compared with T0-C.
- With 60 episodes per axis, single-axis differences of about ±8 points are within noise.

## 2. S4 (LOG-028 Section 4)

| | Squared shift in the top 10 | Harm from the top 10 | Harm from the rest | Per-unit ratio, top / rest |
|---|---|---|---|---|
| T2 s0 | 38% | 20% | 41% | 0.8 |
| T2 s1 | 39% | 28% | 43% | 1.0 |
| T3 s0 | 31% | 33% | 35% | 2.1 |
| T3 s1 | 33% | 51% | 16% | 6.8 |

- **S4-a 1/4, not shown. S4-b 1/4, not shown.**
- Reading:
  - The appearance-induced shift is concentrated in the top-10 principal components: 31–39% of its squared norm, against 7–9% for the model's ordinary imagination error (LOG-027).
  - The harm is not concentrated there. For T2, harm per unit shift is about the same in both parts; for T3 it is higher in the top part, but inconsistent across seeds.
  - The top and rest harms do not add up to the z_only harm, because the parts interact.
- Consequence:
  - The form "the harm runs through a few principal components" of mechanism link 3 is not supported.
  - Principal components are a proxy for the expert's sensitive directions. S3 compared only components 1–10 with 101–105.
  - The Jacobian-based subspace S_k, registered in LOG-029 before S4 existed, is the planned test of the direct form. It is brought forward as S4k (Section 3-2).

## 3. Added before the freeze (registered now)

### 3-1. S5 (`scripts/s5_shift.py`): what the top components encode, and how far views move the imagination

- Rows, views and view seeds as in S2. Clean z gives the top-10 components. Per component:
  - variance share;
  - η² of its score on task identity and on suite;
  - R² on episode phase (frame / episode length, linear plus quadratic).
- Per view: normalised shift E‖z(view) − z(clean)‖² / trace Cov(z clean), and its share in each component.
- Models:
  - T2-TT and T3-TT, seeds 0 and 1;
  - T3-TR s0 and `m_invar_t3tr_s0`, right after TT_OFF;
  - `m_invarrc_t3tr_s0` right after its evaluation.
- Predictions:
  - **(S5-a)** For T2-TT and T3-TT, seeds 0 and 1, holding if in ≥ 3 of 4: the variance-weighted mean η²(task) of the top 10 is ≥ 0.5 and larger than the weighted R²(phase). That is, the top components mainly encode the scene.
  - **(S5-b)** Against T3-TR s0: `m_invar` lowers the normalised jitter-view shift by ≥ 30%, and `m_invarrc` lowers the normalised RandConv-view shift by ≥ 30%.

### 3-2. S4k (`scripts/s4_projection.py --basis jac`): S4 with the sensitive subspace S_k

- S_k is the top-10 right singular vectors of J = ∂a/∂z, as defined in LOG-029. It is estimated from random-probe gradients g = Jᵀr on the first 256 S2 rows, 4 probes each.
- Everything else is as in S4. The report adds S_k's overlap with the top-10 principal components.
- Predictions, the same thresholds as S4 on the same four models:
  - **(S4k-a)** H_top ≥ H_rest;
  - **(S4k-b)** per-unit ratio ≥ 3;
  - each holds if in ≥ 3 of 4.
- If no usable gradient reaches z_hat (no graph, zero, non-finite, or out of memory), the job records `jac-unavailable` and is skipped. S4k then moves to after 2026-12-05.

### 3-3. `m_invarrc_t3tt_s0`: an exploratory run of TT-mode invariance

- T3-TT with `AUGUR_INVAR=1.0` and `AUGUR_INVAR_VIEW=randconv`. Initialisation t3_hr_s0, S = 30,000, seed 0, dev evaluation as for every candidate.
- It acts on the imagination path that S2 and S4 describe. The TR invariance remedies act on the image-feature path.
- It is **exploratory, single seed, and outside the slot allocation**. It is not a round-1 item and not a tier-2 claim before the freeze.
- Predictions against T3-TT s0, same episodes: appearance family ≥ +3; geometric family ≥ −2.

### 3-4. Checks before this commit

Run on stub models:
- `s5_shift.py`: the score–task η² and the shift shares, and the S5-b reduction rule.
- `s4_projection.py`:
  - with `--basis pca`, its output is byte-identical to the S4 version;
  - with `--basis jac`, it finds sensitive coordinates that lie outside the top principal components, where the PCA basis does not;
  - it records `jac-unavailable` when no gradient reaches z_hat.

## 4. Order changes (deviations)

New order after `eval_ttoff_t3_tt_s0`:
1. S5 on six models, S4k on four, and their reports (about 1.5 h);
2. invarrc (TR), then S5 on it;
3. T0-C;
4. `m_invarrc_t3tt_s0`;
5. the in-distribution check and E1;
6. slot 1, `slot2early` and `t0c1slot` (conditional);
7. **m_drift**;
8. **d1_gate**, the candidate slots, C4;
9. **O2 seed 1**;
10. detach and the rest.

Deviations:
- **O2 seed 1 returns after the freeze.** This reverses LOG-031. Stage-1 needs preliminary evidence only, and O2 seed 0 with the O1-to-O2 reversal serves. Its job stays in the queue. When reached after the freeze, its freeze check makes it skip. It becomes path A's first step after 2026-12-05, as in LOG-026.
- **m_drift** moves after the conditional C-line jobs. It still ends before the freeze if they do not trigger.
- **d1_gate** probably ends after the freeze and is then reported as a post-freeze result.

## 5. Registered for after 2026-12-05

- **Texture-view T0-C** (RandConv consistency, no foresight). It is the matched control for invarrc. It runs if `m_invarrc_t3tr_s0` seed 0 is ≥ +3 over the T0 dev mean and ≥ +1.5 over T3-TR s0.
- **m_invar mechanism**, if its seed 1 replicates and it beats T0-C:
  - S5 on seed 1;
  - per-axis consistency across the two seeds;
  - an ablation with invariance on the prefix features instead of on z_hat.
- **`m_invarrc_t3tt` seed 1**, if seed 0 meets its prediction.

## 6. Estimated times (rough)

| Result | Estimated time |
|---|---|
| TT_OFF | 11-30 about 22:15 |
| S5 and S4k | 12-01 about 00:00 |
| invarrc | 12-01 about 17:00 |
| T0-C | 12-02 about 08:00 |
| `m_invarrc_t3tt_s0` | 12-03 about 01:00 |
| in-distribution check, E1 | 12-03 about 06:00 |
| slot 1 | 12-03 about 23:00 |
| m_drift, if no conditional job triggers | 12-04 about 13:00 |
| d1_gate | probably after the freeze |
