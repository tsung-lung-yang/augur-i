# LOG-028: Queue priorities before the freeze; S4, the projection of the appearance shift onto the sensitive directions

> English version. The Chinese version is `log/028_freeze_priorities_s4.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-30 (UTC+8)
- Previous: LOG-027 (`prereg-v22`, commit 8c50415)
- Status statement. At the commit of this log:
  - Seen: O1, S1, the conditional analysis, B, O2 seed 0, and S2 and S3 on seeds 0 and 1.
  - No remedy, T0-C, E1, TT_OFF or in-distribution result exists. `train_m_invar_t3tr_s0` is training.
  - The commit command refuses to run if the done file of `eval_m_invar_t3tr_s0` exists.

---

## 1. Why the order changes

My estimate of the remaining durations (one GPU; train plus dev evaluation):
- TT: about 13 h;
- two-view invariance: about 15.5 h, at about 1.35 s per step;
- T0-C: about 14.5 h.

With the order before this log, T0-C would end at about 2026-12-04 21:00, after the freeze. So would the in-distribution check and E1. The causes are my own additions and their knock-on effects:
- C4 runs (LOG-027);
- the seed-1 diagnoses (LOG-023);
- TT_OFF moved earlier (LOG-025);
- the slower invariance training.

T0-C is required to judge C-ok (LOG-022 Section 2-1) and the tier-2 criterion. The order is therefore set by value for the freeze:
1. the C-line remedies;
2. the T0-C control;
3. the cheap diagnoses;
4. the seed-1 confirmation (slot 1);
5. the D-line remedies, whose chances are lowest and which at best repair the TT harm (LOG-021 Section 4, LOG-022 Section 1).

## 2. New order after `eval_m_invar_t3tr_s0`

1. S4 (new, Section 4): `s4_t2_tt_s0`, `s4_t3_tt_s0`, `s4_t5_tt_s0`, `s4_t2_tt_s1`, `s4_t3_tt_s1`, `s4_t5_tt_s1`, `s4_report`
2. `eval_ttoff_t3_tt_s0`
3. `train_m_invarrc_t3tr_s0`, `eval_m_invarrc_t3tr_s0`
4. `train_t0c_s0`, `eval_t0c_s0`
5. `train_m_drift_t3tr_s0`, `eval_m_drift_t3tr_s0`
6. `indist_t2_tt_s0`, `indist_t3_tt_s0`, `indist_t5_tt_s0`, `indist_report`
7. `e1_run`, `e1_report`
8. `slot1`
9. `dslot1`, `s1_d1_gate_t3tt_s0`, `s1_report_gate`, `dslot2`
10. `cslot1`, `cslot2`, `c4slot1`, `c4slot2`, `o2s1slot`, `o2_report_s1`
11. `train_m_detach_t3tt_s0`, `eval_m_detach_t3tt_s0`
12. The rest, unchanged in order: videos, `t5slot`, weight space, `slot2`, `slot3`.

Estimated ends (rough, ±several hours):

| Job | Estimated end |
|---|---|
| S4 | 2026-11-30 about 17:45 |
| TT_OFF | about 21:45 |
| invarrc | 12-01 about 13:00 |
| T0-C | 12-02 about 03:30 |
| drift | 12-02 about 17:30 |
| in-distribution check and E1 | 12-02 about 22:30 |
| slot 1 (one item) | 12-03 about 13:30 |
| `d1_gate` seed 0 | 12-04 about 02:30 |
| C4 seed 0 | 12-04 about 15:30 |
| detach, and any C4 seed 1 | after the freeze |

## 3. Rule changes, made before any remedy has a result

- **Slot 1 decides after `m_invar`, `m_invarrc` and `m_drift`.** LOG-009 had it decide after all four round-1 training remedies.
  - `m_detach` and the weight-space results still reach a seed-1 replication through the existing check at slots 2 and 3 (LOG-013).
  - LOG-011 rule 3 (C1 if detach or drift is ≥ +2 over its start) reads drift only at slot 1, because detach has no result then.
- **The D-line remedies move after slot 1.** This reverses the early placement of `d1_gate` in LOG-017.
- Anything that ends after the freeze is reported as a post-freeze result, outside the freeze record. This applies to detach and to any C4 seed 1.

## 4. S4 (`scripts/s4_projection.py`)

Question: does the imagination shift caused by an appearance change hurt the actions mainly through the directions the expert is sensitive to (S3)?

Method:
- The rows, fixed noise, views and view seeds are those of S2 (1,024 rows).
- dz = z(view) − z(clean). dz is split into its projection on the top-10 principal components of the clean z ("top") and the remainder ("rest").
- With the clean images, the imagination is replaced by z(clean) + dz, z(clean) + top and z(clean) + rest.
- Harms are action-MSE increases over clean. Harms and squared norms are pooled over the three views (LOG-027 Section 2-2).

Registered predictions, for T2-TT and T3-TT, seeds 0 and 1. Each holds if it holds in at least 3 of these 4 models.
- (S4-a) H_top ≥ H_rest: the 10-dimensional top part hurts at least as much as everything else.
- (S4-b) H_top / E_top ≥ 3 × H_rest / E_rest: harm per unit squared shift is at least three times larger in the top part.

T5-TT (seeds 0 and 1) is reported descriptively.

Cost: about 45 min offline.

Checks before this commit: on a stub model with known sensitive coordinates, the script and its report give S4-a and S4-b "holds" when the sensitive coordinates are among the top components, and "not shown" when they are not.

## 5. Not changed

- Every prediction and every other rule.
- No job is removed.
