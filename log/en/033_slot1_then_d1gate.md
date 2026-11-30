# LOG-033: Before the freeze, slot 1 then d1_gate; the conditional C-line jobs move after the freeze (order only)

> English version. The Chinese version is `log/033_slot1_then_d1gate.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-30 (UTC+8)
- Previous: LOG-032 (`prereg-v27`, commit 93fe280)
- Status statement. At the commit of this log:
  - Seen: `m_invar_t3tr_s0` and S4.
  - No result yet: TT_OFF, S5, S4k, invarrc, T0-C, `m_invarrc_t3tt_s0`, E1, in-distribution, slot 1, d1_gate and drift.
  - The commit command refuses to run if the done file of `eval_ttoff_t3_tt_s0` exists.

---

## 1. Change

New order after `slot1`:
1. `dslot1` (d1_gate seed 0), `s1_d1_gate_t3tt_s0`, `s1_report_gate`, `dslot2`;
2. `train_m_drift_t3tr_s0`, `eval_m_drift_t3tr_s0`;
3. `slot2early`, `t0c1slot` (LOG-030);
4. the rest unchanged: candidate slots, C4, O2 seed 1, detach and later jobs.

No job is removed. `slot2early` and `t0c1slot` keep their conditions and their freeze checks. Reached after the freeze, they record `not-run`, and can be run after 2026-12-05 if needed.

## 2. Reason

- Stage-1 needs at most one replication of its headline result. Slot 1 gives it: the seed 1 of the best seed-0 C-line remedy, currently `m_invar`, whose seed-0 gain over T3-TR s0 (+2.4) is within the seed SD of about 2.6.
- The second-method replication and T0-C seed 1 (LOG-030) are not needed for Stage-1.
- `d1_gate` seed 0 then ends before the freeze, at about 2026-12-04 12:00. That gives one closed-loop D-line method result before the freeze, beside `m_invarrc_t3tt_s0`.
- `m_drift` probably ends after the freeze. If so, it is reported as a post-freeze result.

## 3. Consequence for the LOG-022 inputs

- C-ok can still become true at the freeze, through slot 1.
- If T0-C seed 1 does not exist at the freeze, C-ok uses T0-C seed 0, as LOG-030 allows.

## 4. Not changed

- Every prediction and rule.
