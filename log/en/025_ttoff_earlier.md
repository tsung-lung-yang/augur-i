# LOG-025: Masked-imagination evaluation (TT_OFF) moved earlier (order only)

> English version. The Chinese version is `log/025_ttoff_earlier.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-024 (`prereg-v19`)
- Status statement: at the commit of this log, O2, S2, S3, every remedy, T0-C, E1 and TT_OFF have produced no result.
- Change: `eval_ttoff_t3_tt_s0` (LOG-010 Section 5) moves from near the end of the queue (after `slot2`) to right after `eval_m_invar_t3tr_s0`. Nothing else changes: definition, prediction and use are as registered.
- Reason:
  - O2, S2 and S3 are offline, on validation rows seen in fine-tuning. TT_OFF is the only registered closed-loop intervention on the imagination.
  - In its old place it could end after the freeze. In the new place it ends on about 2026-11-30 23:00.
- Cost:
  - Every job after it shifts by about 4 h. With LOG-023 that is about 6.5 h in all.
  - Slot 1 still ends before the freeze if C4 does not run, or runs seed 0 only. If both C4 seeds run, it ends after the freeze, as before (LOG-019 Section 5).
