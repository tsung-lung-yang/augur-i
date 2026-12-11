# LOG-077: held-out order (seed 0 of both methods first, with an early look); the DX-4 re-run uses T0 seed 2

> English version. The Chinese version is `log/077_heldout_order_t0_seed2.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-11 (UTC+8). Previous: LOG-076 (`prereg-v72`). No held-out job has started.
- **Order (order only):** `ho_m_invar_t3tr_s0 > ho_d1_gate_t3tt_s0 > ho_peek > ho_m_invar_t3tr_s1 > ho_d1_gate_t3tt_s1 > ho_report > ho_t0rerun > ho_diag`. `ho_peek` prints `ho_report.py` after the two seed-0 runs (`runs/eval/main/ho_peek.txt`), so that diagnosis can start about half a day earlier. It decides nothing: (HO-m) and (HO-d) are judged only on both seeds (LOG-073).
- **DX-4 (LOG-075) uses T0 seed 2.** Only seed 2's training checkpoint is kept (`runs/train/stage1/t0_s2`); seeds 0 and 1 are not on disk. The re-run is T0 seed 2 on held-out (`runs/eval/main_rerun/t0_s2`), compared with its November result (28.7), with the same rule.
- Not changed: everything else.
