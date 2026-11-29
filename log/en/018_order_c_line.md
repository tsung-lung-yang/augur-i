# LOG-018: C-line remedies interleaved earlier (operational order change)

> English version; the Chinese version is `log/018_order_c_line.md` (same commit). The English version governs.

- Date: 2026-11-29 (UTC+8). Previous: LOG-017 (`prereg-v12`).
- Status: no result of S1, O2, d1_gate, the candidate slots or any round-1 remedy exists. The conditional analysis is still running.
- Change (order only; no definition, prediction or rule changes):
  - After `o2_report`, the queue runs: the colour-invariance remedy, then `d1_gate` seed 0 and its S1, then `dslot2`.
  - Next come the texture-invariance remedy, the candidate slots, the drift penalty, detach and **slot 1**.
  - After them: T0-C, the in-distribution check, E1, the videos, then the weight-space candidates as before.
- Reason: the appearance-family (C-line) results come about 1–2 days earlier, so the C line's direction is known by about 2026-12-01 and slot 1 (seed-1 replications) ends about 2026-12-03 morning. T0-C, the in-distribution check and E1 move later but still end before the freeze. `d1_gate` seed 0 moves about 13 h later.
- Slot 1 still decides after all four round-1 training remedies, as in LOG-009.
