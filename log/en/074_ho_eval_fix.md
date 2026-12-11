# LOG-074: fix in `scripts/ho_eval.py` before any held-out run (LOG-073)

> English version. The Chinese version is `log/074_ho_eval_fix.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-11 (UTC+8). Previous: LOG-073 (`prereg-v69`).
- `ho_eval.py` sorted checkpoint folders by their step number, and the training folders also hold `checkpoints/last`, which would have stopped the script with an error. It now uses the highest numbered step (`last` only if there is none). No held-out job had started; nothing else changes.
