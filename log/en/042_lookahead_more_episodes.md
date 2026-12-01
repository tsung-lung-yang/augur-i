# LOG-042: lookahead pilot, a descriptive breakdown by perturbation family

> English version. The Chinese version is `log/042_lookahead_more_episodes.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-02 (UTC+8)
- Previous: LOG-041 (`prereg-v36`, commit bc480b0)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-041.
  - No result yet: T0-C and every lookahead job (none has started).
  - The commit command refuses to run if `runs/eval/pilot2/t0c_s0/plus/results.csv` or `runs/eval/la` exists.
- Not changed:
  - the design, the episodes (every 10th row, about 44), the readouts and their use (LOG-041 Sections 2 and 3);
  - the queue.
- A plan to double the episodes was drafted and withdrawn before it was committed.

## Addition (`scripts/la_report.py`)

The report also prints, descriptively, `fs4 − n1` and `med4 − n1` by perturbation family:
- appearance: camera, light, background, noise;
- geometric: layout, initial state;
- language.

## Purpose

- The pilot is a diagnostic of whether the policy's own imagination carries a selection signal under shift. It is not a method, so no selection recipe from the diagnosis is added to it; those belong to path C in Stage 2.
- The diagnosis (LOG-037) says the imagined future is corrupted most under appearance shifts. So selection by imagination should help least on the appearance family.
- No prediction is registered: with about 44 episodes split three ways (about 6–25 each), the breakdown is descriptive only.
