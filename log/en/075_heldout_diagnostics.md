# LOG-075: four registered checks of why a dev gain does or does not appear on the held-out split; a held-out re-run of T0 seed 0

> English version. The Chinese version is `log/075_heldout_diagnostics.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-11 (UTC+8). Previous: LOG-074 (`prereg-v70`).
- Status statement: no held-out result of m_invar or d1_gate exists (the commit command refuses to run otherwise). The checks below are fixed before them. They explain; they do not change the verdicts (HO-m), (HO-d) of LOG-073.

## Checks (`scripts/ho_diag.py`; gain = success − the T0 mean of the same list, Plus mean of the 7 axes)

Run for T3-TR, T3-TT, m_invar and d1_gate (dev seeds as run; held-out: 3 seeds for T3-TR/TT, seeds 0 and 1 for the two methods).

| Check | Question | Rule |
|---|---|---|
| (DX-1) noise | Is the drop from the dev gain to the held-out gain within seed-to-seed variation? | SD of the drop from the T0 seed SDs of each list, σ²(1/k + 1/3) per list; \|z\| ≤ 1.645 → "noise explains it" |
| (DX-2) lists | Do the gains sit on the same axes in both lists? | Spearman of the 7 per-axis gains ≥ 0.5 → "same axes, smaller on held-out"; < 0 → "different axes"; else "weak relation". The T0 axis rates of both lists are printed (difficulty) |
| (DX-3) fitting the dev episodes | Is the dev gain consistent within the dev list? | Two fixed halves (task_ids_index parity): one half ≥ +3 and the other ≤ 0 → "concentrated" |
| (DX-4) evaluation code | Does the current code reproduce the November held-out T0? | T0 seed 0 re-run on held-out (`runs/eval/main_rerun/t0_s0`): \|difference\| ≤ 3 and the same outcome on ≥ 90% of episodes → "code stable"; otherwise the held-out baselines are re-run before any comparison is reported |

- How they are used: DX-4 first (a code effect invalidates the comparison); then DX-1 (noise or not); then DX-2 and DX-3 (where the dev gain came from). The paper reports all four.
- Order in the queue: after `ho_report`: `ho_t0rerun > ho_diag` (about 5 h more).

## Not changed

Every other prediction, criterion and rule.
