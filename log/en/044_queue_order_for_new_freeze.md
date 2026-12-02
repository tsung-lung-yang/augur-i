# LOG-044: queue order before the new freeze; `ttinv1slot` measured against the new freeze

> English version. The Chinese version is `log/044_queue_order_for_new_freeze.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-02 (UTC+8)
- Previous: LOG-043 (`prereg-v38`, commit 895cb79)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-043.
  - No result yet: `m_invarrc_t3tt_s0` (its training is running), S5-c, E1, E1-k, every job of LOG-043, `slot2` (no allocation has been decided).
  - The commit command refuses to run if `runs/eval/pilot2/m_invarrc_t3tt_s0/plus/results.csv`, `runs/pilot2/allocation.json` or `runs/pilot2/slots/slot2.done` exists.
- Not changed: every registered prediction, rule and condition except the deadline of `ttinv1slot` (Section 2).

## 1. Why

- LOG-043 estimated that `m_invar` seed 1 would end around 17:00 on 2026-12-04 and the lookahead follow-ups around 21:00. Both estimates were wrong: they left out the jobs that sit before `slot2` and `pathb_basis_t3tt_s0` in the queue:
  - `ttinv1slot` (about 17 h, if it runs);
  - `dslot1` (d1_gate seed 0, about 17–18 h) and its checks (about 5 h);
  - the in-distribution check of the invariance remedies (about 2 h).
- With the order before this log, the follow-ups would end around 05:00–07:30 on 2026-12-05, after the freeze. In case 甲 (`ttinv1slot` runs), `m_invar` seed 1 would end only on the afternoon of 2026-12-05.
- The GPU time from 2026-12-03 about 07:00 to the freeze (2026-12-05 03:00) is about 44 h. It cannot hold everything, so the order follows the priority for Stage-1:
  1. `m_invar` seed 1 (the C-line method's second seed);
  2. the lookahead follow-ups of LOG-043, with path B's S_k basis that they need;
  3. the D line: `ttinv1slot` in case 甲, or d1_gate and its closed-loop check in case 乙.

## 2. Changes

**Order.** `slot2`, `pathb_basis_t3tt_s0`, `la_sk4_t3tt_s0`, `la_in_n1`, `la_in_fs4` and `la2_report` move to right after `la_sk_smoke`. Everything else keeps its relative order:

| # | Jobs | About | Expected end (rough, ± several hours) |
|---|---|---|---|
| 1 | `e1_report`, `cand_div_*`, `la_in_smoke`, `la_sk_smoke` | | 2026-12-03 ~07:00 |
| 2 | `slot2` (`m_invar_t3tr_s1`) | 16 h | 2026-12-03 ~23:00 |
| 3 | `pathb_basis_t3tt_s0`, `la_sk4_t3tt_s0`, `la_in_n1`, `la_in_fs4`, `la2_report` | 4 h | 2026-12-04 ~03:00 |
| 4 | case 甲: `ttinv1slot` | 17 h | 2026-12-04 ~20:00 |
|   | case 乙: `dslot1` (d1_gate), its checks, `eval_ttoff_d1_gate_t3tt_s0` | 23 h | d1_gate ~21:00; closed-loop check 2026-12-05 ~02:00 |
| 5 | `dslot2`, the in-distribution check of the invariance remedies, and the rest | | after the freeze |

- **The allocation of `slot2` does not depend on the move.** The slot rule ranks only the round-1 candidates (`decide_round1.py`, `ROUND1`). Neither `m_invarrc_t3tt_s0` nor d1_gate is among them, and none of the round-1 candidates still unevaluated runs before `slot2` in either order. So `slot2` holds `m_invar_t3tr_s1` either way (LOG-041).
- In case 甲, d1_gate and its checks run after the freeze.

**Deadline of `ttinv1slot`.** Its start check now uses the new freeze, 2026-12-05 03:00, instead of 2026-12-04 18:00 (env `AUGUR_FREEZE` on that job).
- Otherwise the move above would skip it in case 甲. It would reach the check around 03:00 on 2026-12-04, with about 15 h left against the 17 h it needs.
- The rule keeps its purpose: start only if the job can end before the freeze.
- LOG-043 Section 0 said no start decision changes. That holds for every other job; this one is the exception, registered here before `m_invarrc_t3tt_s0`, on which its condition depends, has a result.
- `dslot1`, `dslot2` and the other conditional jobs keep their rules and deadlines.

## 3. Consequences for the time table

- `m_invar` seed 1: about 23:00 on 2026-12-03, a day earlier than stated before.
- The lookahead follow-ups: about 03:00 on 2026-12-04.
- 2026-12-04: case 甲, `ttinv1` about 20:00; case 乙, d1_gate about 21:00 and its closed-loop check about 02:00 on 2026-12-05. The last one is the result most at risk of ending after the freeze.
