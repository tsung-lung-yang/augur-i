# LOG-072: held-out results of the LOG-007 main matrix, first seen on 2026-12-11; how v1 reports them

> English version. The Chinese version is `log/072_heldout_disclosure.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-11 (UTC+8)
- Previous: LOG-071 (`prereg-v67`)
- Records only. No rule, prediction or job changes.

## 1. What was seen, and when

- The main matrix registered in LOG-007 (LIBERO-Plus held-out split, 588 episodes, 7 axes × 84; `env/eval_plan_plus.csv` phase main) was evaluated for some checkpoints before the plan moved to the development list (LOG-005 Section 5 noted that it could not be finished). Those results sit in `runs/eval/main/`.
- They were **first read by the author on 2026-12-11 at about 15:18 (UTC+8)**, while collecting per-axis numbers for the arXiv v1 figures. They were not read before the Stage-1 submission and have not entered any rule, gate or method choice.

| Model | dev (420) | held-out (588) |
|---|---|---|
| T0 s0 / s1 / s2 | 31.4 / 28.1 / 29.8 (mean 29.8) | 29.9 / 31.8 / 28.7 (mean 30.1) |
| T3-TT s0 | 26.4 | 30.1 |
| T3-TR s0 | 33.3 | 32.1 |

- Reading: training-only foresight is above T0 on both lists (+3.5 dev, +2.0 held-out). Feeding the imagination at test time is below T0 on the dev list (−3.4) and equal to T0 on the held-out list (±0.0). The claim that test-time imagination *lowers* success therefore holds on the dev list only; the claim that it does *not help* holds on both.

## 2. How v1 and the rebuttal report it

- v1 states both lists for T0, TT and TR, and phrases the first finding as: test-time imagination does not help generalization (−3.4 on dev, ±0.0 on held-out), while training-only use helps (+3.5, +2.0). The mechanism results (dependency on the imagination, S4k, O1-k) are unchanged and stated as measured on the dev list or offline.
- The rebuttal says that the Stage-1 paper reported the dev list only and that these held-out results were first read on 2026-12-11.
- Held-out evaluation of any new method (m_invar, d1_gate and later) still waits for the Charter, as registered.

## 3. Directories present in `runs/eval/main/` at the commit of this log

(appended by the commit command)

- `t0_s0`
- `t0_s1`
- `t0_s2`
- `t2_tr_s0`
- `t2_tr_s1`
- `t2_tr_s2`
- `t2_tt_s0`
- `t2_tt_s1`
- `t2_tt_s2`
- `t3_r_s0`
- `t3_r_s1`
- `t3_r_s2`
- `t3_tr_s0`
- `t3_tr_s1`
- `t3_tr_s2`
- `t3_tt_s0`
- `t3_tt_s1`
- `t3_tt_s2`
- `t5_tr_s0`
- `t5_tr_s1`
- `t5_tr_s2`
- `t5_tt_s0`
- `t5_tt_s1`
- `t5_tt_s2`
