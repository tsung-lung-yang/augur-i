# LOG-060: direction 3 held on the check-up episodes; a confirmation on fresh episodes before the T2 gate

> English version. The Chinese version is `log/060_dir3_confirmation.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-05 (UTC+8)
- Previous: LOG-059 (`prereg-v54`)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-059, and the direction-3 report that the p095 commit command printed after the commit (`runs/eval/rlog/dir3_report.txt`).
  - Not seen, because none exists: any result of the T2 gate, of `b3_smoke` or of any batch-3 item; any run on the confirmation rows below.
  - The commit command refuses to run if `runs/eval/rlog/t3_tt_s0_c7` or `runs/eval/rlog/dir3_confirm.txt` exists.

---

## 1. Direction-3 result (LOG-059 Section 2-6), as registered

| T3-TT s0, 44 check-up episodes | AUC for failure [90% bootstrap] |
|---|---|
| fs (disagreement between the imagination and the real 1 s outcomes) | **0.630** [0.490, 0.766] |
| sk | 0.613 [0.481, 0.753] |
| rk (random 10-dimensional subspace, the control) | 0.563 [0.418, 0.699] |
| pg | 0.556 [0.409, 0.705] |

- **(D3-a) holds** (0.630 ≥ 0.60). **(D3-b) holds** (+0.067 ≥ +0.05). Reading: promising.
- Descriptive, T2-TT s0: fs 0.566, rk 0.593 — the T3 pattern is not seen on T2.
- Limits, stated now: 44 episodes; the interval of fs includes 0.5; the control itself is above 0.5; the episodes are those of the ruler check-up, whose rank readout (LOG-054) had been seen, though this level signal had not.

## 2. Confirmation (registered now)

- **Run.** T3-TT s0, `AUGUR_LOOKAHEAD=rlog:4`, the same S_k and progress bases as LOG-054, on every 10th dev row with **offset 7**. These rows were used by no ruler or lookahead readout so far (pilot offset 0, check-up offset 2, confirmation offset 5). About 1.2 h.
- **Bars (unchanged from LOG-059).** (D3-c) AUC(fs) ≥ 0.60. (D3-d) AUC(fs) ≥ AUC(rk) + 0.05.
- **Reading.** Both hold → "reproduced on fresh episodes" (still one model, one seed; reported as preliminary). Otherwise → "not reproduced", and both readings are reported. The pooled 88 episodes are descriptive only.
- **Use.** A separate claim about detecting trouble (when the world departs from what the policy imagines). It changes no gate. If reproduced, the first search round (2026-12-15) may register a method that uses it (criteria (a)–(e) of LOG-059 Section 3-2), for example re-planning or asking for help when the signal is high.
- **Order.** `dir3_confirm` and `dir3_confirm_report` run right after `b3_smoke`, before the T2 gate, which therefore starts about 1.2 h later (order only). The job never blocks the queue (`la_guard.py`, guard 2026-12-06 12:00).

## 3. Not changed

- Every earlier prediction, criterion and rule, including the T2 gate and every LOG-059 item.
