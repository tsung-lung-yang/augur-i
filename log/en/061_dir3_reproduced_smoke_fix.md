# LOG-061: direction 3 reproduced on fresh episodes; the batch-3 smoke test, and a loading fix for the progress model

> English version. The Chinese version is `log/061_dir3_reproduced_smoke_fix.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-05 (UTC+8)
- Previous: LOG-060 (`prereg-v55`)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-060; `runs/eval/rlog/dir3_confirm.txt`; `runs/b3/smoke/report.txt` and the smoke logs.
  - Not seen, because none exists: any result of the T2 gate (`gate_n1` running since 12:00) or of any batch-3 item.
  - The commit command refuses to run if `runs/eval/gate/report.txt` or `runs/b3/smoke/prog_report.txt` exists.

---

## 1. Direction 3: reproduced (LOG-060, as registered)

| T3-TT s0, fresh episodes (offset 7) | AUC for failure [90% bootstrap] |
|---|---|
| fs | **0.647** [0.491, 0.787] |
| sk | 0.613 [0.461, 0.756] |
| rk (control) | 0.587 [0.409, 0.766] |
| pg | 0.597 [0.438, 0.749] |

- 40 episodes counted, not about 44 as LOG-060 said (deviation, reported as is).
- **(D3-c) holds** (0.647 ≥ 0.60). **(D3-d) holds** (+0.060 ≥ +0.05). Reading: **reproduced on fresh episodes**.
- Descriptive, pooled 84 episodes: fs 0.634, rk 0.568.
- What it means and what it does not: when the real outcomes of the candidates depart from what the policy imagines, the episode is more likely to fail. Still one model and one seed, with wide intervals; the control is itself above 0.5, so part of the signal is not specific to the imagination's directions. It is a claim about detecting trouble, not about choosing among candidates, and it changes no gate.
- Consequence (LOG-060 Section 2): the first search round (2026-12-15) may register a method that uses this signal, under criteria (a)–(e).

## 2. Batch-3 smoke test

- The seven training configurations trained 10 steps and saved (rc 0): C line, D line with S_k and with the random basis, stop-gradient, direction B, path B, and m_invarrc seed 1.
- The report printed every switch as None. Cause: the batch-3 switches are recorded under `"remedy"` in `augur_train.json`, and the smoke report read the top level. The switches were active: each smoke log has its LOG-059 line and its losses (actinv_loss and invar_loss about 0.001; twopath_z 0.011–0.027 with S_k and 0.001–0.002 with the random basis; prog_loss 0.23 → 0.12), and `"remedy"` records the intended values.
- **prog:2 lookahead failed** (exit 1). Cause, from the code: the same nesting. `load_for_eval` read `prog` from the top level, so the progress head was not installed when the checkpoint was loaded for evaluation. The commit command prints the error lines of `lerobot.log`; if they show another cause, it is fixed before the progress model trains (around 2026-12-07).

## 3. Fix (no method, rule or prediction changes)

- `augur_foresight.load_for_eval` reads `prog` from the top level or, if absent, from `"remedy"`.
- `train_augur.py` also writes `prog` at the top level of `augur_train.json`.
- `batch3.py` reads the switches from `"remedy"`, and `--smoke_prog` reruns only the prog:2 lookahead on the existing smoke checkpoint.
- **`b3_smoke_prog`** runs right after the job running at commit time (`gate_n1`), about 5 minutes, before `gate_sel`. It writes `runs/b3/smoke/prog_report.txt` and never blocks the queue. The progress model itself trains only after the C and D lines (around 2026-12-07), so its gate (2026-12-08) uses the fixed loader.

## 4. Not changed

- Every earlier prediction, criterion and rule; every LOG-059 item and its order.
