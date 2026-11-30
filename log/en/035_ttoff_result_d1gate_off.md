# LOG-035: TT_OFF result; imagination on vs masked for the dropout-trained d1_gate

> English version. The Chinese version is `log/035_ttoff_result_d1gate_off.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-30 (UTC+8)
- Previous: LOG-034 (`prereg-v29`, commit dcb45cc)
- Status statement. At the commit of this log:
  - Seen: TT_OFF.
  - S5 has finished on disk, but its report has not been read.
  - No result yet: S4k, invarrc, T0-C, `m_invarrc_t3tt_s0`, d1_gate.
  - The commit command refuses to run if `runs/s4k/report.txt` exists.

---

## 1. TT_OFF (LOG-010 Section 5; exploratory)

T3-TT s0 on the dev list with its conditioning masked: Plus **17.4**.

| Comparison, same episodes | Overall | Per axis |
|---|---|---|
| masked − T3-TT s0 (imagination on) | **−9.0** | background −17, camera −5, language −8, lighting −25, layout −7, initial state −2, noise 0 |
| masked − T3-TT s0, against T3-TR s0 | **−16.0** | every axis lower |

- LOG-010's question was whether the TT model itself is better without its imagination. **It is not. It is 9 points worse.**
- Reading:
  - The model was never trained without conditioning, so masking is a distribution shift of its own (LOG-010 caveat). The −9 may partly measure that shift.
  - The ordering is TR 33.3 > TT 26.7 > TT masked 17.4. TT's deficit against TR is therefore not removed by taking the imagination away at test time.
  - That deficit points to what training did: the expert came to depend on the imagination. Offline O1 agrees: masking raised T3-TT's action MSE by 16%.
- Consequences:
  - Removing the imagination at test time is not a remedy.
  - A learned gate can only choose between the conditioned path and a weak unconditioned one.
  - Remedies that act in training (path B; conditioning dropout) and remedies that do not condition the expert at all (path C) gain support.

## 2. A cleaner test: d1_gate, trained with conditioning dropout

`d1_gate_t3tt_s0` is trained with `AUGUR_COND_DROPOUT=0.5` (LOG-009): half the samples see no imagination. So for it, imagination on and masked are both in-distribution.

| Job | Where | What |
|---|---|---|
| `o1_d1_gate_t3tt_s0` | right after `s1_report_gate` | the O1 test (`o1_test.py`, the same rows, noise and conditions own / true / shuffled / off) on d1_gate, about 5 min |
| `d1gate_off_offline` | after it | `scripts/d1gate_off.py`, offline part |
| `eval_ttoff_d1_gate_t3tt_s0` | after `indist_invar_report` | d1_gate on the dev list with `AUGUR_TT_OFF=1`, about 4.5 h. It may end after the freeze, and is then reported as post-freeze |
| `d1gate_off_report` | after it | `scripts/d1gate_off.py`, both parts |

Predictions and reading:
- **(G-a, offline)** d1_gate's dependency ratio, MSE(off) / MSE(own), is below T3-TT s0's (1.162 in O1).
- **Closed loop** (descriptive), masked − on, on the same episodes:
  - ≥ +3: the imagination harms at test time;
  - ≤ −3: it helps;
  - otherwise no clear difference.

Checks before this commit, on synthetic files: `d1gate_off.py` computes the ratios and the G-a verdict, computes the masked − on difference per axis, and reports missing inputs as not run yet.

## 3. Not changed

- Every earlier prediction and rule.
- No job is removed.
