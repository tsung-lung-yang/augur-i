# LOG-053: implementation of the oracle gate and W1/W2; the official-checkpoint comparison; three C-line items, the SO-101 real-robot direction test and the cost measurement, registered before Stage 1

> English version. The Chinese version is `log/053_gate_w1_official_cline_realrobot_cost.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-04 (UTC+8)
- Previous: LOG-052 (`prereg-v47`, commit e1899ed)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-052; the training wall-clock times of Section 7. The O1-k report may exist; nothing here depends on it.
  - Not seen, because none exists: any lookahead readout report, the ruler choice (`choice.json`), the confirmation, d1_gate, any result of the jobs below.
  - The commit command refuses to run if `runs/eval/la2/report.txt` or `runs/eval/la2/confirm/choice.json` exists.
- Not changed: every earlier prediction, criterion and rule. LOG-040 planned the oracle gate and W1 for 2026-12-03, and LOG-050 recorded the move to today. This log is that registration. It comes before any readout, so the gate's implementation is fixed before the ruler is known.

## 1. The oracle gate (`scripts/oracle_gate.py`)

- **Ruler.** It is whatever `la_confirm.py --decide` writes to `runs/eval/la2/confirm/choice.json` under the LOG-051 rule: checkpoint, lookahead spec (`fs:4`, `fs:8` or `sk:4`) and environment.
- **Selection run.** That configuration on the whole dev list (eval plan phase "pilot", every row, batch 10).
- **Control.** The same checkpoint with `fs:1`: one candidate drawn from the same dedicated generator. The N candidates of the selection run are independent draws from that generator, so the control equals picking one of them at random (LOG-022).
- **Gate (LOG-022, unchanged).** success(sel) − success(n1) ≥ +3 points on the full dev list, as an episode mean.
- **Also reported:**
  - **Registered:** the same difference without the 44 pilot episodes that chose the ruler (every 10th row, offset 0). If the two readings disagree on pass or fail, the paper reports both and calls the result selection-sensitive.
  - **Descriptive:** the difference also without the confirmation episodes (offset 5), the 7-axis mean, and a paired bootstrap 90% interval.
- **Cost.** About 4 h for n1. The selection run takes about 11 h with N = 4 and about 23 h with N = 8.

## 2. W1 and W2 (`fs_log.py` with `AUGUR_SWE_BASIS`, `scripts/w1_report.py`)

- **Run.** One closed-loop dev run of T3-TT s0, logged as in LOG-010 (`--fs_log`).
  - With `AUGUR_SWE_BASIS=runs/pathb/t3_tt_s0/basis.npy`, every call also logs SWE: the error inside S_k, `lookahead.sk_error`. This is the same quantity as the `sk` ruler: token-normalised imagination and target, with the squared norm of their difference projected on S_k.
  - Without the variable, `fs_log.py` behaves exactly as before.
- **Per episode.** err_early and swe_early are the means over the first 4 calls whose 1 s future was seen before the episode ended, as in `cond_report.py`.
- **W1 (LOG-029, unchanged).** AUC(swe_early) − AUC(err_early) ≥ 0.05, where AUC is the probability that a failed episode scores above a successful one (ties count 1/2). A paired bootstrap 90% interval is descriptive.
- **W2 (LOG-029, unchanged).**
  - Gating ceiling B with swe_early: episodes above the median take the TR outcome (`runs/eval/pilot/t3_tr_s0`), and the rest keep this run's TT outcome.
  - Prediction: the 7-axis mean is ≥ 32.4 + 2. It is also reported against TR (33.3).
  - The err_early switch of this same run is shown beside it. The result is in-sample and optimistic.
- A2 stays gated on W1 (LOG-029).

## 3. Official checkpoint on the dev list (descriptive)

- `HuggingFaceVLA/smolvla_libero` is evaluated with the same plan and settings as every dev run (batch 8, n_action_steps 5, bf16). It runs right after the d1_gate group of jobs, before slot 1 of batch 3.
- **Reading, fixed now:**
  - If it scores within 5 points of the T0 mean (29.8), the paper states that our T0 is at the level of the official checkpoint on LIBERO-Plus.
  - If it scores more than 5 points above, the paper states that our T0 is below the official checkpoint by that amount. Every comparison stays controlled within our own runs.
  - Either way, no rule changes.

## 4. Three C-line items and their pass bars (registered now, run after the freeze)

| Item | Run | Pass bar |
|---|---|---|
| RandConv seed 1 | `m_invarrc_t3tr_s1` (slot 1) | The tier 2 of LOG-008: two-seed mean ≥ +3 over the T0 mean and each seed ≥ +1. Category differences are descriptive. |
| Both views together | jitter and RandConv in one invariance loss, seed 0 | ≥ +3 over the T0 mean **and** appearance ≥ +3 over its start (T3-TR s0) |
| Invariance dose | `c5_dose`, seed 0 | Descriptive: whether the gain changes monotonically with the weight |

The C-line seed-0 method of batch 3 (invariance in action space, by the L1 rule of LOG-050 and LOG-052) is registered with its own details in batch 3.

## 5. SO-101 real-robot direction test (registered now; Stage 2)

- **Setup.**
  - One pick-and-place task on the SO-101 arm.
  - About 50 teleoperated demonstrations; the exact number is fixed in the log that starts the collection.
  - Policies fine-tuned from the same SmolVLA base: T0 and m_invar, plus T3-TT if time allows.
- **Conditions.** Original scene, changed lighting, changed background; 25 episodes per condition and policy. The two changed conditions are the appearance family of this study.
- **Predictions (direction only, descriptive; no significance test):**
  - **(RR-a)** Pooled over changed lighting and background (50 episodes each), success(m_invar) ≥ success(T0).
  - **(RR-b)** If T3-TT is run: on the same pool, success(T3-TT) ≤ success(T0).
- **Timing.** Late January to 2027-02-10, sharing the arm and GPU with ElevateHead. The training steps, success criterion and reset protocol are registered before the first demonstration.

## 6. Cost of the remedy (measured)

- **Inference.** Unchanged by construction. The invariance loss and the second view exist only in training; the test-time network is the same SmolVLA.
- **Training.** Training wall-clock for 30,000 steps on the same laptop, from the queue logs:

| Run | Wall-clock |
|---|---|
| T0 s2 | 7.80 h |
| T3-TR s2 | 8.58 h |
| `m_invar_t3tr_s0` | 12.33 h |
| `m_invarrc_t3tr_s0` | 12.72 h |

- So m_invar costs about **+44%** training time over T3-TR, and about +58% over T0. The extra time is the second augmented view.
- These are one run each, on different days, so the numbers are approximate. This fills the "[+X%]" of the draft.

## 7. Records

- **m_invarrc category check** (2026-12-03 15:00; the rule was fixed before the check).
  - The language category ranks 2nd of 17 (23.3), not 1st, so the condition is not met and the check is read as noise.
  - T3-TR's own two seeds differ by 15 points in that category.
  - Descriptive: the three invariance models rank 2nd to 4th in language.
  - Slot 1 is not moved earlier. It runs first after the freeze.
- The GPU power fault and the 70-minute delay, the m_invar seed-1 result with the title, and the LOG-049 correction are recorded in LOG-052.

## 8. Queue

- `eval_official_smolvla_libero` is inserted right after the last d1_gate job.
- The following are appended at the end, which keeps the order of LOG-040 (path B check and in-distribution runs first): `eval_w1_t3tt_s0`, `w1_report`, `gate_n1`, `gate_sel`, `gate_report`.
- Batch 3 (2026-12-05 evening) may move them. Any move is logged.
